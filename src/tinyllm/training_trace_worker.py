"""Capture real autograd and AdamW steps on a disposable CPU model copy."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from tinyllm.checkpoint import load_checkpoint
from tinyllm.config import TrainingConfig
from tinyllm.lifecycle import LifecycleError
from tinyllm.model import TinyGPT
from tinyllm.model_trace import TRACE_REGISTRY
from tinyllm.model_trace_worker import _sha256
from tinyllm.sft import assistant_training_loss
from tinyllm.sft_data import (
    IGNORE_INDEX,
    collate_examples,
    encode_conversations,
    render_prompt,
)
from tinyllm.sft_evaluate import _load_model
from tinyllm.tokenizer import CharTokenizer
from tinyllm.train import build_optimizer
from tinyllm.training_trace import validate_training_request


def _norm(tensor: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(tensor).item())


def _error(first: torch.Tensor, second: torch.Tensor) -> float:
    return float((first - second).abs().max().item())


def _row(tensor: torch.Tensor, index: int | None) -> torch.Tensor:
    return tensor if index is None else tensor[index]


def _capture(
    model: TinyGPT,
) -> tuple[dict[str, tuple[str, int | None, torch.Tensor]], list[Any]]:
    captured: dict[str, tuple[str, int | None, torch.Tensor]] = {}
    handles: list[Any] = []

    def record(
        name: str,
        label: str,
        module: nn.Module,
        layer: int | None = None,
        *,
        before: bool = False,
    ) -> None:
        def save(tensor: torch.Tensor) -> None:
            tensor.retain_grad()
            captured[name] = (label, layer, tensor)

        def pre_hook(_module: nn.Module, values: tuple[Any, ...]) -> None:
            save(values[0])

        def hook(
            _module: nn.Module, _values: tuple[Any, ...], result: torch.Tensor
        ) -> None:
            save(result)

        handles.append(
            module.register_forward_pre_hook(pre_hook)
            if before
            else module.register_forward_hook(hook)
        )

    record("embedding.token", "Token 查表输出", model.token_embedding)
    record("embedding.position", "位置查表输出", model.position_embedding)
    record(
        "embedding.combined", "Token + 位置向量", model.embedding_dropout, before=True
    )
    record("embedding.dropout", "Embedding dropout 输出", model.embedding_dropout)
    for index, block in enumerate(model.blocks):
        prefix = f"block.{index}."
        label = f"第 {index + 1} 层 · "
        record(
            prefix + "input", label + "残差输入（梯度汇合）", block, index, before=True
        )
        record(
            prefix + "attention-norm",
            label + "注意力前 LayerNorm",
            block.attention_norm,
            index,
        )
        record(
            prefix + "attention-output",
            label + "注意力分支输出",
            block.attention,
            index,
        )
        record(prefix + "mlp-norm", label + "MLP 前 LayerNorm", block.mlp_norm, index)
        record(prefix + "mlp-output", label + "MLP 分支输出", block.mlp, index)
        record(prefix + "output", label + "残差输出（梯度汇合）", block, index)
    record("final-norm", "最终 LayerNorm", model.final_norm)
    record("logits", "全词表 Logits", model.lm_head)
    return captured, handles


def _evaluation_loss(
    model: TinyGPT, inputs: torch.Tensor, labels: torch.Tensor
) -> float:
    model.eval()
    with torch.no_grad():
        return float(assistant_training_loss(model(inputs), labels).item())


def _top_tokens(logits: torch.Tensor, vocabulary: list[str]) -> list[dict[str, Any]]:
    probabilities = logits.softmax(dim=-1)
    indices = torch.topk(logits, k=min(5, len(vocabulary))).indices.tolist()
    return [
        {
            "id": index,
            "token": vocabulary[index],
            "probability": float(probabilities[index].item()),
        }
        for index in indices
    ]


@torch.no_grad()
def _capture_outcome(
    model: TinyGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    step: int,
) -> dict[str, Any]:
    """Observe generation and fixed reference targets without consuming RNG.

    Free generation feeds back its own argmax output. Reference probabilities
    instead condition on the unchanged gold-answer prefix, so a position remains
    comparable even when generated responses diverge in length or content.
    """
    was_training = model.training
    model.eval()
    vocabulary = tokenizer.to_dict()["tokens"]
    try:
        reference_logits = model(inputs)
        reference_probabilities = reference_logits.softmax(dim=-1)
        reference_log_probabilities = reference_logits.log_softmax(dim=-1)
        positions = torch.nonzero(labels[0].ne(IGNORE_INDEX)).flatten().tolist()
        reference = [
            {
                "index": index,
                "position": position,
                "targetId": int(labels[0, position].item()),
                "targetToken": vocabulary[int(labels[0, position].item())],
                "probability": float(
                    reference_probabilities[0, position, labels[0, position]].item()
                ),
                "nll": -float(
                    reference_log_probabilities[0, position, labels[0, position]].item()
                ),
                "topTokens": _top_tokens(reference_logits[0, position], vocabulary),
            }
            for index, position in enumerate(positions)
        ]
        prefix = tokenizer.encode(prompt)
        token_ids: list[int] = []
        tokens: list[dict[str, Any]] = []
        reason = "max-tokens"
        for index in range(24):
            context = prefix[-model.config.context_length :]
            logits = model(torch.tensor([context], dtype=torch.long))[0, -1]
            token_id = int(torch.argmax(logits).item())
            probabilities = logits.softmax(dim=-1)
            log_probabilities = logits.log_softmax(dim=-1)
            tokens.append(
                {
                    "index": index,
                    "id": token_id,
                    "token": vocabulary[token_id],
                    "probability": float(probabilities[token_id].item()),
                    "logProbability": float(log_probabilities[token_id].item()),
                    "contextLength": len(context),
                    "droppedContextTokens": len(prefix) - len(context),
                    "topTokens": _top_tokens(logits, vocabulary),
                }
            )
            prefix.append(token_id)
            token_ids.append(token_id)
            if token_id == tokenizer.eos_id:
                reason = "eos"
                break
        return {
            "step": step,
            "evalLoss": float(assistant_training_loss(reference_logits, labels).item()),
            "generation": {
                "text": tokenizer.decode(token_ids, skip_special_tokens=False),
                "tokenIds": token_ids,
                "stopReason": reason,
                "tokens": tokens,
            },
            "reference": reference,
        }
    finally:
        model.train(was_training)


def _selected_parameter(
    name: str,
    parameter: nn.Parameter,
    row: int | None,
    before: torch.Tensor,
    raw: torch.Tensor,
    clipped: torch.Tensor,
    moment_before: tuple[torch.Tensor, torch.Tensor],
    state: dict[str, Any],
    group: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    after = parameter.detach()
    moment1, moment2 = state["exp_avg"], state["exp_avg_sq"]
    index = int(state["step"].item())
    beta1, beta2 = group["betas"]
    rate, decay, epsilon = group["lr"], group["weight_decay"], group["eps"]
    corrected1 = moment1 / (1 - beta1**index)
    corrected2 = moment2 / (1 - beta2**index)
    decay_delta = -rate * decay * before
    adaptive_delta = -rate * corrected1 / (corrected2.sqrt() + epsilon)
    reconstructed = before + decay_delta + adaptive_delta
    vectors = {
        "before": before,
        "gradRaw": raw,
        "gradClipped": clipped,
        "after": after,
        "delta": after - before,
        "moment1Before": moment_before[0],
        "moment2Before": moment_before[1],
        "moment1After": moment1,
        "moment2After": moment2,
        "biasCorrectedMoment1": corrected1,
        "biasCorrectedMoment2": corrected2,
        "decayDelta": decay_delta,
        "adaptiveDelta": adaptive_delta,
        "reconstructedAfter": reconstructed,
    }
    return {
        "name": name,
        "shape": list(parameter.shape),
        "row": row,
        "weightDecay": float(decay),
        **{key: _row(value, row).tolist() for key, value in vectors.items()},
    }, _error(after, reconstructed)


def trace_training_checkpoint(
    checkpoint_path: Path | str,
    request: dict[str, Any],
    *,
    label: str,
    checkpoint_label: str | None = None,
    source: str = "live-training",
) -> dict[str, Any]:
    """Replay 1–12 sequential updates; selectors never change their trajectory.

    The optimizer is fresh for this experiment and continuous between steps.
    Model construction happens before seeding, while evaluation never consumes
    training RNG. Retaining activations observes the chosen step without another
    stochastic forward pass or a hand-written substitute for backpropagation.
    """
    request = validate_training_request(request)
    if source not in ("live-training", "recorded-snapshot"):
        raise ValueError("Unknown training trace source")
    path = Path(checkpoint_path)
    original_hash = _sha256(path)
    checkpoint = load_checkpoint(path, map_location="cpu")
    model, tokenizer, config = _load_model(checkpoint, torch.device("cpu"))
    architecture = config.model
    if (
        not isinstance(model, TinyGPT)
        or not isinstance(tokenizer, CharTokenizer)
        or architecture.position_encoding != "learned"
    ):
        raise ValueError("训练追踪仅支持当前字符词表与学习位置编码的 TinyGPT。")
    model = model.to(dtype=torch.float32)
    conversation = {
        "id": "training-visualization",
        "messages": [
            {"role": "user", "content": request["question"]},
            {"role": "assistant", "content": request["answer"]},
        ],
    }
    unknown = list(
        dict.fromkeys(
            character
            for character in render_prompt(request["question"]) + request["answer"]
            if tokenizer.unk_id is not None
            and tokenizer.unk_id in tokenizer.encode(character)
        )
    )
    if unknown:
        raise ValueError(
            "问题或答案包含词表外字符（UNK）："
            + json.dumps(unknown, ensure_ascii=False)
            + "。请换用当前词表中的字符；本实验不会替换或丢弃未知字符。"
        )
    examples = encode_conversations(
        [conversation], tokenizer, min(64, architecture.context_length)
    )
    inputs, labels = collate_examples(examples, device="cpu")
    example = examples[0]
    prompt = render_prompt(request["question"])
    supervised = labels.ne(IGNORE_INDEX)
    count = int(supervised.sum().item())
    selected = request["tokenIndex"]
    if selected is None:
        selected = int(torch.nonzero(supervised[0])[0].item())
    if selected >= inputs.shape[1]:
        raise ValueError("选择的 Token 位置不在本次完整训练输入中。")
    targets = inputs[0, 1:].tolist() + [tokenizer.eos_id]
    names = dict(model.named_parameters())
    name = request["parameterName"] or "token_embedding.weight"
    if name not in names:
        raise ValueError(
            "所选参数不在模型 named_parameters 中；共享的输出头权重只登记一次。"
        )
    parameter = names[name]
    row = request["parameterRow"]
    if parameter.ndim == 1:
        if row is not None:
            raise ValueError("一维参数没有可选矩阵行，请将 parameterRow 设为空。")
    elif parameter.ndim == 2:
        if row is None:
            row = (
                targets[int(torch.nonzero(supervised[0])[0].item())]
                if name == "token_embedding.weight"
                else 0
            )
        if row >= parameter.shape[0]:
            raise ValueError("选择的参数行超过真实矩阵行数。")
    else:
        raise ValueError("当前可视化仅支持真实的一维或二维模型参数。")
    optimizer = build_optimizer(
        model,
        TrainingConfig(
            learning_rate=request["learningRate"], weight_decay=request["weightDecay"]
        ),
    )
    groups = {
        id(value): group
        for group in optimizer.param_groups
        for value in group["params"]
    }
    selected_group = groups[id(parameter)]
    inspect = request["inspectStep"] or request["steps"]
    torch.manual_seed(request["seed"])
    outcome_snapshots = [_capture_outcome(model, tokenizer, prompt, inputs, labels, 0)]
    history: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}
    positions: list[dict[str, Any]] = []
    continuity_error = 0.0
    for step in range(1, request["steps"] + 1):
        eval_before = _evaluation_loss(model, inputs, labels)
        if history:
            continuity_error = max(
                continuity_error, abs(eval_before - history[-1]["evalLossAfter"])
            )
        optimizer.zero_grad(set_to_none=True)
        before = {key: value.detach().clone() for key, value in names.items()}
        captured, handles = _capture(model) if step == inspect else ({}, [])
        model.train()
        try:
            logits = model(inputs)
            loss = assistant_training_loss(logits, labels, "token")
            loss.backward()
        finally:
            for handle in handles:
                handle.remove()
        raw = {key: value.grad.detach().clone() for key, value in names.items()}
        norm_before = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), request["clipNorm"], error_if_nonfinite=True
            ).item()
        )
        # Match PyTorch's float32 scalar clamp and its epsilon, rather than
        # deriving a rounded Python-double scale for the optimizer gradients.
        factor_tensor = torch.clamp(
            torch.tensor(request["clipNorm"], dtype=torch.float32)
            / (torch.tensor(norm_before) + 1e-6),
            max=1.0,
        )
        factor = float(factor_tensor.item())
        clipped = {key: value.grad.detach().clone() for key, value in names.items()}
        norm_after = _norm(
            torch.stack([torch.linalg.vector_norm(value) for value in clipped.values()])
        )
        state_before = optimizer.state.get(parameter, {})
        moments_before = (
            state_before.get("exp_avg", torch.zeros_like(parameter)).clone(),
            state_before.get("exp_avg_sq", torch.zeros_like(parameter)).clone(),
        )
        optimizer.step()
        eval_after = _evaluation_loss(model, inputs, labels)
        outcome_snapshots.append(
            _capture_outcome(model, tokenizer, prompt, inputs, labels, step)
        )
        deltas = {key: value.detach() - before[key] for key, value in names.items()}
        history.append(
            {
                "step": step,
                "trainLoss": float(loss.item()),
                "evalLossBefore": eval_before,
                "evalLossAfter": eval_after,
                "gradNormBefore": norm_before,
                "gradNormAfter": norm_after,
                "clipFactor": factor,
                "updateNorm": _norm(
                    torch.stack(
                        [torch.linalg.vector_norm(value) for value in deltas.values()]
                    )
                ),
                "weightDeltaMax": max(
                    float(value.abs().max().item()) for value in deltas.values()
                ),
            }
        )
        if step != inspect:
            continue
        probabilities = logits.detach().softmax(dim=-1)
        nll = F.cross_entropy(
            logits.detach().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).reshape_as(labels)
        logit_gradient = captured["logits"][2].grad
        expected = probabilities.clone()
        for index, target in enumerate(targets):
            if bool(supervised[0, index].item()):
                expected[0, index, target] -= 1
            else:
                expected[0, index].zero_()
        expected /= count
        gradients = []
        for identifier, (node_label, layer, tensor) in captured.items():
            activation = (
                tensor.detach()[0, selected]
                if tensor.ndim == 3
                else tensor.detach()[selected]
            )
            gradient = (
                tensor.grad[0, selected] if tensor.ndim == 3 else tensor.grad[selected]
            )
            gradients.append(
                {
                    "id": identifier,
                    "label": node_label,
                    "layer": layer,
                    "shape": list(tensor.shape),
                    "activation": activation.tolist(),
                    "gradient": gradient.tolist(),
                    "selectedNorm": _norm(gradient),
                    "globalNorm": _norm(tensor.grad),
                }
            )
        vocabulary = tokenizer.to_dict()["tokens"]
        combined_grad = captured["embedding.combined"][2].grad
        positions = [
            {
                "index": index,
                "inputToken": vocabulary[input_id],
                "inputId": input_id,
                "targetToken": vocabulary[targets[index]],
                "targetId": targets[index],
                "supervised": bool(supervised[0, index].item()),
                "trainProbability": float(
                    probabilities[0, index, targets[index]].item()
                ),
                "nll": float(nll[0, index].item())
                if bool(supervised[0, index].item())
                else None,
                "lossContribution": float(nll[0, index].item()) / count,
                "logitGradNorm": _norm(logit_gradient[0, index]),
                "embeddingGradNorm": _norm(combined_grad[0, index]),
            }
            for index, input_id in enumerate(example.input_ids)
        ]
        parameter_summary = [
            {
                "name": key,
                "shape": list(value.shape),
                "elements": value.numel(),
                "weightDecay": float(groups[id(value)]["weight_decay"]),
                "gradNormRaw": _norm(raw[key]),
                "gradNormClipped": _norm(clipped[key]),
                "weightNormBefore": _norm(before[key]),
                "weightNormAfter": _norm(value.detach()),
                "deltaNorm": _norm(deltas[key]),
                "maxAbsDelta": float(deltas[key].abs().max().item()),
                "changedElements": int(deltas[key].ne(0).sum().item()),
            }
            for key, value in names.items()
        ]
        selected_parameter, adam_error = _selected_parameter(
            name,
            parameter,
            row,
            before[name],
            raw[name],
            clipped[name],
            moments_before,
            optimizer.state[parameter],
            selected_group,
        )
        detail = {
            "index": step,
            "loss": {
                "train": float(loss.item()),
                "evalBefore": eval_before,
                "evalAfter": eval_after,
                "supervisedTokens": count,
                "sumNll": float(nll.sum().item()),
                "selectedPosition": selected,
                "selectedTargetId": targets[selected],
                "selectedProbabilities": probabilities[0, selected].tolist(),
                "selectedLogitGradient": logit_gradient[0, selected].tolist(),
                "expectedLogitGradient": expected[0, selected].tolist(),
                "logitsShape": list(logits.shape),
            },
            "gradients": gradients,
            "parameters": parameter_summary,
            "selectedParameter": selected_parameter,
            "optimizer": {
                "step": int(optimizer.state[parameter]["step"].item()),
                "learningRate": float(selected_group["lr"]),
                "beta1": selected_group["betas"][0],
                "beta2": selected_group["betas"][1],
                "epsilon": selected_group["eps"],
                "clipNorm": request["clipNorm"],
                "globalNormBefore": norm_before,
                "globalNormAfter": norm_after,
                "clipFactor": factor,
            },
            "verification": {
                "sourceUnchanged": False,
                "maskedLogitGradientMax": float(
                    logit_gradient[~supervised].abs().max().item()
                )
                if bool((~supervised).any().item())
                else 0.0,
                "logitGradientFormulaMaxError": _error(logit_gradient, expected),
                "clipMaxError": max(
                    _error(clipped[key], raw[key] * factor_tensor) for key in names
                ),
                "adamwMaxError": adam_error,
                "parameterDeltaMaxError": _error(
                    torch.tensor(selected_parameter["delta"]),
                    torch.tensor(selected_parameter["after"])
                    - torch.tensor(selected_parameter["before"]),
                ),
                "historyContinuityMaxError": continuity_error,
            },
        }
    detail["verification"]["sourceUnchanged"] = _sha256(path) == original_hash
    detail["verification"]["historyContinuityMaxError"] = continuity_error
    beta1, beta2 = selected_group["betas"]
    return {
        "schemaVersion": 2,
        "source": source,
        "capturedAt": datetime.now(timezone.utc).isoformat(),
        "request": request,
        "model": {
            "id": request["modelId"],
            "label": label,
            "checkpoint": checkpoint_label or str(path),
            "checkpointSha256": original_hash,
            "baseStep": int(checkpoint["step"]),
            "parameters": sum(value.numel() for value in model.parameters()),
            "vocabSize": tokenizer.vocab_size,
            "dModel": architecture.d_model,
            "nLayers": architecture.n_layers,
            "contextLength": architecture.context_length,
            "tiedEmbeddings": architecture.tie_embeddings,
        },
        "experiment": {
            "device": "cpu",
            "dtype": "float32",
            "optimizer": "AdamW",
            "freshOptimizer": True,
            "trainingMode": True,
            "dropout": architecture.dropout,
            "learningRate": request["learningRate"],
            "weightDecay": request["weightDecay"],
            "clipNorm": request["clipNorm"],
            "beta1": beta1,
            "beta2": beta2,
            "epsilon": selected_group["eps"],
            "seed": request["seed"],
            "steps": request["steps"],
        },
        "example": {
            "question": request["question"],
            "answer": request["answer"],
            "prompt": prompt,
            "vocabulary": tokenizer.to_dict()["tokens"],
            "inputIds": example.input_ids,
            "labels": example.labels,
            "supervisedTokens": count,
            "selectedTokenIndex": selected,
            "positions": positions,
        },
        "history": history,
        "outcomes": {
            "settings": {
                "decoding": "greedy",
                "maxNewTokens": 24,
                "temperature": 1,
                "topK": None,
                "topP": None,
                "dropout": False,
                "contextPolicy": "sliding-window",
                "useKvCache": False,
            },
            "snapshots": outcome_snapshots,
        },
        "step": detail,
        # fmt: off
        "notes": [
            "训练前与每步更新后，在同一问题上运行关闭 dropout 的真实贪心生成；"
            "最多 24 个新 Token，遇 EOS 停止，特殊 Token 不隐藏、不屏蔽。",
            "自由生成的下一步输入含模型自己的输出；参考答案概率使用固定正确前缀，"
            "逐字回答及 EOS 均可在不同训练步之间比较。",
            "生成概率与 Top5 均来自整个词表的原始 softmax；"
            "上下文超长时按真实无 Cache 路径滑窗，丢弃数量逐 Token 记录。",
            "每次请求复制登记检查点到 CPU / float32 模型；"
            "新建 AdamW，不恢复原 optimizer，不写回原权重。",
            "每步接续上一更新后的参数与 AdamW 一阶、二阶矩；"
            "增加 steps 或切换观察位置按相同 seed 重放同一训练轨迹。",
            "完整问答按真实 SFT 模板移位，最后一个回答字预测真实 EOS；"
            "用户/模板目标设为 -100，只有回答与 EOS 计入平均交叉熵。",
            "忽略目标的 Logits 梯度严格为 0；"
            "问题仍通过因果注意力影响回答，其输入 Embedding 梯度可以非零。",
            "训练损失来自 model.train() 的真实 dropout 前向；"
            "更新前后损失来自 model.eval() 关闭 dropout 的稳定前向。",
            "梯度由实际 loss.backward() 与 retain_grad 取得；"
            "激活梯度是原始梯度，参数梯度在更新前按全模型范数裁剪。",
            "pre-LayerNorm 残差结构含恒等与注意力/MLP 分支；"
            "汇合处的梯度是各分支之和，节点显示不代表一条简单串联路径。",
            "tiedEmbeddings=true 时 Token Embedding 与 LM Head 共享参数；"
            "参数表只计一次，梯度同时包含输入查表与输出分类贡献。",
            "AdamW 对二维矩阵进行解耦权重衰减，一维 bias/Norm 不衰减；"
            "展示真实矩状态、偏差修正与更新公式的浮点重构误差。",
            "目标概率、NLL 与 dL/dlogit=(p-onehot)/监督Token数"
            "基于整个词表，未对选出的少量 Token 重新归一化。",
        ],
        # fmt: on
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        request = validate_training_request(json.load(sys.stdin))
        checkpoint, label = TRACE_REGISTRY[request["modelId"]]
        torch.set_num_threads(1)
        result = trace_training_checkpoint(
            args.project_root.resolve() / checkpoint,
            request,
            label=label,
            checkpoint_label=checkpoint,
        )
        print(
            json.dumps(
                result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        )
    except (ValueError, OSError, RuntimeError, LifecycleError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
