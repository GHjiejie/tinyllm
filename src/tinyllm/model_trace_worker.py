"""Capture actual TinyGPT forward tensors with removable PyTorch hooks.

Supported checkpoints use the classic architecture actually trained in this
project: character tokenizer, learned positions, pre-LayerNorm, GELU and MHA.
The trace never substitutes synthetic vectors or a second model implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tinyllm.checkpoint import load_checkpoint
from tinyllm.model import TinyGPT
from tinyllm.model_trace import TRACE_REGISTRY, validate_trace_request
from tinyllm.sft_data import render_prompt
from tinyllm.sft_evaluate import _load_model
from tinyllm.tokenizer import CharTokenizer


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _max_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).abs().max().item())


def _top_predictions(
    logits: torch.Tensor, vocabulary: list[str]
) -> list[dict[str, Any]]:
    probabilities = torch.softmax(logits, dim=-1)
    _, indices = torch.topk(logits, k=min(10, len(vocabulary)))
    return [
        {
            "id": index,
            "token": vocabulary[index],
            "logit": float(logits[index].item()),
            "probability": float(probabilities[index].item()),
        }
        for index in indices.tolist()
    ]


@torch.inference_mode()
def trace_checkpoint(
    checkpoint_path: Path | str,
    *,
    model_id: str,
    label: str,
    text: str,
    mode: str,
    token_index: int | None = None,
    checkpoint_label: str | None = None,
    source: str = "live-checkpoint",
) -> dict[str, Any]:
    """Compute all input positions and serialize the selected row of each block.

    Internally all positions are captured to reconstruct attention and verify
    residuals. They are not rounded or re-normalized when serialized.
    """
    validate_trace_request(
        {"modelId": model_id, "text": text, "mode": mode, "tokenIndex": token_index}
    )
    if source not in ("live-checkpoint", "recorded-snapshot"):
        raise ValueError("Unknown trace source")
    path = Path(checkpoint_path)
    checkpoint_hash = _sha256(path)
    checkpoint = load_checkpoint(path, map_location="cpu")
    model, tokenizer, config = _load_model(checkpoint, torch.device("cpu"))
    architecture = config.model
    if (
        not isinstance(model, TinyGPT)
        or not isinstance(tokenizer, CharTokenizer)
        or architecture.position_encoding != "learned"
        or architecture.norm_type != "layernorm"
        or architecture.mlp_type != "gelu"
        or architecture.n_kv_heads != architecture.n_heads
    ):
        raise ValueError("当前追踪仅支持字符词表、学习位置编码、LayerNorm、GELU、MHA。")
    model = model.to(dtype=torch.float32)
    model.eval()
    formatted = render_prompt(text) if mode == "chat" else text
    ids = tokenizer.encode(formatted, add_bos=False, add_eos=False)
    if len(ids) > min(64, architecture.context_length):
        raise ValueError("完整输入超过模型上下文；追踪不会静默截断输入。")
    selected = len(ids) - 1 if token_index is None else token_index
    if not 0 <= selected < len(ids):
        raise ValueError("选择的 Token 位置不在此次输入中。")
    vocabulary = tokenizer.to_dict()["tokens"]
    inputs = torch.tensor([ids], dtype=torch.long)
    state_before = {
        key: tensor.detach().clone() for key, tensor in model.state_dict().items()
    }
    baseline = model(inputs).detach().clone()
    captured: dict[str, torch.Tensor] = {}
    handles: list[Any] = []

    def record(name: str, module: nn.Module, *, before: bool = False) -> None:
        def pre_hook(_module: nn.Module, values: tuple[Any, ...]) -> None:
            captured[name] = values[0].detach().clone()

        def hook(
            _module: nn.Module, _values: tuple[Any, ...], result: torch.Tensor
        ) -> None:
            captured[name] = result.detach().clone()

        handles.append(
            module.register_forward_pre_hook(pre_hook)
            if before
            else module.register_forward_hook(hook)
        )

    record("token", model.token_embedding)
    record("position", model.position_embedding)
    record("combined", model.embedding_dropout)
    record("final", model.final_norm)
    record("logits", model.lm_head)
    for index, block in enumerate(model.blocks):
        prefix = f"{index}."
        record(prefix + "input", block, before=True)
        record(prefix + "norm", block.attention_norm)
        record(prefix + "qkv", block.attention.qkv_projection)
        record(prefix + "weights", block.attention.attention_dropout)
        record(prefix + "context", block.attention.output_projection, before=True)
        record(prefix + "attention", block.attention)
        record(prefix + "after", block.mlp_norm, before=True)
        record(prefix + "mlp_norm", block.mlp_norm)
        record(prefix + "mlp_up", block.mlp.up_projection)
        record(prefix + "mlp_activated", block.mlp.activation)
        record(prefix + "mlp_output", block.mlp)
        record(prefix + "output", block)
    try:
        logits = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    after_logits = model(inputs)
    embedding_error = _max_error(
        captured["combined"], captured["token"] + captured["position"]
    )
    attention_error = 0.0
    residual_error = 0.0
    layers = []
    for index in range(architecture.n_layers):
        prefix = f"{index}."

        def value(name: str, prefix: str = prefix) -> torch.Tensor:
            return captured[prefix + name]

        queries, keys, values = value("qkv").chunk(3, dim=-1)
        head_dim = architecture.d_model // architecture.n_heads

        def heads(tensor: torch.Tensor, dimension: int = head_dim) -> torch.Tensor:
            return tensor.view(1, len(ids), architecture.n_heads, dimension).transpose(
                1, 2
            )

        scores = heads(queries) @ heads(keys).transpose(-2, -1)
        scores = scores / math.sqrt(head_dim)
        weights = value("weights")
        reconstructed_context = (
            (weights @ heads(values))
            .transpose(1, 2)
            .contiguous()
            .view(1, len(ids), architecture.d_model)
        )
        attention_error = max(
            attention_error, _max_error(value("context"), reconstructed_context)
        )
        residual_error = max(
            residual_error,
            _max_error(value("after"), value("input") + value("attention")),
            _max_error(value("output"), value("after") + value("mlp_output")),
        )

        def row(name: str) -> list[float]:
            return value(name)[0, selected].tolist()

        layers.append(
            {
                "index": index,
                "input": row("input"),
                "attentionNorm": row("norm"),
                "query": queries[0, selected].tolist(),
                "key": keys[0, selected].tolist(),
                "value": values[0, selected].tolist(),
                "attentionScores": [
                    [
                        float(scores[0, head, selected, key].item())
                        if key <= selected
                        else None
                        for key in range(len(ids))
                    ]
                    for head in range(architecture.n_heads)
                ],
                "attentionWeights": weights[0, :, selected, :].tolist(),
                "attentionContext": row("context"),
                "attentionOutput": row("attention"),
                "afterAttention": row("after"),
                "mlpNorm": row("mlp_norm"),
                "mlpUp": row("mlp_up"),
                "mlpActivated": row("mlp_activated"),
                "mlpOutput": row("mlp_output"),
                "output": row("output"),
            }
        )
    unchanged = (
        all(
            torch.equal(state_before[key], tensor)
            for key, tensor in model.state_dict().items()
        )
        and _sha256(path) == checkpoint_hash
    )
    notes = [
        "字符分词器逐 Unicode 字符编码，空格、换行与标点也占位置；"
        "此输入不添加 BOS/EOS。",
        "词表只负责 Token ↔ ID 映射；向量来自已训练的 token_embedding 权重表对应行。",
        "学习得到的位置向量与 Token 向量相加，"
        "随后进入真实的 pre-LayerNorm Transformer 块。",
        "每层展示所选位置的完整向量；注意力行显示该查询位置对全部输入位置的权重。",
        "因果掩码后的未来分数显示为 null（模型使用 float32 最小值）；"
        "未来位置权重为 0。",
        "所选位置分布预测它后面的一个 Token；末位置分布才是此次完整输入的下一 Token。",
        "Top10 概率由整个词表的 softmax 计算，未对 Top10 重新归一化；"
        "本次没有抽样或训练更新。",
        "只读 CPU / float32 / eval 推理，dropout 已关闭；hooks 只观察原模型张量。",
    ]
    if tokenizer.unk_id is not None and tokenizer.unk_id in ids:
        notes.append(
            "输入含词表外字符，已如实映射到 <unk>；字符身份在进入模型前已丢失。"
        )
    user_start = 2 if mode == "chat" else 0
    return {
        "schemaVersion": 1,
        "source": source,
        "capturedAt": datetime.now(timezone.utc).isoformat(),
        "model": {
            "id": model_id,
            "label": label,
            "checkpoint": checkpoint_label or str(path),
            "checkpointSha256": checkpoint_hash,
            "step": int(checkpoint["step"]),
            "device": "cpu",
            "dtype": "float32",
            "config": {
                "vocabSize": tokenizer.vocab_size,
                "dModel": architecture.d_model,
                "dFf": architecture.d_ff,
                "nLayers": architecture.n_layers,
                "nHeads": architecture.n_heads,
                "headDim": architecture.d_model // architecture.n_heads,
                "contextLength": architecture.context_length,
                "positionEncoding": "learned",
                "normType": "layernorm",
                "mlpType": "gelu",
                "tiedEmbeddings": architecture.tie_embeddings,
            },
        },
        "input": {
            "text": text,
            "mode": mode,
            "formattedText": formatted,
            "ids": ids,
            "tokens": [
                {
                    "position": position,
                    "text": character,
                    "token": vocabulary[token_id],
                    "id": token_id,
                    "source": "user"
                    if user_start <= position < user_start + len(text)
                    else "template",
                    "unknown": token_id == tokenizer.unk_id,
                }
                for position, (character, token_id) in enumerate(
                    zip(formatted, ids, strict=True)
                )
            ],
            "selectedTokenIndex": selected,
            "addBos": False,
            "addEos": False,
        },
        "embedding": {
            "tableShape": list(model.token_embedding.weight.shape),
            "shape": list(captured["combined"].shape),
            "tokenVectors": captured["token"][0].tolist(),
            "positionVectors": captured["position"].tolist(),
            "combinedVectors": captured["combined"][0].tolist(),
        },
        "layers": layers,
        "output": {
            "finalNorm": captured["final"][0, selected].tolist(),
            "logitsShape": list(logits.shape),
            "selectedTopK": _top_predictions(logits[0, selected], vocabulary),
            "nextTopK": _top_predictions(logits[0, -1], vocabulary),
            "probabilitySum": float(torch.softmax(logits[0, -1], dim=-1).sum().item()),
        },
        "verification": {
            "embeddingSumMaxError": embedding_error,
            "attentionReconstructionMaxError": attention_error,
            "blockResidualMaxError": residual_error,
            "logitsMaxError": max(
                _max_error(baseline, logits),
                _max_error(after_logits, logits),
                _max_error(captured["logits"], logits),
            ),
            "modelUnchanged": unchanged,
        },
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        request = validate_trace_request(json.load(sys.stdin))
        checkpoint, label = TRACE_REGISTRY[request["modelId"]]
        torch.set_num_threads(1)
        result = trace_checkpoint(
            args.project_root.resolve() / checkpoint,
            model_id=request["modelId"],
            label=label,
            text=request["text"],
            mode=request["mode"],
            token_index=request["tokenIndex"],
            checkpoint_label=checkpoint,
        )
        print(
            json.dumps(
                result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
