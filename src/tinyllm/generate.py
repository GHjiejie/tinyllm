"""Generate text autoregressively from a TinyLLM checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from tinyllm.checkpoint import (
    load_checkpoint,
    validate_checkpoint_tokenizer,
)
from tinyllm.config import ExperimentConfig
from tinyllm.model import (
    architecture_report,
    build_model,
    kv_cache_layer_nbytes,
    kv_cache_nbytes,
)
from tinyllm.model.gpt import PastKeyValues
from tinyllm.runtime import select_device, set_seed
from tinyllm.tokenizer import Tokenizer, tokenizer_from_dict


@dataclass(frozen=True)
class GenerationResult:
    """Decoded text plus the exact generated token IDs."""

    text: str
    new_text: str
    token_ids: list[int]
    new_token_ids: list[int]
    kv_cache_requested: bool
    used_kv_cache: bool
    model_forward_calls: int
    model_input_tokens: int
    cache_rebuilds: int
    cache_evictions: int
    peak_kv_cache_bytes: int
    peak_kv_cache_bytes_per_layer: tuple[int, ...]
    position_encoding: str | None
    norm_type: str | None
    mlp_type: str | None
    n_heads: int | None
    n_kv_heads: int | None
    query_to_kv_group_size: int | None
    position_parameters: int
    theoretical_kv_cache_bytes_per_layer: int
    theoretical_kv_cache_bytes_all_layers: int
    kv_cache_fallback_reason: str | None


def filter_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Apply temperature, top-k, and top-p filtering in that order."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [B, V]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    filtered = logits / temperature
    vocabulary_size = filtered.size(-1)
    if top_k is not None:
        if not 1 <= top_k <= vocabulary_size:
            raise ValueError("top_k must be between 1 and vocabulary size")
        top_values, top_indices = torch.topk(filtered, top_k, dim=-1)
        top_k_filtered = torch.full_like(filtered, -torch.inf)
        top_k_filtered.scatter_(dim=-1, index=top_indices, src=top_values)
        filtered = top_k_filtered
    if top_p is not None:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = sorted_probabilities.cumsum(dim=-1)
        remove = cumulative > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        filtered = torch.full_like(filtered, -torch.inf)
        filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered


def sample_next_token(
    logits: torch.Tensor,
    *,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Choose one token per batch after applying configured constraints."""

    filtered = filter_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    if greedy:
        return torch.argmax(filtered, dim=-1, keepdim=True)
    probabilities = torch.softmax(filtered, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


@torch.inference_mode()
def generate_tokens(
    model: nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    context_length: int,
    max_new_tokens: int,
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 1337,
    add_bos: bool = False,
    use_kv_cache: bool = True,
) -> GenerationResult:
    """Autoregressively append tokens until EOS or the requested limit."""

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    token_ids = tokenizer.encode(prompt, add_bos=add_bos)
    if not token_ids:
        if tokenizer.bos_id is None:
            raise ValueError("An empty prompt requires a BOS token")
        token_ids = [tokenizer.bos_id]
    prompt_length = len(token_ids)
    effective_prompt_start = max(0, prompt_length - context_length)
    set_seed(seed)
    generator: torch.Generator | None = None
    if device.type in {"cpu", "cuda"}:
        generator = torch.Generator(device=device.type)
        generator.manual_seed(seed)

    was_training = model.training
    model.eval()
    cache_supported = bool(getattr(model, "supports_kv_cache", False))
    cache_enabled = use_kv_cache and cache_supported and max_new_tokens > 0
    kv_cache_fallback_reason = (
        "model_does_not_support_kv_cache"
        if use_kv_cache and max_new_tokens > 0 and not cache_supported
        else None
    )
    used_kv_cache = False
    model_forward_calls = 0
    model_input_tokens = 0
    cache_rebuilds = 0
    cache_evictions = 0
    peak_kv_cache_bytes = 0
    peak_kv_cache_bytes_per_layer: tuple[int, ...] = ()
    model_config = getattr(model, "config", None)
    position_encoding = getattr(model_config, "position_encoding", None)
    architecture = architecture_report(model, cache_length=context_length)

    def observe_cache(cache: PastKeyValues) -> None:
        nonlocal peak_kv_cache_bytes, peak_kv_cache_bytes_per_layer
        current_layers = kv_cache_layer_nbytes(cache)
        if not peak_kv_cache_bytes_per_layer:
            peak_kv_cache_bytes_per_layer = current_layers
        else:
            peak_kv_cache_bytes_per_layer = tuple(
                max(previous, current)
                for previous, current in zip(
                    peak_kv_cache_bytes_per_layer, current_layers, strict=True
                )
            )
        peak_kv_cache_bytes = max(peak_kv_cache_bytes, kv_cache_nbytes(cache))

    try:
        next_logits: torch.Tensor | None = None
        past_key_values: PastKeyValues | None = None
        if cache_enabled:
            prefill_ids = token_ids[-context_length:]
            model_input = torch.tensor([prefill_ids], dtype=torch.long, device=device)
            prefill_offset = prompt_length - len(prefill_ids)
            prefill_logits, past_key_values = model(
                model_input,
                position_offset=(prefill_offset if position_encoding == "rope" else 0),
                use_cache=True,
            )
            used_kv_cache = True
            next_logits = prefill_logits[:, -1, :]
            model_forward_calls += 1
            model_input_tokens += len(prefill_ids)
            observe_cache(past_key_values)

        for token_index in range(max_new_tokens):
            if not cache_enabled:
                model_ids = (
                    token_ids[effective_prompt_start:]
                    if position_encoding == "rope"
                    else token_ids[-context_length:]
                )
                model_input = torch.tensor([model_ids], dtype=torch.long, device=device)
                if position_encoding == "rope":
                    model_output = model(
                        model_input, position_offset=effective_prompt_start
                    )
                else:
                    model_output = model(model_input)
                next_logits = model_output[:, -1, :]
                model_forward_calls += 1
                model_input_tokens += len(model_ids)
            if next_logits is None:
                raise RuntimeError("Generation did not produce next-token logits")
            next_token = sample_next_token(
                next_logits,
                greedy=greedy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            next_id = int(next_token.item())
            token_ids.append(next_id)
            if tokenizer.eos_id is not None and next_id == tokenizer.eos_id:
                break
            if cache_enabled and token_index + 1 < max_new_tokens:
                if past_key_values is None:
                    raise RuntimeError("KV cache was not returned by TinyGPT")
                cached_length = int(past_key_values[0][0].shape[2])
                if position_encoding == "rope":
                    if cached_length >= context_length:
                        retained_length = max(0, context_length - 1)
                        eviction_count = cached_length - retained_length
                        start = cached_length - retained_length
                        retained_layers = tuple(
                            (
                                keys[:, :, start:, :],
                                values[:, :, start:, :],
                            )
                            for keys, values in past_key_values
                        )
                        if isinstance(past_key_values, PastKeyValues):
                            past_key_values = past_key_values.with_layers(
                                retained_layers
                            )
                        else:
                            past_key_values = retained_layers
                        cache_evictions += eviction_count
                    model_input = torch.tensor(
                        [[next_id]], dtype=torch.long, device=device
                    )
                    decode_logits, past_key_values = model(
                        model_input,
                        position_offset=len(token_ids) - 1,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    next_logits = decode_logits[:, -1, :]
                    model_forward_calls += 1
                    model_input_tokens += 1
                    observe_cache(past_key_values)
                elif cached_length < context_length:
                    model_input = torch.tensor(
                        [[next_id]], dtype=torch.long, device=device
                    )
                    decode_logits, past_key_values = model(
                        model_input,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    next_logits = decode_logits[:, -1, :]
                    model_forward_calls += 1
                    model_input_tokens += 1
                    observe_cache(past_key_values)
                else:
                    rebuild_ids = token_ids[-context_length:]
                    model_input = torch.tensor(
                        [rebuild_ids], dtype=torch.long, device=device
                    )
                    rebuild_logits, past_key_values = model(model_input, use_cache=True)
                    next_logits = rebuild_logits[:, -1, :]
                    model_forward_calls += 1
                    model_input_tokens += len(rebuild_ids)
                    cache_rebuilds += 1
                    observe_cache(past_key_values)
    finally:
        model.train(was_training)

    new_token_ids = token_ids[prompt_length:]
    return GenerationResult(
        text=tokenizer.decode(token_ids, errors="replace"),
        new_text=tokenizer.decode(new_token_ids, errors="replace"),
        token_ids=token_ids,
        new_token_ids=new_token_ids,
        kv_cache_requested=use_kv_cache,
        used_kv_cache=used_kv_cache,
        model_forward_calls=model_forward_calls,
        model_input_tokens=model_input_tokens,
        cache_rebuilds=cache_rebuilds,
        cache_evictions=cache_evictions,
        peak_kv_cache_bytes=peak_kv_cache_bytes,
        peak_kv_cache_bytes_per_layer=peak_kv_cache_bytes_per_layer,
        position_encoding=architecture["position_encoding"],
        norm_type=architecture["norm_type"],
        mlp_type=architecture["mlp_type"],
        n_heads=architecture["n_heads"],
        n_kv_heads=architecture["n_kv_heads"],
        query_to_kv_group_size=architecture["query_to_kv_group_size"],
        position_parameters=architecture["position_parameters"],
        theoretical_kv_cache_bytes_per_layer=architecture[
            "theoretical_kv_cache_bytes_per_layer"
        ],
        theoretical_kv_cache_bytes_all_layers=architecture[
            "theoretical_kv_cache_bytes_all_layers"
        ],
        kv_cache_fallback_reason=kv_cache_fallback_reason,
    )


def generate_from_checkpoint(
    checkpoint_path: str | Path,
    prompt: str,
    *,
    device_name: str = "auto",
    max_new_tokens: int = 100,
    greedy: bool = False,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    seed: int = 1337,
    add_bos: bool = False,
    use_kv_cache: bool = True,
) -> GenerationResult:
    """Load embedded model/tokenizer state and generate text."""

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    model_config = config.model.with_vocab_size(tokenizer.vocab_size)
    device = select_device(device_name)
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return generate_tokens(
        model,
        tokenizer,
        prompt,
        context_length=model_config.context_length,
        max_new_tokens=max_new_tokens,
        device=device,
        greedy=greedy,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        add_bos=add_bos,
        use_kv_cache=use_kv_cache,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--add-bos", action="store_true")
    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
        help="Use the full-prefix reference generation path",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print text and generation statistics as JSON",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = generate_from_checkpoint(
        args.checkpoint,
        args.prompt,
        device_name=args.device,
        max_new_tokens=args.max_new_tokens,
        greedy=args.greedy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        add_bos=args.add_bos,
        use_kv_cache=not args.no_kv_cache,
    )
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(result.text)


if __name__ == "__main__":
    main()
