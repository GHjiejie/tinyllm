"""Generate text autoregressively from a TinyLLM checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from tinyllm.checkpoint import (
    load_checkpoint,
    validate_checkpoint_tokenizer,
)
from tinyllm.config import ExperimentConfig
from tinyllm.model import build_model
from tinyllm.model.gpt import StaticKVCache, TinyGPT
from tinyllm.runtime import resolve_inference_dtype, select_device, set_seed
from tinyllm.tokenizer import Tokenizer, tokenizer_from_dict


@dataclass(frozen=True)
class GenerationResult:
    """Decoded text plus the exact generated token IDs."""

    text: str
    new_text: str
    token_ids: list[int]
    new_token_ids: list[int]
    used_kv_cache: bool
    model_forward_calls: int
    model_input_tokens: int
    cache_rebuilds: int
    used_static_kv_cache: bool
    kv_cache_bytes: int
    peak_model_output_elements: int
    model_dtype: str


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
    set_seed(seed)
    generator: torch.Generator | None = None
    if device.type in {"cpu", "cuda"}:
        generator = torch.Generator(device=device.type)
        generator.manual_seed(seed)

    was_training = model.training
    model.eval()
    cache_enabled = use_kv_cache and isinstance(model, TinyGPT)
    model_forward_calls = 0
    model_input_tokens = 0
    cache_rebuilds = 0
    peak_model_output_elements = 0
    static_cache: StaticKVCache | None = None
    try:
        next_logits: torch.Tensor | None = None
        if cache_enabled and max_new_tokens:
            static_cache = model.allocate_kv_cache(batch_size=1)
            prefill_ids = token_ids[-context_length:]
            model_input = torch.tensor([prefill_ids], dtype=torch.long, device=device)
            prefill_logits, returned_cache = model(
                model_input,
                past_key_values=static_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            if returned_cache is not static_cache:
                raise RuntimeError("TinyGPT replaced its static KV cache")
            next_logits = prefill_logits[:, -1, :]
            peak_model_output_elements = max(
                peak_model_output_elements, prefill_logits.numel()
            )
            model_forward_calls += 1
            model_input_tokens += len(prefill_ids)

        for token_index in range(max_new_tokens):
            if not cache_enabled:
                model_ids = token_ids[-context_length:]
                model_input = torch.tensor([model_ids], dtype=torch.long, device=device)
                if isinstance(model, TinyGPT):
                    model_output = model(model_input, logits_to_keep=1)
                else:
                    model_output = model(model_input)
                next_logits = model_output[:, -1, :]
                peak_model_output_elements = max(
                    peak_model_output_elements, model_output.numel()
                )
                model_forward_calls += 1
                model_input_tokens += len(model_ids)
            if next_logits is None:
                raise RuntimeError("Generation did not produce next-token logits")
            next_token = sample_next_token(
                next_logits.float(),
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
                if static_cache is None:
                    raise RuntimeError("Static KV cache was not allocated")
                if static_cache.length < context_length:
                    model_input = torch.tensor(
                        [[next_id]], dtype=torch.long, device=device
                    )
                    decode_logits, returned_cache = model(
                        model_input,
                        past_key_values=static_cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    if returned_cache is not static_cache:
                        raise RuntimeError("TinyGPT replaced its static KV cache")
                    next_logits = decode_logits[:, -1, :]
                    peak_model_output_elements = max(
                        peak_model_output_elements, decode_logits.numel()
                    )
                    model_forward_calls += 1
                    model_input_tokens += 1
                else:
                    static_cache.reset()
                    rebuild_ids = token_ids[-context_length:]
                    model_input = torch.tensor(
                        [rebuild_ids], dtype=torch.long, device=device
                    )
                    rebuild_logits, returned_cache = model(
                        model_input,
                        past_key_values=static_cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    if returned_cache is not static_cache:
                        raise RuntimeError("TinyGPT replaced its static KV cache")
                    next_logits = rebuild_logits[:, -1, :]
                    peak_model_output_elements = max(
                        peak_model_output_elements, rebuild_logits.numel()
                    )
                    model_forward_calls += 1
                    model_input_tokens += len(rebuild_ids)
                    cache_rebuilds += 1
    finally:
        model.train(was_training)

    new_token_ids = token_ids[prompt_length:]
    return GenerationResult(
        text=tokenizer.decode(token_ids, errors="replace"),
        new_text=tokenizer.decode(new_token_ids, errors="replace"),
        token_ids=token_ids,
        new_token_ids=new_token_ids,
        used_kv_cache=cache_enabled,
        model_forward_calls=model_forward_calls,
        model_input_tokens=model_input_tokens,
        cache_rebuilds=cache_rebuilds,
        used_static_kv_cache=static_cache is not None,
        kv_cache_bytes=0 if static_cache is None else static_cache.nbytes,
        peak_model_output_elements=peak_model_output_elements,
        model_dtype=str(next(model.parameters()).dtype).removeprefix("torch."),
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
    dtype_name: str = "float32",
) -> GenerationResult:
    """Load embedded model/tokenizer state and generate text."""

    device = select_device(device_name)
    inference_dtype = resolve_inference_dtype(dtype_name, device)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = ExperimentConfig.from_dict(checkpoint["config"])
    tokenizer = tokenizer_from_dict(checkpoint["tokenizer"])
    validate_checkpoint_tokenizer(checkpoint, tokenizer)
    model_config = config.model.with_vocab_size(tokenizer.vocab_size)
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(device=device, dtype=inference_dtype)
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
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="Model and KV cache inference dtype",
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
        dtype_name=args.dtype,
    )
    print(result.text)


if __name__ == "__main__":
    main()
