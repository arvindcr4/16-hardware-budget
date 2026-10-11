"""CPU microbenchmarks: achieved GFLOP/s, achieved memory bandwidth,
and measured decode tokens/sec on the tiny transformer.

Best-of-N timing (min wall time) to reject scheduler noise; everything
runs on whatever thread count torch was configured with.
"""

from __future__ import annotations

import time

import torch

from .model_spec import ModelSpec
from .tiny_transformer import TinyLM


def _best_time(fn, iters: int, warmup: int = 2) -> float:
    """Minimum wall-clock seconds of `fn()` over `iters` runs."""
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def measure_matmul_gflops(sizes=(1024, 1536), iters: int = 6) -> dict:
    """Achieved fp32 GEMM GFLOP/s (best over sizes): the compute ceiling."""
    per_size = {}
    with torch.no_grad():
        for n in sizes:
            a = torch.randn(n, n)
            b = torch.randn(n, n)
            t = _best_time(lambda: a @ b, iters)
            per_size[n] = 2.0 * n**3 / t / 1e9
    return {"gflops": max(per_size.values()), "per_size": per_size}


def measure_copy_bandwidth_gbs(mb: int = 96, iters: int = 8) -> dict:
    """Achieved memory bandwidth from a large tensor copy (read + write).

    dst.copy_(src) moves 2x the tensor size over the bus; tensors are far
    larger than LLC so this measures DRAM, not cache.
    """
    n = mb * 1024 * 1024 // 4
    src = torch.randn(n)
    dst = torch.empty(n)
    with torch.no_grad():
        t = _best_time(lambda: dst.copy_(src), iters)
    gbs = 2.0 * src.numel() * 4 / t / 1e9
    return {"gbs": gbs, "mb": mb}


@torch.no_grad()
def measure_decode(
    model: TinyLM,
    batch: int = 1,
    prompt_len: int = 16,
    steps: int = 96,
    runs: int = 2,
    seed: int = 0,
) -> dict:
    """Greedy-decode `steps` tokens and report measured tokens/sec.

    Best of `runs` full decodes (background load only ever slows a run
    down). Returns the mean context during the timed region so the
    roofline prediction can use the matching operating point.
    """
    torch.manual_seed(seed)
    spec: ModelSpec = model.spec
    max_len = prompt_len + steps
    elapsed = float("inf")
    for _ in range(runs):
        cache = model.new_cache(batch, max_len)
        prompt = torch.randint(0, spec.vocab_size, (batch, prompt_len))
        logits = model.prefill_into_cache(prompt, cache)
        tok = logits[:, -1:].argmax(-1)
        t0 = time.perf_counter()
        for i in range(steps):
            logits = model.decode_step(tok, cache, prompt_len + i)
            tok = logits[:, -1:].argmax(-1)
        elapsed = min(elapsed, time.perf_counter() - t0)

    return {
        "batch": batch,
        "steps": steps,
        "elapsed_s": elapsed,
        "tokens_per_s": batch * steps / elapsed,
        "step_time_s": elapsed / steps,
        # context while decoding step i is prompt_len + i (cache incl. current)
        "mean_context": prompt_len + (steps + 1) / 2,
    }
