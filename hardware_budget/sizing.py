"""Concrete sizing questions: max context, min GPUs.

(The third sizing question — the batch where decode turns compute-bound —
is :func:`hardware_budget.roofline.critical_decode_batch`.)
"""

from __future__ import annotations

import math

from .hardware import HardwareSpec
from .model_spec import ModelSpec


def max_context(
    model: ModelSpec,
    hw: HardwareSpec,
    weight_precision: str = "fp16",
    kv_precision: str | None = None,
    batch: int = 1,
    reserve_frac: float = 0.0,
) -> int:
    """Longest context whose KV cache still fits next to the weights.

    Solves  W + batch * T * kv_per_token <= (1 - reserve_frac) * mem
    exactly for integer T (floor). Returns 0 when the weights alone
    don't fit. `reserve_frac` sets aside memory for activations/framework
    overhead.
    """
    kv_precision = kv_precision or weight_precision
    budget = hw.mem_bytes() * (1.0 - reserve_frac) - model.weight_bytes(
        weight_precision
    )
    if budget < 0:
        return 0
    per_token = batch * model.kv_bytes_per_token(kv_precision)
    return int(budget // per_token)


def min_gpus(
    model: ModelSpec,
    hw: HardwareSpec,
    weight_precision: str = "fp16",
    context: int = 0,
    kv_precision: str | None = None,
    batch: int = 1,
    usable_frac: float = 0.9,
) -> int:
    """Fewest devices whose combined usable memory holds weights + KV.

    Pure capacity math (assumes weights and cache shard evenly, e.g.
    tensor parallel); interconnect and activation memory are ignored.
    """
    kv_precision = kv_precision or weight_precision
    need = model.weight_bytes(weight_precision) + model.kv_cache_bytes(
        context, batch, kv_precision
    )
    per_gpu = hw.mem_bytes() * usable_frac
    return max(1, math.ceil(need / per_gpu))
