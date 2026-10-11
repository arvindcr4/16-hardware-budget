"""The roofline model: arithmetic intensity vs the hardware ridge point.

For a decode step of batch B at context T:
    FLOPs  = B * flops_per_token(T)
    bytes  = weight bytes read (once per step, batch-amortized)
             + B * T * kv_bytes_per_token   (each sequence re-reads its cache)
    time   = max(FLOPs / peak_flops, bytes / bandwidth)
    tokens/s (aggregate) = B / time

Arithmetic intensity AI = FLOPs / bytes; the step is bandwidth-bound when
AI < ridge point (peak_flops / bandwidth), compute-bound past it.
Activations, softmax and kernel-launch overheads are ignored — this is the
optimistic envelope the calibration section tests against reality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .hardware import HardwareSpec
from .model_spec import ModelSpec
from .precision import bytes_per_param

_COMPUTE_FALLBACK = ("bf16", "fp16", "fp32")


def pick_compute_precision(hw: HardwareSpec, weight_precision: str) -> str:
    """Compute precision used for a given stored-weight precision.

    Uses the weight precision itself when the device lists a rate for it,
    else falls back bf16 -> fp16 -> fp32 (quantized weights are normally
    dequantized and multiplied at half precision).
    """
    if weight_precision in hw.tflops:
        return weight_precision
    for p in _COMPUTE_FALLBACK:
        if p in hw.tflops:
            return p
    raise KeyError(f"{hw.name} lists no usable compute precision")


@dataclass(frozen=True)
class OperatingPoint:
    """One kernel/step placed on a device's roofline."""

    label: str
    flops: float             # FLOPs in the step
    bytes_moved: float       # bytes streamed from memory in the step
    intensity: float         # FLOP/byte
    compute_time_s: float
    bandwidth_time_s: float
    time_s: float            # max of the two
    tokens: int              # tokens produced by the step
    tokens_per_s: float      # aggregate throughput
    bound: str               # "bandwidth" | "compute"
    compute_precision: str

    @property
    def per_stream_tokens_per_s(self) -> float:
        """Tokens/s seen by one sequence in the batch (decode: 1 / time)."""
        return 1.0 / self.time_s


def attainable_flops(hw: HardwareSpec, intensity: float, precision: str) -> float:
    """Roofline envelope: min(peak compute, bandwidth * intensity)."""
    return min(hw.peak_flops(precision), hw.bandwidth_bps() * intensity)


def _make_point(
    label: str,
    flops: float,
    bytes_moved: float,
    tokens: int,
    hw: HardwareSpec,
    compute_precision: str,
) -> OperatingPoint:
    ct = flops / hw.peak_flops(compute_precision)
    bt = bytes_moved / hw.bandwidth_bps()
    t = max(ct, bt)
    return OperatingPoint(
        label=label,
        flops=flops,
        bytes_moved=bytes_moved,
        intensity=flops / bytes_moved,
        compute_time_s=ct,
        bandwidth_time_s=bt,
        time_s=t,
        tokens=tokens,
        tokens_per_s=tokens / t,
        bound="compute" if ct >= bt else "bandwidth",
        compute_precision=compute_precision,
    )


def decode_point(
    model: ModelSpec,
    hw: HardwareSpec,
    batch: int = 1,
    context: int = 0,
    weight_precision: str = "fp16",
    kv_precision: str | None = None,
    compute_precision: str | None = None,
) -> OperatingPoint:
    """Roofline placement of one decode step (B new tokens at context T)."""
    kv_precision = kv_precision or weight_precision
    compute_precision = compute_precision or pick_compute_precision(
        hw, weight_precision
    )
    flops = batch * model.flops_per_token(context)
    bytes_moved = model.weight_read_bytes_per_decode_step(
        weight_precision, batch
    ) + model.kv_cache_bytes(context, batch, kv_precision)
    return _make_point(
        f"{model.name} decode B={batch} T={context}",
        flops, bytes_moved, batch, hw, compute_precision,
    )


def prefill_point(
    model: ModelSpec,
    hw: HardwareSpec,
    seq_len: int,
    batch: int = 1,
    weight_precision: str = "fp16",
    kv_precision: str | None = None,
    compute_precision: str | None = None,
) -> OperatingPoint:
    """Roofline placement of a prefill pass over `seq_len` tokens.

    Bytes: weights once plus the KV cache written; activations ignored.
    Prefill is compute-bound on every realistic device/shape.
    """
    kv_precision = kv_precision or weight_precision
    compute_precision = compute_precision or pick_compute_precision(
        hw, weight_precision
    )
    flops = batch * model.prefill_flops(seq_len)
    bytes_moved = model.weight_read_bytes_per_decode_step(
        weight_precision, batch * seq_len
    ) + model.kv_cache_bytes(seq_len, batch, kv_precision)
    return _make_point(
        f"{model.name} prefill S={seq_len}",
        flops, bytes_moved, batch * seq_len, hw, compute_precision,
    )


def critical_decode_batch(
    model: ModelSpec,
    hw: HardwareSpec,
    context: int = 0,
    weight_precision: str = "fp16",
    kv_precision: str | None = None,
    compute_precision: str | None = None,
) -> float:
    """Batch size where decode flips from bandwidth- to compute-bound.

    Solve B*F/C = (W + B*K)/BW  ->  B* = (W/BW) / (F/C - K/BW), where F is
    FLOPs/token, W the weight bytes, K the per-sequence KV bytes at this
    context. Returns ``inf`` when per-token KV reads already cost more time
    than per-token compute (K/BW >= F/C): batching then adds bytes at least
    as fast as FLOPs and decode NEVER becomes compute-bound — the regime
    long-context MHA lives in, and the reason GQA/MLA exist.

    Dense models only (MoE weight traffic depends on B nonlinearly).
    """
    if model.is_moe:
        raise ValueError("critical_decode_batch: dense models only")
    kv_precision = kv_precision or weight_precision
    compute_precision = compute_precision or pick_compute_precision(
        hw, weight_precision
    )
    c = hw.peak_flops(compute_precision)
    bw = hw.bandwidth_bps()
    f = model.flops_per_token(context)
    w = model.weight_bytes(weight_precision)
    k = context * model.kv_bytes_per_token(kv_precision)
    denom = f / c - k / bw
    if denom <= 0:
        return math.inf
    return (w / bw) / denom
