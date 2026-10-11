"""hardware_budget — FLOPs / bandwidth / memory / precision accounting for LLMs.

A hardware-budget calculator library: closed-form model accounting
(params, weight bytes, per-token FLOPs, KV-cache bytes), an embedded table
of cited public accelerator specs, a roofline model for decode/prefill
throughput, and solvers for concrete sizing questions (max context,
min GPUs, critical batch).
"""

from .precision import BYTES_PER_PARAM, bytes_per_param
from .model_spec import (
    ModelSpec,
    LLAMA2_7B,
    LLAMA2_13B,
    LLAMA2_70B,
    LLAMA31_405B,
    MIXTRAL_8X7B,
    MLA_7B,
    CALIB_CPU,
)
from .hardware import HardwareSpec, HARDWARE
from .roofline import (
    OperatingPoint,
    attainable_flops,
    decode_point,
    prefill_point,
    critical_decode_batch,
    pick_compute_precision,
)
from .sizing import max_context, min_gpus

__all__ = [
    "BYTES_PER_PARAM",
    "bytes_per_param",
    "ModelSpec",
    "LLAMA2_7B",
    "LLAMA2_13B",
    "LLAMA2_70B",
    "LLAMA31_405B",
    "MIXTRAL_8X7B",
    "MLA_7B",
    "CALIB_CPU",
    "HardwareSpec",
    "HARDWARE",
    "OperatingPoint",
    "attainable_flops",
    "decode_point",
    "prefill_point",
    "critical_decode_batch",
    "pick_compute_precision",
    "max_context",
    "min_gpus",
]
