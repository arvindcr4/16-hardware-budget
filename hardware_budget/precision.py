"""Storage-precision byte widths.

These are *storage* widths (what sits in HBM/DRAM and moves over the memory
bus). Compute throughput at a given precision is a property of the hardware
(see :mod:`hardware_budget.hardware`), not of the storage format — e.g. int4
weights are normally dequantized and multiplied at fp16/bf16 rates.
"""

BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


def bytes_per_param(precision: str) -> float:
    """Bytes used to store one parameter (or one KV-cache element).

    Raises ``KeyError`` with the valid options for an unknown precision.
    """
    try:
        return BYTES_PER_PARAM[precision]
    except KeyError:
        raise KeyError(
            f"unknown precision {precision!r}; valid: {sorted(BYTES_PER_PARAM)}"
        ) from None
