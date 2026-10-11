"""HardwareSpec: an embedded table of public accelerator specs.

All TFLOPS figures are DENSE (no 2:1 structured sparsity — datasheets often
headline the sparse number, which is 2x the dense one). "tflops" maps a
compute precision to peak dense tensor/matrix throughput in TFLOP/s
(TOPS for int8). Bandwidth is peak memory bandwidth; memory is per-device
capacity. Entries marked estimate=True are community/derived numbers where
the vendor publishes no official TFLOPS figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HardwareSpec:
    """One accelerator: peak dense TFLOP/s per precision, memory, bandwidth."""

    name: str
    tflops: dict[str, float]  # precision -> peak dense TFLOP/s
    mem_gb: float             # device memory capacity, GB
    bw_gbps: float            # peak memory bandwidth, GB/s
    kind: str = "gpu"         # gpu | apu | cpu
    source: str = ""
    estimate: bool = False

    def peak_flops(self, precision: str) -> float:
        """Peak dense FLOP/s at `precision` (raises KeyError if unlisted)."""
        try:
            return self.tflops[precision] * 1e12
        except KeyError:
            raise KeyError(
                f"{self.name} lists no {precision!r} rate; has {sorted(self.tflops)}"
            ) from None

    def bandwidth_bps(self) -> float:
        """Peak memory bandwidth in bytes/s."""
        return self.bw_gbps * 1e9

    def mem_bytes(self) -> float:
        """Memory capacity in bytes (GB = 1e9 B, matching datasheets)."""
        return self.mem_gb * 1e9

    def ridge_point(self, precision: str) -> float:
        """Roofline ridge point at `precision`: FLOP/byte where the
        compute roof meets the bandwidth roof. Kernels with lower
        arithmetic intensity are bandwidth-bound on this device."""
        return self.peak_flops(precision) / self.bandwidth_bps()


HARDWARE: dict[str, HardwareSpec] = {
    "H100-SXM": HardwareSpec(
        name="H100 SXM",
        tflops={"fp32": 67.0, "tf32": 494.5, "fp16": 989.5, "bf16": 989.5,
                "fp8": 1979.0, "int8": 1979.0},
        mem_gb=80.0, bw_gbps=3350.0,
        source="NVIDIA H100 Tensor Core GPU datasheet (dense = sparse/2)",
    ),
    "B200": HardwareSpec(
        name="B200",
        tflops={"tf32": 1125.0, "fp16": 2250.0, "bf16": 2250.0,
                "fp8": 4500.0, "int8": 4500.0, "fp4": 9000.0},
        mem_gb=192.0, bw_gbps=8000.0,
        source="NVIDIA Blackwell architecture / HGX B200 datasheet (dense)",
    ),
    "MI300X": HardwareSpec(
        name="MI300X",
        tflops={"fp32": 163.4, "fp16": 1307.4, "bf16": 1307.4,
                "fp8": 2614.9, "int8": 2614.9},
        mem_gb=192.0, bw_gbps=5300.0,
        source="AMD Instinct MI300X data sheet (matrix peak, dense)",
    ),
    "RTX-4090": HardwareSpec(
        name="RTX 4090",
        tflops={"fp32": 82.6, "fp16": 165.2, "bf16": 165.2,
                "fp8": 330.3, "int8": 660.6},
        mem_gb=24.0, bw_gbps=1008.0,
        source="NVIDIA Ada GPU architecture whitepaper "
               "(tensor, FP32 accumulate, dense; INT8 dense TOPS)",
    ),
    "RTX-3090": HardwareSpec(
        name="RTX 3090",
        tflops={"fp32": 35.6, "fp16": 71.0, "bf16": 71.0, "int8": 284.0},
        mem_gb=24.0, bw_gbps=936.2,
        source="NVIDIA Ampere GA102 GPU architecture whitepaper "
               "(tensor, FP32 accumulate, dense)",
    ),
    "M3-Max": HardwareSpec(
        name="Apple M3 Max",
        tflops={"fp32": 14.2, "fp16": 14.2},
        mem_gb=128.0, bw_gbps=400.0,
        kind="apu",
        source="Apple M3 family press release (128 GB unified, 400 GB/s); "
               "GPU TFLOPS is a community estimate (40-core @ ~1.39 GHz), "
               "fp16 conservatively taken at the fp32 rate",
        estimate=True,
    ),
    "DDR5-CPU": HardwareSpec(
        name="DDR5 desktop CPU",
        tflops={"fp32": 1.2},
        mem_gb=64.0, bw_gbps=89.6,
        kind="cpu",
        source="Generic 8-core Zen4-class: 8 cores x 32 fp32 FLOP/cycle x "
               "~4.7 GHz ~= 1.2 TFLOP/s; 2-channel DDR5-5600 = 89.6 GB/s "
               "(JEDEC). Estimates by construction",
        estimate=True,
    ),
}
