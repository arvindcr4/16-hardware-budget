"""Honest calibration: does the roofline predict THIS machine?

Measures the box's achieved GEMM GFLOP/s and copy bandwidth, builds a
HardwareSpec("this CPU (measured)") from those ceilings, then decodes a
real ~114M-param transformer and compares measured tokens/sec against the
roofline prediction at the same operating point. The target is agreement
within ~2x — the roofline is an optimistic envelope (it ignores Python/op
dispatch, softmax/norms, and the gap between copy bandwidth and the
effective bandwidth of streaming many separate weight matrices).

Robustness: this box runs other jobs, so the ceilings are re-measured
immediately before each decode point (a ceiling from a quiet moment must
not be compared against a decode from a contended one), every timing is
best-of-N, and the 1-minute load average is recorded alongside the
results.
"""

from __future__ import annotations

import os
import statistics

import torch

from .bench import measure_copy_bandwidth_gbs, measure_decode, measure_matmul_gflops
from .hardware import HardwareSpec
from .model_spec import CALIB_CPU, ModelSpec
from .roofline import decode_point
from .tiny_transformer import TinyLM


def measured_hardware_spec(gflops: float, bw_gbs: float, mem_gb: float = 8.0) -> HardwareSpec:
    """HardwareSpec built from measured ceilings (fp32 compute)."""
    return HardwareSpec(
        name="this CPU (measured)",
        tflops={"fp32": gflops / 1000.0},
        mem_gb=mem_gb,
        bw_gbps=bw_gbs,
        kind="cpu",
        source="measured on this box by hardware_budget.bench",
        estimate=False,
    )


def run_calibration(
    spec: ModelSpec = CALIB_CPU,
    batches=(1, 2, 4),
    prompt_len: int = 16,
    steps: int = 64,
    runs: int = 4,
    seed: int = 0,
) -> dict:
    """Full calibration run; returns a JSON-serializable results dict."""
    torch.manual_seed(seed)

    model = TinyLM(spec, max_pos=prompt_len + steps + 8).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == spec.param_count(), "torch model disagrees with formula"

    points, gflops_seen, bw_seen = [], [], []
    for b in batches:
        # ceilings measured adjacent in time to this decode point — once
        # before and once after the decode, keeping the max (a ceiling is a
        # capability; contention can only push a sample down)
        mm1 = measure_matmul_gflops(sizes=(1536,), iters=4)
        cp1 = measure_copy_bandwidth_gbs(mb=96, iters=6)
        meas = measure_decode(
            model, batch=b, prompt_len=prompt_len, steps=steps, runs=runs, seed=seed
        )
        mm2 = measure_matmul_gflops(sizes=(1536,), iters=4)
        cp2 = measure_copy_bandwidth_gbs(mb=96, iters=6)
        mm = {"gflops": max(mm1["gflops"], mm2["gflops"])}
        cp = {"gbs": max(cp1["gbs"], cp2["gbs"])}
        gflops_seen.append(mm["gflops"])
        bw_seen.append(cp["gbs"])
        hw = measured_hardware_spec(mm["gflops"], cp["gbs"])
        pred = decode_point(
            spec, hw,
            batch=b,
            context=round(meas["mean_context"]),
            weight_precision="fp32",
            compute_precision="fp32",
        )
        points.append({
            "batch": b,
            "measured_tps": meas["tokens_per_s"],
            "predicted_tps": pred.tokens_per_s,
            "ratio_pred_over_meas": pred.tokens_per_s / meas["tokens_per_s"],
            "bound": pred.bound,
            "context": round(meas["mean_context"]),
            "step_time_ms": meas["step_time_s"] * 1e3,
            "pred_step_time_ms": pred.time_s * 1e3,
            "ceiling_gflops": mm["gflops"],
            "ceiling_bw_gbs": cp["gbs"],
        })

    return {
        "cpu_threads": torch.get_num_threads(),
        "loadavg_1min": os.getloadavg()[0],
        "matmul": {"gflops": statistics.median(gflops_seen), "per_point": gflops_seen},
        "copy_bw": {"gbs": statistics.median(bw_seen), "per_point": bw_seen},
        "model": {"name": spec.name, "params": n_params,
                  "weight_mb_fp32": spec.weight_bytes("fp32") / 1e6},
        "hardware": {"gflops": statistics.median(gflops_seen),
                     "bw_gbs": statistics.median(bw_seen)},
        "points": points,
    }
