"""Demo: calibrate the roofline against this CPU, answer sizing questions,
and draw the charts into plots/.

Run: python demo.py      (~1 minute; pinned to 2 torch threads)
"""

import json
import os
import pathlib
import random
import time

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
torch.set_num_threads(2)  # box is shared with other jobs; keep the footprint small
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

from hardware_budget import (  # noqa: E402
    HARDWARE,
    LLAMA2_7B,
    LLAMA2_70B,
    LLAMA31_405B,
    MIXTRAL_8X7B,
    critical_decode_batch,
    decode_point,
    max_context,
    min_gpus,
)
from hardware_budget.calibrate import measured_hardware_spec, run_calibration  # noqa: E402
from hardware_budget import plots  # noqa: E402

ROOT = pathlib.Path(__file__).parent
PLOTS = ROOT / "plots"
RESULTS = ROOT / "results"
PLOTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def sizing_answers() -> list[str]:
    """The concrete sizing questions, answered by the calculator."""
    h100, b200, g4090 = HARDWARE["H100-SXM"], HARDWARE["B200"], HARDWARE["RTX-4090"]
    lines = [
        "== Concrete sizing questions ==",
        "",
        "Max context before KV exceeds VRAM (batch 1, fp16 KV):",
        f"  Llama-2-7B  fp16 on RTX 4090 : {max_context(LLAMA2_7B, g4090):>10,} tokens",
        f"  Llama-2-7B  fp16 on H100     : {max_context(LLAMA2_7B, h100):>10,} tokens",
        f"  Llama-2-70B int4 on H100     : {max_context(LLAMA2_70B, h100, 'int4', kv_precision='fp16'):>10,} tokens",
        f"  Mixtral-8x7B fp16 on H100    : {max_context(MIXTRAL_8X7B, h100):>10,} tokens",
        "",
        "Min GPUs to hold the weights (90% usable memory):",
        f"  Llama-2-70B    fp16: H100 x {min_gpus(LLAMA2_70B, h100)},  B200 x {min_gpus(LLAMA2_70B, b200)},  RTX 4090 x {min_gpus(LLAMA2_70B, g4090)}",
        f"  Llama-3.1-405B fp16: H100 x {min_gpus(LLAMA31_405B, h100)},  B200 x {min_gpus(LLAMA31_405B, b200)}",
        f"  Llama-3.1-405B int4: H100 x {min_gpus(LLAMA31_405B, h100, 'int4')},  B200 x {min_gpus(LLAMA31_405B, b200, 'int4')}",
        "",
        "Batch where decode turns compute-bound (fp16, H100 SXM):",
        f"  Llama-2-70B (GQA) ctx 256 : B* = {critical_decode_batch(LLAMA2_70B, h100, 256):,.0f}",
        f"  Llama-2-70B (GQA) ctx 4096: B* = {critical_decode_batch(LLAMA2_70B, h100, 4096):,.0f}",
        f"  Llama-2-7B  (MHA) ctx 4096: B* = {critical_decode_batch(LLAMA2_7B, h100, 4096)}"
        "  <- per-token KV reads beat per-token FLOPs: batching never wins",
        "",
        "Decode operating points (fp16, ctx 4096, H100 SXM):",
    ]
    for b in (1, 32, 256):
        pt = decode_point(LLAMA2_7B, h100, b, 4096)
        lines.append(
            f"  Llama-2-7B  B={b:<4} AI={pt.intensity:7.2f} FLOP/B  "
            f"{pt.tokens_per_s:>9,.0f} tok/s  [{pt.bound}-bound]"
        )
    return lines


def main() -> None:
    t_start = time.perf_counter()

    print("Calibrating against this box (matmul, copy, tiny-transformer decode)...")
    calib = run_calibration()
    (RESULTS / "calibration.json").write_text(json.dumps(calib, indent=2))
    print(f"  1-min load average during run: {calib['loadavg_1min']:.1f} "
          f"({calib['cpu_threads']} torch threads)")
    print(f"  matmul: median {calib['matmul']['gflops']:.0f} GFLOP/s "
          f"(per point: {[round(v) for v in calib['matmul']['per_point']]})")
    print(f"  copy bandwidth: median {calib['copy_bw']['gbs']:.1f} GB/s "
          f"(per point: {[round(v, 1) for v in calib['copy_bw']['per_point']]})")
    for p in calib["points"]:
        print(f"  decode B={p['batch']:>2}: measured {p['measured_tps']:8.1f} tok/s, "
              f"roofline {p['predicted_tps']:8.1f} tok/s "
              f"(x{p['ratio_pred_over_meas']:.2f} optimistic, {p['bound']}-bound)")

    answers = sizing_answers()
    (RESULTS / "sizing_answers.txt").write_text("\n".join(answers) + "\n")
    print()
    print("\n".join(answers))

    print("\nDrawing charts...")
    cpu_meas = measured_hardware_spec(calib["matmul"]["gflops"], calib["copy_bw"]["gbs"])
    print(" ", plots.roofline_chart(str(PLOTS / "roofline.png"), cpu_meas))
    print(" ", plots.kv_cache_chart(str(PLOTS / "kv_cache_vs_context.png")))
    print(" ", plots.decode_tps_chart(str(PLOTS / "decode_tokens_per_sec.png")))
    print(" ", plots.weight_memory_chart(str(PLOTS / "weight_memory_vs_precision.png")))
    print(" ", plots.calibration_chart(str(PLOTS / "cpu_calibration.png"), calib))
    print(" ", plots.fallacy_chart(str(PLOTS / "fallacy_tflops_only.png"), calib))

    print(f"\nDone in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
