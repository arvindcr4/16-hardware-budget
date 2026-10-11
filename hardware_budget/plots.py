"""The demo's five charts + the break-it fallacy chart.

Every function writes one PNG and returns its path. All numbers come from
the calculator (and, where noted, from the calibration measurements).
"""

from __future__ import annotations

import numpy as np

from .plot_style import BASELINE, GRID, INK, INK2, MUTED, SERIES, apply_style, finish

apply_style()
import matplotlib.pyplot as plt  # noqa: E402

from .hardware import HARDWARE, HardwareSpec  # noqa: E402
from .model_spec import (  # noqa: E402
    LLAMA2_7B,
    LLAMA2_13B,
    LLAMA2_70B,
    LLAMA31_405B,
    MIXTRAL_8X7B,
    MLA_7B,
    ModelSpec,
)
from .roofline import attainable_flops, decode_point, prefill_point  # noqa: E402


def _cap_lines(ax, caps: list[tuple[str, float]], x=0.99):
    for label, gb in caps:
        ax.axhline(gb, color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.text(x, gb, f" {label} — {gb:.0f} GB", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8, color=INK2)


def roofline_chart(path: str, cpu_measured: HardwareSpec | None = None) -> str:
    """Log-log roofline envelopes with decode/prefill operating points."""
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    ai = np.logspace(-1, 4.3, 400)

    envs = [("H100-SXM", "fp16"), ("MI300X", "fp16"), ("RTX-4090", "fp16")]
    # hardware-name labels sit mid-plateau, clear of the operating points
    name_x = {"H100-SXM": 12, "MI300X": 700, "RTX-4090": 1000}
    for i, (key, prec) in enumerate(envs):
        hw = HARDWARE[key]
        y = [attainable_flops(hw, a, prec) / 1e12 for a in ai]
        ax.plot(ai, y, color=SERIES[i], lw=1.8, label=f"{hw.name} ({prec})")
        nx = name_x[key]
        ax.annotate(f"{hw.name} ({prec})",
                    (nx, attainable_flops(hw, nx, prec) / 1e12), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=8.5,
                    color=SERIES[i], fontweight="bold")
    cpu = cpu_measured or HARDWARE["DDR5-CPU"]
    y = [attainable_flops(cpu, a, "fp32") / 1e12 for a in ai]
    ax.plot(ai, y, color=SERIES[3], lw=1.8, label=f"{cpu.name} (fp32)")
    ax.annotate(f"{cpu.name} (fp32)",
                (700, attainable_flops(cpu, 700, "fp32") / 1e12), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=8.5,
                color=SERIES[3], fontweight="bold")

    # operating points: 7B and 70B land at nearly identical AI for decode B=1
    # and for prefill, so those get one shared vertical/label each
    h100 = HARDWARE["H100-SXM"]
    workloads = [
        ("decode B=1 (7B & 70B)", "o",
         [decode_point(LLAMA2_7B, h100, 1, 4096)]),
        ("decode B=32", "s",
         [decode_point(LLAMA2_7B, h100, 32, 4096),
          decode_point(LLAMA2_70B, h100, 32, 4096)]),
        ("prefill S=4096", "^",
         [prefill_point(LLAMA2_7B, h100, 4096)]),
    ]
    sublabels = [[""], ["7B ", "70B "], [""]]
    for (label, marker, pts), subs in zip(workloads, sublabels):
        for pt, sub in zip(pts, subs):
            for i, (key, prec) in enumerate(envs):
                hw = HARDWARE[key]
                yv = attainable_flops(hw, pt.intensity, prec) / 1e12
                ax.plot(pt.intensity, yv, marker, ms=7, mfc="none",
                        mec=SERIES[i], mew=1.6, zorder=5)
            yv = attainable_flops(cpu, pt.intensity, "fp32") / 1e12
            ax.plot(pt.intensity, yv, marker, ms=7, mfc="none",
                    mec=SERIES[3], mew=1.6, zorder=5)
            ax.axvline(pt.intensity, color=GRID, lw=0.8, zorder=0)
            ax.annotate(f"{sub}{label}", (pt.intensity, 3.6e-2),
                        rotation=90, fontsize=7.5, color=INK2,
                        ha="center", va="bottom")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(3e-2, 4e3)
    handles = [plt.Line2D([], [], marker=m, ls="none", mfc="none", mec=INK2,
                          label=lbl) for lbl, m, _ in workloads]
    ax.legend(handles=handles, loc="center right", fontsize=8.5)
    finish(ax, "Roofline: fp16 decode lives at ~1 FLOP/byte, far left of every ridge",
           "arithmetic intensity (FLOP / byte)", "attainable TFLOP/s")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def kv_cache_chart(path: str) -> str:
    """KV-cache GB vs context for MHA / GQA / MLA bodies vs VRAM ceilings."""
    gqa_7b = ModelSpec(name="GQA-8", n_layers=32, d_model=4096, n_heads=32,
                       n_kv_heads=8, d_ff=11008, vocab_size=32000)
    variants = [
        (LLAMA2_7B, "MHA (32 KV heads)"),
        (gqa_7b, "GQA (8 KV heads)"),
        (MLA_7B, "MLA-style (576-d latent)"),
    ]
    ctx = np.logspace(np.log10(1024), np.log10(1_048_576), 200)
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    for i, (m, label) in enumerate(variants):
        gb = m.kv_bytes_per_token("fp16") * ctx / 1e9
        ax.plot(ctx, gb, color=SERIES[i], lw=1.8)
        ax.annotate(label, (ctx[-1], gb[-1]), xytext=(-6, 4),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=SERIES[i], fontweight="bold")
    _cap_lines(ax, [("RTX 4090", 24), ("H100", 80), ("MI300X / B200", 192)], x=0.35)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1024, 4096, 16384, 65536, 262144, 1048576],
                  ["1k", "4k", "16k", "64k", "256k", "1M"])
    finish(ax, "KV cache vs context, 7B body at fp16 (batch 1) — why GQA/MLA exist",
           "context length (tokens)", "KV-cache size (GB)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def decode_tps_chart(path: str) -> str:
    """Predicted decode tok/s per device, batch 1 vs 32 (int4 7B, ctx 512)."""
    keys = ["B200", "H100-SXM", "MI300X", "RTX-4090", "RTX-3090", "M3-Max", "DDR5-CPU"]
    b1, b32, bounds = [], [], []
    for k in keys:
        p1 = decode_point(LLAMA2_7B, HARDWARE[k], 1, 512, weight_precision="int4")
        p32 = decode_point(LLAMA2_7B, HARDWARE[k], 32, 512, weight_precision="int4")
        b1.append(p1.tokens_per_s)
        b32.append(p32.tokens_per_s)
        bounds.append((p1.bound, p32.bound))
    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    r1 = ax.bar(x - w / 2 - 0.015, b1, w, color=SERIES[0], label="batch 1")
    r2 = ax.bar(x + w / 2 + 0.015, b32, w, color=SERIES[1], label="batch 32")
    for rects, vals, which in ((r1, b1, 0), (r2, b32, 1)):
        for rect, v, bd in zip(rects, vals, bounds):
            tag = "C" if bd[which] == "compute" else "B"
            ax.annotate(f"{v:,.0f}\n[{tag}]", (rect.get_x() + rect.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.2, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(top=max(b32) * 6)
    ax.set_xticks(x, [HARDWARE[k].name.replace(" ", "\n", 1) for k in keys], fontsize=8.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    finish(ax, "Predicted decode throughput — Llama-7B int4, context 512\n"
               "[B]=bandwidth / [C]=compute bound: weak-compute devices flip first",
           "", "aggregate tokens / s (log)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def weight_memory_chart(path: str) -> str:
    """Weight bytes per model x precision vs device capacity lines."""
    models = [LLAMA2_7B, LLAMA2_13B, MIXTRAL_8X7B, LLAMA2_70B, LLAMA31_405B]
    precisions = ["fp16", "int8", "int4"]
    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for i, prec in enumerate(precisions):
        gb = [m.weight_bytes(prec) / 1e9 for m in models]
        rects = ax.bar(x + (i - 1) * (w + 0.02), gb, w, color=SERIES[i], label=prec)
        for rect, v in zip(rects, gb):
            ax.annotate(f"{v:.0f}", (rect.get_x() + rect.get_width() / 2, v),
                        xytext=(0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=INK2)
    _cap_lines(ax, [("RTX 4090", 24), ("H100", 80), ("MI300X / B200", 192)], x=0.155)
    ax.set_yscale("log")
    ax.set_xticks(x, [m.name for m in models], fontsize=8.5)
    ax.legend(loc="upper left", fontsize=9, title="weights stored at", title_fontsize=8)
    ax.grid(axis="x", visible=False)
    finish(ax, "Weight memory vs precision — what fits on one device",
           "", "weight bytes (GB, log)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def calibration_chart(path: str, calib: dict) -> str:
    """Predicted vs measured decode tokens/s on this box, with the 2x band."""
    pts = calib["points"]
    pred = np.array([p["predicted_tps"] for p in pts])
    meas = np.array([p["measured_tps"] for p in pts])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    lo, hi = min(pred.min(), meas.min()) / 3, max(pred.max(), meas.max()) * 3
    line = np.array([lo, hi])
    ax.fill_between(line, line / 2, line * 2, color=GRID, alpha=0.6,
                    label="within 2×", lw=0)
    ax.plot(line, line, color=BASELINE, lw=1.2, ls=(0, (4, 3)))
    ax.plot(pred, meas, "o", ms=9, mfc="none", mec=SERIES[0], mew=2.0)
    for p in pts:
        ax.annotate(
            f"B={p['batch']} ({p['bound']}-bound)\n"
            f"×{p['ratio_pred_over_meas']:.2f} optimistic",
            (p["predicted_tps"], p["measured_tps"]),
            xytext=(10, -4), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000) if lo <= t <= hi]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.legend(loc="upper left", fontsize=9)
    mm, cp = calib["matmul"]["gflops"], calib["copy_bw"]["gbs"]
    ax.text(0.03, 0.86,
            f"measured ceilings (median):\n{mm:.0f} GFLOP/s matmul · {cp:.1f} GB/s copy",
            transform=ax.transAxes, fontsize=8, color=INK2, va="top")
    finish(ax, f"Roofline vs reality — {calib['model']['name']} decode on this CPU",
           "roofline-predicted tokens / s", "measured tokens / s")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fallacy_chart(path: str, calib: dict) -> str:
    """Break-it: predicting decode speed from TFLOPs alone vs the roofline.

    The classic fallacy 'X TFLOPs / model FLOPs = tokens/sec' ignores that
    batch-1 decode reads every weight byte per token; the roofline (and the
    measurement on this box) sit an order of magnitude or more below it.
    """
    groups, naive, roof, measured = [], [], [], []

    # this box: calib model, fp32, measured ceilings
    from .calibrate import measured_hardware_spec
    from .model_spec import CALIB_CPU
    p0 = calib["points"][0]
    hw_meas = measured_hardware_spec(p0["ceiling_gflops"], p0["ceiling_bw_gbs"])
    f = CALIB_CPU.flops_per_token(p0["context"])
    groups.append(f"this CPU\n{CALIB_CPU.name} fp32")
    naive.append(hw_meas.peak_flops("fp32") / f)
    roof.append(p0["predicted_tps"])
    measured.append(p0["measured_tps"])

    for key, m, prec, ctx in (("H100-SXM", LLAMA2_7B, "fp16", 4096),
                              ("RTX-4090", LLAMA2_7B, "int4", 4096)):
        hw = HARDWARE[key]
        pt = decode_point(m, hw, 1, ctx, weight_precision=prec)
        groups.append(f"{hw.name}\n{m.name} {prec}")
        naive.append(hw.peak_flops(pt.compute_precision) / m.flops_per_token(ctx))
        roof.append(pt.tokens_per_s)
        measured.append(None)

    x = np.arange(len(groups))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    r1 = ax.bar(x - w - 0.02, naive, w, color=SERIES[1], label="TFLOPs-only fallacy")
    r2 = ax.bar(x, roof, w, color=SERIES[0], label="roofline prediction")
    meas_x = [xi for xi, mv in zip(x, measured) if mv]
    meas_v = [mv for mv in measured if mv]
    r3 = ax.bar([xi + w + 0.02 for xi in meas_x], meas_v, w, color=SERIES[2],
                label="measured (this box)")
    for rects, vals in ((r1, naive), (r2, roof), (r3, meas_v)):
        for rect, v in zip(rects, vals):
            ax.annotate(f"{v:,.0f}", (rect.get_x() + rect.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=7.5, color=INK2)
    for xi, n, r in zip(x, naive, roof):
        ax.annotate(f"×{n / r:,.0f} off", (xi - w / 2 - 0.02, n),
                    xytext=(0, 16), textcoords="offset points", ha="center",
                    fontsize=9, color=INK, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(top=max(naive) * 30)
    ax.set_xticks(x, groups, fontsize=8.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    finish(ax, "The fallacy: batch-1 decode tokens/s ≠ TFLOPs ÷ model FLOPs",
           "", "decode tokens / s (log)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
