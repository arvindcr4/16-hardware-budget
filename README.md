# The Hardware Budget: FLOPs, Bandwidth, Memory, and Precision

> Project 16 of 34 — [Step-By-Step LLM Engineering Projects (2026 Edition)](https://x.com/TheAhmadOsman/status/2058745340895870985) by [@TheAhmadOsman](https://x.com/TheAhmadOsman)
>
> **Part IX: Efficient Attention And Hardware-Aware Modeling**

## Goal

LLM engineering is hardware-constrained. Build calculators and microbenchmarks connecting model shapes to accelerator limits: FLOPs vs bandwidth vs memory vs precision, from Blackwell FP4/FP8 and NVLink domains to TPU inference and MI300X-class HBM capacity.

## The project loop

1. **Build it.** Implement the core idea yourself before using the library version.
2. **Plot it.** Loss curves, latency curves, memory curves, attention heatmaps, routing histograms, entropy plots, or failure galleries.
3. **Break it.** Ablate the thing you just built and watch what changes.
4. **Explain it.** A short technical note: what you expected, what happened, what surprised you, what you'd try next.

## Artifacts to ship

- [x] **Implementation** — clean code with tests
- [x] **Notebook** — one reproducible experiment (`demo.py` script stands in for a notebook)
- [x] **Plots** — at least three charts showing behavior
- [x] **Failure gallery** — examples where the system breaks
- [x] **Write-up** — what I learned and what changed my mind

---

*Status: complete (toy scale) — calculator library + CPU roofline calibration, 20 tests green, 6 plots, TFLOPs-only break-it ablation.*

## Quickstart

```bash
pip install torch numpy matplotlib pytest
python demo.py   # ~1.5–2 min on 2 torch threads, peak RSS ~0.9 GB
pytest           # 20 tests
```

`demo.py` calibrates a roofline against this CPU (matmul GFLOP/s, copy GB/s, real tiny-transformer
decode), answers concrete sizing questions into `results/sizing_answers.txt`, and redraws all charts in `plots/`.

**What's in `hardware_budget/`:** `model_spec.py` (closed-form params, weight bytes, per-token FLOPs,
KV-cache bytes incl. GQA / MoE / MLA), `precision.py` (fp32…fp4 byte math), `hardware.py` (public specs for
H100 SXM, B200 incl. FP8/FP4, MI300X, RTX 4090/3090, M3 Max, DDR5 CPU), `roofline.py` (arithmetic intensity,
decode/prefill operating points, critical batch), `sizing.py` (max context, min GPUs), `bench.py` +
`calibrate.py` (microbenchmarks), `tiny_transformer.py` (reference model the FLOP/param formulas are
checked against with the torch profiler).

## Results

![roofline](plots/roofline.png)
Batch-1 fp16 decode sits at ~1 FLOP/byte — two orders of magnitude left of every GPU ridge (H100 ~295, MI300X ~250).
Batch 32 moves it right but still bandwidth-bound; only prefill (S=4096) reaches the flat compute roof.

![kv cache](plots/kv_cache_vs_context.png)
KV-cache bytes for a 7B body grow linearly with context: GQA (8 KV heads) cuts it 4× vs MHA and an MLA-style
576-d latent ~14×. MHA crosses an H100's whole 80 GB around 150k tokens, before the weights are even counted.

![decode tok/s](plots/decode_tokens_per_sec.png)
Predicted decode throughput for int4 Llama-7B at ctx 512 across devices, batch 1 vs 32. Batch 1 is bandwidth-bound
everywhere (ranked by GB/s: B200 > MI300X > H100 > …); at batch 32 the weak-compute devices (RTX 3090, M3 Max, DDR5 CPU)
flip to compute-bound first, so batching buys them only 3–19× instead of ~20×.

![weights vs precision](plots/weight_memory_vs_precision.png)
Weight footprint per precision against device capacities: Mixtral-8x7B fits one H100 only at int8 or below, Llama-2-70B
needs int4 for a 4090-class card pair, and 405B needs 12 H100s at fp16 vs 3 at int4 — even int4 (203 GB) misses a single 192 GB device.

![cpu calibration](plots/cpu_calibration.png)
Measured vs roofline-predicted decode on this CPU for a 114M-param model. B=1 lands within 1.5× of the prediction;
B=2/4 are 3.5–4.7× optimistic in this run (see caveat below).

## Failure gallery

**Break-it: drop the bandwidth roof (TFLOPs-only fallacy).**
![fallacy](plots/fallacy_tflops_only.png)
Predicting decode speed as `peak FLOP/s ÷ FLOPs-per-token` overestimates batch-1 throughput by ×14 on this CPU,
×42 for int4 Llama-2-7B on a 4090 and ×300 for fp16 Llama-2-7B on an H100 — faster chips make the fallacy *worse*,
because their FLOP/byte ridge is higher.

Other places the calculator says "no":
- **Mixtral-8x7B fp16 on one H100 → max context 0.** 93 GB of weights don't fit in 80 GB; the solver returns 0 rather than a negative context.
- **Llama-2-7B (MHA) at ctx 4096 → critical batch = ∞.** Per-sequence KV reads grow as fast as per-sequence FLOPs, so attention intensity is capped near 1 FLOP/byte and batching can never make decode compute-bound. Llama-2-70B (GQA) at ctx 256 turns compute-bound at B≈360 but also goes ∞ at ctx 4096.
- **Microbenchmark noise.** This box was shared with several other training jobs (1-min load average ≈10 during the run, recorded in `results/calibration.json`). The demo is pinned to 2 torch threads; matmul ceilings varied 75–158 GFLOP/s across sizes and the batched decode points were slowed more than B=1. Treat the CPU numbers as illustrative, not as a benchmark.

## Write-up

**Expected:** that the roofline would be a good first-order model, and that bigger batches would steadily push decode
toward compute-bound.
**What happened:** the roofline matched B=1 decode on this CPU within ~1.5× and every closed-form formula (params, FLOPs,
KV bytes) matches the torch model / profiler exactly in tests. But batching hits a wall I underestimated: once
context is long, KV reads are per-sequence, so arithmetic intensity saturates around 1 FLOP/byte (MHA) or ~8 (GQA)
no matter the batch.
**Surprised me:** how *badly* the TFLOPs-only estimate scales with better hardware (×300 off on H100), and that
KV-cache — not weights — is usually the binding memory constraint for long-context serving.
**Next:** add tensor-parallel communication (NVLink/NVL72 all-reduce cost) to the roofline, model speculative decoding
as a way to raise decode intensity, and re-run calibration on an idle machine with more threads.
