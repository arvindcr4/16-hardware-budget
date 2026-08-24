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

- [ ] **Implementation** — clean code with tests
- [ ] **Notebook** — one reproducible experiment
- [ ] **Plots** — at least three charts showing behavior
- [ ] **Failure gallery** — examples where the system breaks
- [ ] **Write-up** — what I learned and what changed my mind

---

*Status: scaffolded — build in progress.*
