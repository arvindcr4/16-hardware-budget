"""Roofline algebra, ridge classification, and the sizing solvers."""

import math

import pytest

from hardware_budget import (
    HARDWARE,
    HardwareSpec,
    LLAMA2_7B,
    ModelSpec,
    attainable_flops,
    critical_decode_batch,
    decode_point,
    max_context,
    min_gpus,
    prefill_point,
)

# A hardware spec with round numbers so everything is hand-computable:
# 100 TFLOP/s fp16, 1 TB/s, 10 GB  ->  ridge point = 100 FLOP/byte.
TOY_HW = HardwareSpec(name="toy", tflops={"fp16": 100.0, "fp32": 25.0},
                      mem_gb=10.0, bw_gbps=1000.0)

TINY = ModelSpec(name="tiny", n_layers=2, d_model=8, n_heads=2, n_kv_heads=1,
                 d_ff=16, vocab_size=11, gated_ffn=False)


def test_arithmetic_intensity_hand_case():
    # By hand: F = flops_per_token(4) = 2*matmul + 4*2*8*4 = 2*1088 + 256
    # (matmul params: 2*(192+256) + 88 = 984... compute explicitly below)
    attn, ffn, lm = 192, 256, 8 * 11
    mat = 2 * (attn + ffn) + lm
    assert TINY.matmul_params == mat
    f = 2 * mat + 4 * 2 * 8 * 4
    w = TINY.param_count() * 2.0            # fp16 weights
    kv = 4 * TINY.kv_bytes_per_token("fp16")  # context 4
    pt = decode_point(TINY, TOY_HW, batch=1, context=4, weight_precision="fp16")
    assert pt.flops == pytest.approx(f)
    assert pt.bytes_moved == pytest.approx(w + kv)
    assert pt.intensity == pytest.approx(f / (w + kv))


def test_roofline_envelope_is_min_of_two_roofs():
    ridge = TOY_HW.ridge_point("fp16")
    assert ridge == pytest.approx(100.0)
    # below the ridge: bandwidth roof (slope = BW)
    assert attainable_flops(TOY_HW, 1.0, "fp16") == pytest.approx(1e12)
    assert attainable_flops(TOY_HW, 50.0, "fp16") == pytest.approx(50e12)
    # above the ridge: flat compute roof
    assert attainable_flops(TOY_HW, 1e4, "fp16") == pytest.approx(100e12)
    # continuous at the ridge
    assert attainable_flops(TOY_HW, ridge, "fp16") == pytest.approx(100e12)


def test_decode_time_is_max_of_compute_and_bandwidth_time():
    pt = decode_point(TINY, TOY_HW, batch=2, context=4, weight_precision="fp16")
    assert pt.time_s == pytest.approx(max(pt.compute_time_s, pt.bandwidth_time_s))
    assert pt.tokens_per_s == pytest.approx(2 / pt.time_s)
    assert pt.per_stream_tokens_per_s == pytest.approx(1 / pt.time_s)


def test_ridge_classification_flips_exactly_at_critical_batch():
    # needs GQA: MHA KV reads outrun compute even at short context (below)
    from hardware_budget import LLAMA2_70B
    hw, m = HARDWARE["H100-SXM"], LLAMA2_70B
    ctx = 256
    b_star = critical_decode_batch(m, hw, context=ctx)
    assert math.isfinite(b_star) and b_star > 1
    lo = decode_point(m, hw, batch=int(b_star * 0.98) or 1, context=ctx)
    hi = decode_point(m, hw, batch=int(b_star * 1.02) + 1, context=ctx)
    assert lo.bound == "bandwidth"
    assert hi.bound == "compute"
    # at exactly B* the two times are equal (evaluate continuously)
    f, c = m.flops_per_token(ctx), hw.peak_flops("fp16")
    w = m.weight_bytes("fp16")
    k = ctx * m.kv_bytes_per_token("fp16")
    assert b_star * f / c == pytest.approx((w + b_star * k) / hw.bandwidth_bps())


def test_long_context_mha_never_goes_compute_bound():
    # At 4k context, per-token KV reads outweigh per-token compute on H100:
    # batching adds bytes faster than the compute roof can absorb.
    b = critical_decode_batch(LLAMA2_7B, HARDWARE["H100-SXM"], context=4096)
    assert b == math.inf
    pt = decode_point(LLAMA2_7B, HARDWARE["H100-SXM"], batch=4096, context=4096)
    assert pt.bound == "bandwidth"


def test_prefill_is_compute_bound_and_faster_per_token():
    d = decode_point(LLAMA2_7B, HARDWARE["H100-SXM"], batch=1, context=2048)
    p = prefill_point(LLAMA2_7B, HARDWARE["H100-SXM"], seq_len=2048)
    assert p.bound == "compute"
    assert d.bound == "bandwidth"
    assert p.tokens_per_s > 50 * d.tokens_per_s  # prefill orders faster


def test_max_context_solver_inverts_kv_formula_exactly():
    # Custom hardware whose memory is exactly weights + T tokens of KV.
    t, batch = 1000, 2
    need = TINY.weight_bytes("fp16") + TINY.kv_cache_bytes(t, batch, "fp16")
    hw = HardwareSpec(name="x", tflops={"fp16": 1.0}, mem_gb=need / 1e9,
                      bw_gbps=1.0)
    assert max_context(TINY, hw, "fp16", batch=batch) == t
    hw_less = HardwareSpec(name="x", tflops={"fp16": 1.0},
                           mem_gb=(need - 1) / 1e9, bw_gbps=1.0)
    assert max_context(TINY, hw_less, "fp16", batch=batch) == t - 1
    # weights alone don't fit -> 0
    hw_none = HardwareSpec(name="x", tflops={"fp16": 1.0}, mem_gb=1e-9,
                           bw_gbps=1.0)
    assert max_context(TINY, hw_none, "fp16") == 0


def test_min_gpus_capacity_math():
    from hardware_budget import LLAMA31_405B, LLAMA2_70B
    h100 = HARDWARE["H100-SXM"]
    # 405B fp16 = 811.7 GB over 72 GB usable -> 12 GPUs; int4 -> 3
    assert min_gpus(LLAMA31_405B, h100, "fp16") == 12
    assert min_gpus(LLAMA31_405B, h100, "int4") == 3
    # 70B fp16 = 138 GB -> 2 x H100; fits one MI300X (172.8 usable)
    assert min_gpus(LLAMA2_70B, h100, "fp16") == 2
    assert min_gpus(LLAMA2_70B, HARDWARE["MI300X"], "fp16") == 1
    # KV pushes it over: 70B fp16 on H100 with big batched context
    assert min_gpus(LLAMA2_70B, h100, "fp16", context=131072, batch=8) > 2


def test_moe_weight_read_bytes_interpolate_with_batch():
    from hardware_budget import MIXTRAL_8X7B as m
    lo = m.weight_read_bytes_per_decode_step("fp16", batch=1)
    hi = m.weight_read_bytes_per_decode_step("fp16", batch=10_000)
    # B=1 reads top-k experts only; huge B reads the whole checkpoint
    assert lo < 0.5 * m.weight_bytes("fp16")
    assert hi == pytest.approx(m.weight_bytes("fp16"), rel=1e-6)
    # monotone in batch
    prev = lo
    for b in (2, 4, 8, 32, 128):
        cur = m.weight_read_bytes_per_decode_step("fp16", batch=b)
        assert cur > prev
        prev = cur
