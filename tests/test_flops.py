"""FLOPs formula vs torch profiler counts on the real tiny model."""

import torch
from torch.profiler import ProfilerActivity, profile

from hardware_budget import ModelSpec
from hardware_budget.tiny_transformer import TinyLM

SPEC = ModelSpec(
    name="prof", n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
    d_ff=128, vocab_size=97, gated_ffn=True,
)


def _profiled_flops(fn) -> float:
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
        with torch.no_grad():
            fn()
    return sum(e.flops for e in prof.key_averages() if e.flops)


def test_decode_flops_formula_matches_profiler():
    torch.manual_seed(0)
    model = TinyLM(SPEC, max_pos=64).eval()
    context_before = 17
    batch = 1
    cache = model.new_cache(batch, 64)
    model.prefill_into_cache(torch.randint(0, 97, (batch, context_before)), cache)
    tok = torch.randint(0, 97, (batch, 1))
    flops = _profiled_flops(lambda: model.decode_step(tok, cache, context_before))
    # decoding attends over context_before + 1 keys (cache incl. current tok)
    expect = SPEC.flops_per_token(context=context_before + 1)
    assert abs(flops - expect) / expect < 0.05, (flops, expect)


def test_decode_flops_scale_with_batch():
    torch.manual_seed(0)
    model = TinyLM(SPEC, max_pos=64).eval()
    batch, t = 3, 9
    cache = model.new_cache(batch, 64)
    model.prefill_into_cache(torch.randint(0, 97, (batch, t)), cache)
    tok = torch.randint(0, 97, (batch, 1))
    flops = _profiled_flops(lambda: model.decode_step(tok, cache, t))
    expect = batch * SPEC.flops_per_token(context=t + 1)
    assert abs(flops - expect) / expect < 0.05


def test_prefill_flops_noncausal_matches_profiler():
    # torch computes the full S x S attention matmul (mask applied after),
    # so the profiler should match the causal=False closed form.
    torch.manual_seed(0)
    model = TinyLM(SPEC, max_pos=64).eval()
    s = 24
    toks = torch.randint(0, 97, (1, s))
    flops = _profiled_flops(lambda: model(toks))
    expect = SPEC.prefill_flops(s, causal=False)
    assert abs(flops - expect) / expect < 0.05

    # and the causal form is smaller, approaching half the attention term
    assert SPEC.prefill_flops(s, causal=True) < expect


def test_flops_per_token_closed_form_pieces():
    # matmul params: attn + gated ffn + lm-head matmul, times 2 FLOPs/MAC,
    # plus 4 * L * d * T for QK^T and AV.
    s = SPEC
    attn = 64 * 64 + 2 * 64 * (2 * 16) + 64 * 64
    ffn = 3 * 64 * 128
    lm = 64 * 97
    assert s.matmul_params == 2 * (attn + ffn) + lm
    t = 10
    assert s.flops_per_token(t) == 2 * s.matmul_params + 4 * 2 * 64 * t
