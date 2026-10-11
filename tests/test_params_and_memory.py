"""Param-count, weight-byte, and KV-byte correctness."""

import torch

from hardware_budget import LLAMA2_7B, LLAMA2_70B, ModelSpec
from hardware_budget.tiny_transformer import TinyLM

TINY = ModelSpec(
    name="tiny", n_layers=2, d_model=8, n_heads=2, n_kv_heads=1,
    d_ff=16, vocab_size=11, gated_ffn=False,
)


def test_param_count_matches_hand_count():
    # embed 11*8=88; per layer: q 64 + k 32 + v 32 + o 64 = 192,
    # ffn 2*8*16=256, norms 16 -> 464; x2 layers = 928;
    # final norm 8; lm_head 88 -> 1112 total.
    assert TINY.embed_params == 88
    assert TINY.attn_params_per_layer == 192
    assert TINY.ffn_params_per_layer == 256
    assert TINY.param_count() == 1112


def test_param_count_matches_torch_model_sum():
    for spec in (
        TINY,
        ModelSpec(name="g", n_layers=3, d_model=24, n_heads=4, n_kv_heads=2,
                  d_ff=52, vocab_size=17, gated_ffn=True),
        ModelSpec(name="tied", n_layers=2, d_model=16, n_heads=2,
                  vocab_size=13, gated_ffn=True, tie_embeddings=True),
    ):
        model = TinyLM(spec, max_pos=32)
        assert sum(p.numel() for p in model.parameters()) == spec.param_count()


def test_known_model_param_counts():
    # Public checkpoints: Llama-2-7B has 6.738B params, 70B has 68.98B.
    assert abs(LLAMA2_7B.param_count() / 1e9 - 6.738) < 0.01
    assert abs(LLAMA2_70B.param_count() / 1e9 - 68.98) < 0.01


def test_moe_total_vs_active_params():
    dense = ModelSpec(name="d", n_layers=2, d_model=8, n_heads=2,
                      n_kv_heads=1, d_ff=16, vocab_size=11, gated_ffn=False)
    moe = ModelSpec(name="m", n_layers=2, d_model=8, n_heads=2, n_kv_heads=1,
                    d_ff=16, vocab_size=11, gated_ffn=False,
                    moe_num_experts=4, moe_top_k=1)
    expert = 2 * 8 * 16  # 256
    router = 8 * 4       # 32 per layer
    # total: dense + 3 extra experts per layer + router per layer
    assert moe.param_count() == dense.param_count() + 2 * (3 * expert + router)
    # active: dense + router only (top-1 of equal-sized experts)
    assert moe.active_param_count() == dense.param_count() + 2 * router


def test_precision_byte_math():
    n = TINY.param_count()
    assert TINY.weight_bytes("fp32") == 4 * n
    assert TINY.weight_bytes("fp16") == 2 * n
    assert TINY.weight_bytes("bf16") == 2 * n
    assert TINY.weight_bytes("int8") == n
    assert TINY.weight_bytes("int4") == n / 2
    # exact ratios
    assert TINY.weight_bytes("fp32") == 8 * TINY.weight_bytes("int4")


def test_kv_bytes_formula_matches_real_tensor_nbytes():
    spec = ModelSpec(name="kv", n_layers=3, d_model=16, n_heads=4,
                     n_kv_heads=2, d_ff=32, vocab_size=11, gated_ffn=False)
    model = TinyLM(spec, max_pos=16)
    batch, t = 2, 5
    cache = model.new_cache(batch, t)  # fp32 tensors sized exactly to t
    model.prefill_into_cache(torch.randint(0, 11, (batch, t)), cache)
    nbytes = sum(k.nbytes + v.nbytes for k, v in cache)
    assert nbytes == spec.kv_cache_bytes(context=t, batch=batch, precision="fp32")
    # per-token closed form: 2 * L * kvh * dh * 4 bytes
    assert spec.kv_bytes_per_token("fp32") == 2 * 3 * 2 * 4 * 4.0


def test_mla_latent_kv_bytes():
    mla = ModelSpec(name="mla", n_layers=2, d_model=8, n_heads=2,
                    n_kv_heads=1, d_ff=16, vocab_size=11, gated_ffn=False,
                    kv_latent_dim=6)
    assert mla.kv_bytes_per_token("fp16") == 2 * 6 * 2.0  # L * latent * bytes
    # much smaller than the standard cache of the same shape
    assert mla.kv_bytes_per_token("fp16") < TINY.kv_bytes_per_token("fp16")
