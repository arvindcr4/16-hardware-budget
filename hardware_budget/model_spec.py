"""ModelSpec: closed-form transformer accounting.

Conventions (Llama-style decoder):
  * no biases anywhere; RMSNorm (weight only) x2 per layer + final norm
  * attention: q proj d_model->d_model, k/v projs d_model->n_kv_heads*d_head,
    o proj d_model->d_model, with d_head = d_model // n_heads (GQA when
    n_kv_heads < n_heads)
  * FFN: gated (SwiGLU-style, 3 matrices d_model x d_ff) or plain (2 matrices)
  * RoPE positions (no positional parameters)
  * optional MoE: each layer's FFN is replaced by `moe_num_experts` expert FFNs
    plus a router matrix d_model x moe_num_experts; `moe_top_k` experts are
    active per token
  * optional MLA-style KV compression: `kv_latent_dim` elements cached per
    token per layer instead of 2 * n_kv_heads * d_head

FLOPs convention: 1 multiply-accumulate = 2 FLOPs. Per-token forward FLOPs
~= 2 * (matmul params) + attention score/value terms; embedding lookup,
norms and softmax are excluded (they are negligible and are also not counted
by torch's profiler, which the tests compare against).
"""

from __future__ import annotations

from dataclasses import dataclass

from .precision import bytes_per_param


@dataclass(frozen=True)
class ModelSpec:
    """Shape of a decoder-only transformer, with closed-form accounting."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int | None = None  # None -> n_heads (MHA)
    d_ff: int | None = None        # None -> 4 * d_model
    vocab_size: int = 32000
    gated_ffn: bool = True         # SwiGLU-style: 3 FFN matrices instead of 2
    tie_embeddings: bool = False
    moe_num_experts: int = 0       # 0 -> dense FFN
    moe_top_k: int = 2             # active experts per token (MoE only)
    kv_latent_dim: int | None = None  # MLA-style compressed KV per token/layer

    # ---------------------------------------------------------------- shapes
    @property
    def kv_heads(self) -> int:
        """Number of KV heads (falls back to n_heads for MHA)."""
        return self.n_kv_heads if self.n_kv_heads is not None else self.n_heads

    @property
    def ffn_dim(self) -> int:
        """FFN inner width (falls back to 4 * d_model)."""
        return self.d_ff if self.d_ff is not None else 4 * self.d_model

    @property
    def d_head(self) -> int:
        """Per-head width; d_model must divide evenly by n_heads."""
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        return self.d_model // self.n_heads

    @property
    def is_moe(self) -> bool:
        """True when the FFN is a mixture of experts."""
        return self.moe_num_experts > 0

    # ------------------------------------------------------- param counting
    @property
    def embed_params(self) -> int:
        """Input token-embedding table parameters."""
        return self.vocab_size * self.d_model

    @property
    def attn_params_per_layer(self) -> int:
        """q, k, v, o projection parameters for one layer."""
        d, dh, kvh = self.d_model, self.d_head, self.kv_heads
        return d * d + 2 * d * (kvh * dh) + d * d

    @property
    def ffn_params_per_expert(self) -> int:
        """Parameters of one FFN (one expert, for MoE)."""
        mats = 3 if self.gated_ffn else 2
        return mats * self.d_model * self.ffn_dim

    @property
    def router_params_per_layer(self) -> int:
        """Router matrix parameters per layer (0 for dense models)."""
        return self.d_model * self.moe_num_experts if self.is_moe else 0

    @property
    def ffn_params_per_layer(self) -> int:
        """Total FFN parameters per layer (all experts + router for MoE)."""
        if self.is_moe:
            return (
                self.moe_num_experts * self.ffn_params_per_expert
                + self.router_params_per_layer
            )
        return self.ffn_params_per_expert

    @property
    def norm_params(self) -> int:
        """RMSNorm weights: two per layer plus the final norm."""
        return (2 * self.n_layers + 1) * self.d_model

    @property
    def lm_head_params(self) -> int:
        """Output projection parameters (0 if tied to the embedding)."""
        return 0 if self.tie_embeddings else self.d_model * self.vocab_size

    def param_count(self) -> int:
        """Total stored parameters (closed form)."""
        per_layer = self.attn_params_per_layer + self.ffn_params_per_layer
        return (
            self.embed_params
            + self.n_layers * per_layer
            + self.norm_params
            + self.lm_head_params
        )

    def active_param_count(self) -> int:
        """Parameters touched per token (MoE: only top-k experts count)."""
        if not self.is_moe:
            return self.param_count()
        active_ffn = (
            self.moe_top_k * self.ffn_params_per_expert
            + self.router_params_per_layer
        )
        per_layer = self.attn_params_per_layer + active_ffn
        return (
            self.embed_params
            + self.n_layers * per_layer
            + self.norm_params
            + self.lm_head_params
        )

    # ------------------------------------------------------------- weights
    def weight_bytes(self, precision: str = "fp16") -> float:
        """Bytes to store all weights at `precision` (int4 = 0.5 B/param).

        Simplification: every parameter (including norms) is stored at the
        same precision; real int4 checkpoints keep norms/embeddings higher,
        a sub-1% correction.
        """
        return self.param_count() * bytes_per_param(precision)

    def weight_read_bytes_per_decode_step(
        self, precision: str = "fp16", batch: int = 1
    ) -> float:
        """Expected weight bytes streamed from memory in one decode step.

        Dense models read every weight once per step regardless of batch.
        For MoE, a batch of B tokens with top-k routing touches
        ``E * (1 - (1 - k/E)^B)`` distinct experts per layer in expectation
        (uniform routing assumption), so small batches read far fewer bytes
        than the full checkpoint.
        """
        if not self.is_moe:
            return self.weight_bytes(precision)
        e, k = self.moe_num_experts, self.moe_top_k
        experts_touched = e * (1.0 - (1.0 - k / e) ** batch)
        non_expert = self.param_count() - self.n_layers * (
            self.moe_num_experts * self.ffn_params_per_expert
        )
        expert_bytes = (
            self.n_layers
            * experts_touched
            * self.ffn_params_per_expert
            * bytes_per_param(precision)
        )
        return non_expert * bytes_per_param(precision) + expert_bytes

    # ---------------------------------------------------------------- FLOPs
    @property
    def matmul_params(self) -> int:
        """Params participating in per-token matmuls (active experts; the
        lm-head matmul always counts even when tied; embedding lookup never
        does)."""
        active_ffn = (
            self.moe_top_k * self.ffn_params_per_expert
            + self.router_params_per_layer
            if self.is_moe
            else self.ffn_params_per_expert
        )
        per_layer = self.attn_params_per_layer + active_ffn
        return self.n_layers * per_layer + self.d_model * self.vocab_size

    def flops_per_token(self, context: int = 0) -> float:
        """Forward FLOPs to decode one token attending over `context` keys.

        ``2 * matmul_params`` for the projections/FFN/lm-head, plus
        ``4 * n_layers * d_model * context`` for QK^T and AV (each is
        2 * d_model * context FLOPs per layer, independent of GQA — the
        query side still has n_heads * d_head = d_model dims).
        """
        return 2.0 * self.matmul_params + 4.0 * self.n_layers * self.d_model * context

    def prefill_flops(self, seq_len: int, causal: bool = True) -> float:
        """Forward FLOPs to prefill `seq_len` tokens.

        Causal: token t attends over t keys -> sum_t 4*L*d*t
        = 2*L*d*S*(S+1). Non-causal (what a full S x S matmul computes,
        e.g. torch without masking savings): 4*L*d*S^2.
        """
        s = seq_len
        linear = 2.0 * self.matmul_params * s
        if causal:
            attn = 2.0 * self.n_layers * self.d_model * s * (s + 1)
        else:
            attn = 4.0 * self.n_layers * self.d_model * s * s
        return linear + attn

    # ------------------------------------------------------------ KV cache
    def kv_bytes_per_token(self, precision: str = "fp16") -> float:
        """KV-cache bytes appended per token (per sequence).

        Standard KV: 2 (K and V) * n_layers * n_kv_heads * d_head elements.
        MLA-style: `kv_latent_dim` elements per layer (the shared compressed
        latent replaces both K and V; attention FLOPs are still modeled the
        standard way — this field only changes cache traffic/size).
        """
        if self.kv_latent_dim is not None:
            elems = self.n_layers * self.kv_latent_dim
        else:
            elems = 2 * self.n_layers * self.kv_heads * self.d_head
        return elems * bytes_per_param(precision)

    def kv_cache_bytes(
        self, context: int, batch: int = 1, precision: str = "fp16"
    ) -> float:
        """Total KV-cache bytes for `batch` sequences of length `context`."""
        return batch * context * self.kv_bytes_per_token(precision)


# --------------------------------------------------------------- presets
# Public architecture shapes (from the models' released configs).

LLAMA2_7B = ModelSpec(
    name="Llama-2-7B", n_layers=32, d_model=4096, n_heads=32, n_kv_heads=32,
    d_ff=11008, vocab_size=32000, gated_ffn=True,
)

LLAMA2_13B = ModelSpec(
    name="Llama-2-13B", n_layers=40, d_model=5120, n_heads=40, n_kv_heads=40,
    d_ff=13824, vocab_size=32000, gated_ffn=True,
)

LLAMA2_70B = ModelSpec(
    name="Llama-2-70B", n_layers=80, d_model=8192, n_heads=64, n_kv_heads=8,
    d_ff=28672, vocab_size=32000, gated_ffn=True,
)

LLAMA31_405B = ModelSpec(
    name="Llama-3.1-405B", n_layers=126, d_model=16384, n_heads=128,
    n_kv_heads=8, d_ff=53248, vocab_size=128256, gated_ffn=True,
)

MIXTRAL_8X7B = ModelSpec(
    name="Mixtral-8x7B", n_layers=32, d_model=4096, n_heads=32, n_kv_heads=8,
    d_ff=14336, vocab_size=32000, gated_ffn=True,
    moe_num_experts=8, moe_top_k=2,
)

# A 7B-class body with DeepSeek-V2-style compressed KV (c_kv 512 + 64 rope
# dims = 576 cached elements per token per layer) — used to compare cache
# growth, not to reproduce DeepSeek's exact attention math.
MLA_7B = ModelSpec(
    name="MLA-7B-style", n_layers=32, d_model=4096, n_heads=32, n_kv_heads=32,
    d_ff=11008, vocab_size=32000, gated_ffn=True, kv_latent_dim=576,
)

# The model actually run on this box for calibration (~114M params). Width
# matters more than depth here: at d_model 1536 a single gemv streams its
# weight matrix from DRAM at near-copy bandwidth, so the roofline's
# assumptions are approachable; at d_model 512 per-matrix overheads dominate
# and the measurement would be testing torch dispatch, not the hardware.
CALIB_CPU = ModelSpec(
    name="calib-114M", n_layers=4, d_model=1536, n_heads=12, n_kv_heads=12,
    d_ff=4096, vocab_size=256, gated_ffn=True,
)
