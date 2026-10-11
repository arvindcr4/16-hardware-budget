"""A minimal Llama-style decoder whose parameter count matches ModelSpec
EXACTLY (RMSNorm, RoPE, optional GQA, gated or plain FFN, no biases).

Used to validate the closed-form accounting against a real torch model
(param sums, profiler FLOP counts, cache tensor nbytes) and to measure
decode tokens/sec on this CPU for roofline calibration. Dense only
(no MoE) — the MoE arithmetic is validated in closed form.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .model_spec import ModelSpec

# cache layout: per layer, (k, v) each [B, n_kv_heads, T_max, d_head];
# `pos` tracks how many positions are filled.


class RMSNorm(nn.Module):
    """RMS normalization with a learned scale (d_model params)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def rope_tables(d_head: int, max_pos: int, base: float = 10000.0):
    """cos/sin tables [max_pos, d_head // 2] for rotate-half RoPE."""
    inv = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
    t = torch.arange(max_pos).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Rotate-half RoPE on x [B, h, T, d_head]; cos/sin [T, d_head/2]."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    """One decoder block: RMSNorm -> attention -> RMSNorm -> FFN."""

    def __init__(self, spec: ModelSpec):
        super().__init__()
        d, dh, kvh = spec.d_model, spec.d_head, spec.kv_heads
        self.spec = spec
        self.attn_norm = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kvh * dh, bias=False)
        self.wv = nn.Linear(d, kvh * dh, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.ffn_norm = RMSNorm(d)
        if spec.gated_ffn:
            self.w_gate = nn.Linear(d, spec.ffn_dim, bias=False)
            self.w_up = nn.Linear(d, spec.ffn_dim, bias=False)
        else:
            self.w_up = nn.Linear(d, spec.ffn_dim, bias=False)
        self.w_down = nn.Linear(spec.ffn_dim, d, bias=False)

    def _attend(self, q, k, v, mask=None):
        s = self.spec
        if s.kv_heads != s.n_heads:  # GQA: expand shared KV heads
            rep = s.n_heads // s.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(s.d_head)
        if mask is not None:
            scores = scores + mask
        return torch.softmax(scores, dim=-1) @ v

    def _ffn(self, x):
        if self.spec.gated_ffn:
            return self.w_down(torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x))
        return self.w_down(torch.relu(self.w_up(x)))

    def forward(self, x, cos, sin, mask):
        """Full-sequence (prefill) pass. x: [B, T, d_model]."""
        s = self.spec
        b, t, d = x.shape
        h = self.attn_norm(x)
        q = self.wq(h).view(b, t, s.n_heads, s.d_head).transpose(1, 2)
        k = self.wk(h).view(b, t, s.kv_heads, s.d_head).transpose(1, 2)
        v = self.wv(h).view(b, t, s.kv_heads, s.d_head).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        o = self._attend(q, k, v, mask)
        x = x + self.wo(o.transpose(1, 2).reshape(b, t, d))
        return x + self._ffn(self.ffn_norm(x))

    def step(self, x, cos, sin, k_cache, v_cache, pos):
        """One-token decode. x: [B, 1, d_model]; caches [B, kvh, T_max, dh];
        writes position `pos` and attends over positions 0..pos."""
        s = self.spec
        b = x.shape[0]
        h = self.attn_norm(x)
        q = self.wq(h).view(b, 1, s.n_heads, s.d_head).transpose(1, 2)
        k = self.wk(h).view(b, 1, s.kv_heads, s.d_head).transpose(1, 2)
        v = self.wv(h).view(b, 1, s.kv_heads, s.d_head).transpose(1, 2)
        q = apply_rope(q, cos[pos : pos + 1], sin[pos : pos + 1])
        k = apply_rope(k, cos[pos : pos + 1], sin[pos : pos + 1])
        k_cache[:, :, pos : pos + 1] = k
        v_cache[:, :, pos : pos + 1] = v
        o = self._attend(q, k_cache[:, :, : pos + 1], v_cache[:, :, : pos + 1])
        x = x + self.wo(o.transpose(1, 2).reshape(b, 1, s.d_model))
        return x + self._ffn(self.ffn_norm(x))


class TinyLM(nn.Module):
    """Decoder-only LM built exactly to a (dense) ModelSpec."""

    def __init__(self, spec: ModelSpec, max_pos: int = 4096):
        super().__init__()
        assert not spec.is_moe, "TinyLM is dense-only"
        self.spec = spec
        self.embed = nn.Embedding(spec.vocab_size, spec.d_model)
        self.blocks = nn.ModuleList(Block(spec) for _ in range(spec.n_layers))
        self.final_norm = RMSNorm(spec.d_model)
        if not spec.tie_embeddings:
            self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        cos, sin = rope_tables(spec.d_head, max_pos)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _logits(self, x):
        x = self.final_norm(x)
        if self.spec.tie_embeddings:
            return torch.nn.functional.linear(x, self.embed.weight)
        return self.lm_head(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Prefill: tokens [B, T] -> logits [B, T, vocab] (causal)."""
        b, t = tokens.shape
        x = self.embed(tokens)
        mask = torch.full((t, t), float("-inf")).triu(1)
        cos, sin = self.cos[:t], self.sin[:t]
        for blk in self.blocks:
            x = blk(x, cos, sin, mask)
        return self._logits(x)

    def new_cache(self, batch: int, max_len: int):
        """Preallocated per-layer (k, v) caches [B, kvh, max_len, d_head]."""
        s = self.spec
        return [
            (
                torch.zeros(batch, s.kv_heads, max_len, s.d_head),
                torch.zeros(batch, s.kv_heads, max_len, s.d_head),
            )
            for _ in range(s.n_layers)
        ]

    def decode_step(self, tokens, cache, pos: int) -> torch.Tensor:
        """One decode step: tokens [B, 1] at position `pos` (cache holds
        positions 0..pos-1 and receives position pos). Returns logits."""
        x = self.embed(tokens)
        for blk, (k_c, v_c) in zip(self.blocks, cache):
            x = blk.step(x, self.cos, self.sin, k_c, v_c, pos)
        return self._logits(x)

    @torch.no_grad()
    def prefill_into_cache(self, tokens, cache) -> torch.Tensor:
        """Fill the cache token by token; returns last-step logits."""
        logits = None
        for i in range(tokens.shape[1]):
            logits = self.decode_step(tokens[:, i : i + 1], cache, i)
        return logits
