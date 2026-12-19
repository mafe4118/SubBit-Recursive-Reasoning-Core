"""Reusable, natively recursive LittleBit Transformer expert block."""

from __future__ import annotations

import copy
import math
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .littlebit import LittleBitLinear, RMSNorm, TernaryLinear
from .loop_check import LoopCheck


def precompute_rope(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued RoPE cos/sin tables (DirectML-safe, no complex tensors)."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to q and k of shape (B, H, T, D_h)."""
    cos_t = cos[:, :, : q.shape[2], :].to(q.dtype)
    sin_t = sin[:, :, : q.shape[2], :].to(q.dtype)
    q_rot = (q * cos_t) + (_rotate_half(q) * sin_t)
    k_rot = (k * cos_t) + (_rotate_half(k) * sin_t)
    return q_rot, k_rot


def _unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization of each head's query/key, computed in FP32."""
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RecursiveExpertBlock(nn.Module):
    """Self-contained recursive Transformer block using LittleBit linear layers and LoopCheck.

    Designed with a uniform (B, T, D) -> (B, T, D) interface so it can serve as a
    standalone recursive engine or be cloned/specialized into domain experts.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        mlp_ratio: float = 2.667,
        max_loops: int = 8,
        target_bpw: float = 0.5,
        use_littlebit: bool = True,
        use_loop_check: bool = True,
        dropout: float = 0.0,
        qk_norm: bool = False,
        quant: str = "littlebit",
    ) -> None:
        super().__init__()
        if quant not in ("littlebit", "ternary"):
            raise ValueError(f"Unknown quant: {quant!r}")
        self.qk_norm = qk_norm
        self.quant = quant
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_loops = max_loops
        self.target_bpw = target_bpw
        self.use_littlebit = use_littlebit
        self.use_loop_check = use_loop_check
        self.hidden_dim = max(64, int(round(d_model * mlp_ratio / 64) * 64))

        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)

        self.q_proj = self._make_linear(d_model, d_model)
        self.k_proj = self._make_linear(d_model, d_model)
        self.v_proj = self._make_linear(d_model, d_model)
        self.o_proj = self._make_linear(d_model, d_model)

        self.w_gate = self._make_linear(d_model, self.hidden_dim)
        self.w_up = self._make_linear(d_model, self.hidden_dim)
        self.w_down = self._make_linear(self.hidden_dim, d_model)

        self.step_embed = nn.Embedding(max_loops, d_model)
        nn.init.normal_(self.step_embed.weight, mean=0.0, std=0.02)
        self.step_scale = nn.Parameter(torch.tensor(0.1))

        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.loop_check = LoopCheck(d_model, max_loops=max_loops, enabled=use_loop_check)
        self._rope_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._mask_cache: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}

    def _make_linear(self, in_f: int, out_f: int) -> nn.Module:
        if self.use_littlebit and self.quant == "ternary":
            return TernaryLinear(in_f, out_f)
        if self.use_littlebit:
            return LittleBitLinear(in_f, out_f, target_bpw=self.target_bpw, bias=False)
        return nn.Linear(in_f, out_f, bias=False)

    def _attention(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q, k = _unit_rms(q), _unit_rms(k)
        q, k = apply_rope(q, k, cos, sin)

        if x.device.type == "cuda":
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + causal_mask[:, :, :seq_len, :seq_len]
            attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
            attn = self.dropout(attn)
            out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    def forward_once(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        """Compute one thinking step's proposed delta update for hidden state h."""
        step_vec = self.step_embed.weight[step_idx].view(1, 1, self.d_model)
        h_cond = h + self.step_scale * step_vec

        attn_delta = self._attention(self.norm1(h_cond), cos, sin, causal_mask)
        h_mid = h_cond + self.dropout(attn_delta)
        mlp_delta = self._mlp(self.norm2(h_mid))
        return (h_mid + self.dropout(mlp_delta)) - h

    def forward_recursive(
        self,
        h0: torch.Tensor,
        num_loops: int = 4,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, float]]]:
        """Run num_loops recursive thinking steps with inter-loop LoopCheck."""
        if num_loops < 1 or num_loops > self.max_loops:
            raise ValueError(f"num_loops ({num_loops}) must be in [1, {self.max_loops}]")

        _, seq_len, _ = h0.shape
        dev_key = str(h0.device)
        if (seq_len, dev_key) not in self._rope_cache:
            self._rope_cache[(seq_len, dev_key)] = precompute_rope(
                seq_len, self.head_dim, device=h0.device
            )
        cos, sin = self._rope_cache[(seq_len, dev_key)]

        mask_key = (seq_len, dev_key, h0.dtype)
        if mask_key not in self._mask_cache:
            # Build 2D triu on CPU because DirectML 4D triu silently returns zeros
            self._mask_cache[mask_key] = (
                torch.triu(torch.full((seq_len, seq_len), -1e4, dtype=h0.dtype), diagonal=1)
                .view(1, 1, seq_len, seq_len)
                .to(h0.device)
            )
        causal_mask = self._mask_cache[mask_key]

        h = h0
        metrics_list: list[dict[str, float]] = []
        for step_idx in range(num_loops):
            delta = self.forward_once(h, cos, sin, causal_mask, step_idx)
            h, metrics = self.loop_check(
                h_prev=h,
                delta=delta,
                h0=h0,
                step_idx=step_idx,
                return_metrics=return_metrics,
            )
            if metrics is not None:
                metrics_list.append(metrics)

        return h, metrics_list

    def scale_parameters(self) -> Iterator[nn.Parameter]:
        """Yield FP32 scales, norms, LoopCheck, and step conditioning for expert shaping."""
        for module in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.w_gate,
            self.w_up,
            self.w_down,
        ):
            if isinstance(module, (LittleBitLinear, TernaryLinear)):
                yield from module.scale_parameters()
        yield from self.norm1.parameters()
        yield from self.norm2.parameters()
        yield from self.loop_check.parameters()
        yield from self.step_embed.parameters()
        yield self.step_scale

    def clone_as_expert(self) -> RecursiveExpertBlock:
        """Return an independent deep copy of this block ready for expert specialization."""
        return copy.deepcopy(self)

    def bit_stats(self) -> dict[str, float | int]:
        """Summarize logical parameter count, effective BPW, and packed weight size in KB."""
        linears = [
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.w_gate,
            self.w_up,
            self.w_down,
        ]
        logical_params = 0
        binary_bits = 0
        total_bits = 0

        for m in linears:
            if isinstance(m, (LittleBitLinear, TernaryLinear)):
                n_w = m.in_features * m.out_features
                bpw = m.effective_bpw(include_scales=True)
                logical_params += n_w
                binary_bits += int(round(bpw["binary_bpw"] * n_w))
                total_bits += int(round(bpw["total_bpw"] * n_w))
            elif isinstance(m, nn.Linear):
                n_w = m.in_features * m.out_features
                logical_params += n_w
                binary_bits += n_w * 32
                total_bits += n_w * 32

        avg_binary_bpw = binary_bits / max(1, logical_params)
        avg_total_bpw = total_bits / max(1, logical_params)
        packed_kb = total_bits / 8.0 / 1024.0

        return {
            "logical_params": logical_params,
            "avg_binary_bpw": avg_binary_bpw,
            "avg_total_bpw": avg_total_bpw,
            "packed_kb": packed_kb,
        }
