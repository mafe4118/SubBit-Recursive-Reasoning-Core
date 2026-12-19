"""LittleBit ultra-low-bit latent factorized linear layer and FP32 RMSNorm."""

from __future__ import annotations

import math
from typing import Iterator

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Explicit FP32-accumulated RMSNorm compatible with DirectML and older PyTorch."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=False):
                x_fp32 = x.float()
                normed = x_fp32 * torch.rsqrt(
                    x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps
                )
                return (normed * self.weight.float()).to(x.dtype)
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    """Zero-safe binary sign {-1, +1} with Straight-Through Estimator (STE)."""
    b = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    return x + (b - x).detach()


def _sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def greedy_binary_factorize(
    W: torch.Tensor,
    rank: int,
    inner_iters: int = 20,
    scale_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit W ~= diag(s_row) sign(U) diag(s_lat) sign(V) diag(s_col), one binary rank-1 term at a time.

    Taking signs of singular vectors throws away the error that rounding causes. Here each new term is
    fitted to the remaining error, so extra rank keeps helping.
    """
    m, n = W.shape
    s_row = W.abs().mean(dim=1).clamp_min(1e-6)
    resid = W / s_row.unsqueeze(1)
    s_col = resid.abs().mean(dim=0).clamp_min(1e-6)
    resid = resid / s_col
    us, vs = [], []
    for _ in range(rank):
        v = _sign(resid[resid.pow(2).sum(dim=1).argmax()])
        best = -1.0
        for _ in range(inner_iters):
            a = resid @ v
            u = _sign(a)
            b = u @ resid
            v = _sign(b)
            val = float(b.abs().sum())
            if val <= best * (1.0 + 1e-6):
                break
            best = val
        resid = resid - (val / (m * n)) * torch.outer(u, v)
        us.append(a / a.norm().clamp_min(1e-8))  # unit-norm latents, the same scale SVID uses
        vs.append(b / b.norm().clamp_min(1e-8))
    U, V = torch.stack(us, dim=1), torch.stack(vs)
    u, v = _sign(U), _sign(V)

    # Refit all latent scales jointly (least squares), alternating with the row and column scales
    ridge = torch.eye(rank)
    for _ in range(scale_iters):
        left, right = s_row.unsqueeze(1) * u, v * s_col
        gram = (left.T @ left) * (right @ right.T)
        s_lat = torch.linalg.solve(gram + 1e-4 * gram.diagonal().mean() * ridge, ((left.T @ W) * right).sum(dim=1))
        part = (u * s_lat) @ right
        s_row = (W * part).sum(dim=1) / part.pow(2).sum(dim=1).clamp_min(1e-8)
        part = (s_row.unsqueeze(1) * u * s_lat) @ v
        s_col = (W * part).sum(dim=0) / part.pow(2).sum(dim=0).clamp_min(1e-8)
    return U, V, s_row, s_lat, s_col


class TernaryLinear(nn.Module):
    """Full-rank BitNet b1.58 weights {-1, 0, +1} with one scale per matrix. Activations stay FP, as in LittleBit."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> TernaryLinear:
        if linear.bias is not None:
            raise ValueError("TernaryLinear has no bias")
        layer = cls(linear.in_features, linear.out_features)
        with torch.no_grad():
            layer.weight.copy_(linear.weight.detach().float().cpu())
        return layer

    def quantized_weight(self) -> torch.Tensor:
        w = self.weight.float()
        scale = w.abs().mean().clamp_min(1e-5)
        q = (w / scale).clamp(-1.0, 1.0).round() * scale
        return w + (q - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.quantized_weight().t().to(x.dtype))

    def effective_bpw(self, include_scales: bool = True) -> dict[str, float | int]:
        bits = math.log2(3.0)
        extra = 32.0 / (self.in_features * self.out_features) if include_scales else 0.0
        return {"rank": min(self.in_features, self.out_features), "binary_bpw": bits, "total_bpw": bits + extra}

    def scale_parameters(self) -> Iterator[nn.Parameter]:
        return iter(())


class LittleBitLinear(nn.Module):
    """Sub-1-bit linear layer via binarized low-rank latent factorization + multi-scale compensation.

    Models W ~= diag(s_row) @ sign(U) @ diag(s_lat) @ sign(V) @ diag(s_col)
    using factored matrix multiplications so W is never materialized in memory.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int | None = None,
        target_bpw: float = 0.5,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.target_bpw = target_bpw

        if rank is None:
            rank = max(
                4,
                int(round(target_bpw * in_features * out_features / (in_features + out_features))),
            )
        self.rank = rank

        self.U = nn.Parameter(torch.empty(out_features, rank))
        self.V = nn.Parameter(torch.empty(rank, in_features))
        nn.init.normal_(self.U, mean=0.0, std=0.02)
        nn.init.normal_(self.V, mean=0.0, std=0.02)

        # Multi-scale compensation vectors (kept in FP32)
        self.s_row = nn.Parameter(torch.ones(out_features))
        self.s_lat = nn.Parameter(torch.full((rank,), 1.0 / math.sqrt(rank * in_features)))
        self.s_col = nn.Parameter(torch.ones(in_features))

        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        target_bpw: float = 0.75,
        rank: int | None = None,
        init: str = "svid",
    ) -> LittleBitLinear:
        """Initialize LittleBitLinear from an FP32 nn.Linear.

        init="svid": signs of the top singular vectors (Dual-SVID), as used for v7-v10.
        init="greedy": fit one binary factor pair at a time to what the previous ones left over.
        """
        if init not in ("svid", "greedy"):
            raise ValueError(f"Unknown init: {init!r}")
        out_f, in_f = linear.weight.shape
        layer = cls(
            in_features=in_f,
            out_features=out_f,
            rank=rank,
            target_bpw=target_bpw,
            bias=(linear.bias is not None),
        )
        with torch.no_grad():
            W = linear.weight.detach().float().cpu()
            if init == "greedy":
                U, V, s_row, s_lat, s_col = greedy_binary_factorize(W, layer.rank)
                layer.U.copy_(U)
                layer.V.copy_(V)
                layer.s_row.copy_(s_row)
                layer.s_lat.copy_(s_lat)
                layer.s_col.copy_(s_col)
                if linear.bias is not None and layer.bias is not None:
                    layer.bias.copy_(linear.bias.detach().float().cpu())
                return layer
            s_row = W.abs().mean(dim=1).clamp_min(1e-6)
            W_r = W / s_row.unsqueeze(1)
            s_col = W_r.abs().mean(dim=0).clamp_min(1e-6)
            W_norm = W_r / s_col.unsqueeze(0)

            U_svd, S_svd, Vh_svd = torch.linalg.svd(W_norm, full_matrices=False)
            r = min(layer.rank, S_svd.numel())
            U_r = U_svd[:, :r]
            S_r = S_svd[:r]
            V_r = Vh_svd[:r, :]

            # Frobenius-optimal Dual-SVID latent scales + 5-step ALS refinement
            s_lat = S_r * (U_r.abs().sum(dim=0) * V_r.abs().sum(dim=1)) / float(out_f * in_f)
            u_b = torch.where(U_r >= 0, torch.ones_like(U_r), -torch.ones_like(U_r))
            v_b = torch.where(V_r >= 0, torch.ones_like(V_r), -torch.ones_like(V_r))

            for _ in range(5):
                # Update s_lat given s_row, s_col
                w_target = W / (s_row.unsqueeze(1) * s_col.unsqueeze(0)).clamp_min(1e-6)
                # Diagonal of U_b^T W_target V_b^T / (out_f * in_f)
                num_lat = ((u_b.t() @ w_target) * v_b).sum(dim=1)
                s_lat = num_lat / float(out_f * in_f)

                # Update s_row given s_lat, s_col
                w_hat_no_row = (u_b * s_lat.unsqueeze(0)) @ v_b * s_col.unsqueeze(0)
                denom_row = w_hat_no_row.pow(2).sum(dim=1).clamp_min(1e-8)
                s_row = (W * w_hat_no_row).sum(dim=1) / denom_row

                # Update s_col given s_row, s_lat
                w_hat_no_col = (s_row.unsqueeze(1) * u_b) @ (s_lat.unsqueeze(1) * v_b)
                denom_col = w_hat_no_col.pow(2).sum(dim=0).clamp_min(1e-8)
                s_col = (W * w_hat_no_col).sum(dim=0) / denom_col

            layer.U.zero_()
            layer.V.zero_()
            layer.U[:, :r].copy_(U_r)
            layer.V[:r, :].copy_(V_r)
            layer.s_row.copy_(s_row)
            layer.s_col.copy_(s_col)
            layer.s_lat.zero_()
            layer.s_lat[:r].copy_(s_lat)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias.detach().float().cpu())
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u_b = sign_ste(self.U).to(x.dtype)
        v_b = sign_ste(self.V).to(x.dtype)

        x_s = (x.float() * self.s_col.float()).to(x.dtype)
        h = torch.matmul(x_s, v_b.t())
        h_s = (h.float() * self.s_lat.float()).to(x.dtype)
        y = torch.matmul(h_s, u_b.t())
        y_fp32 = y.float() * self.s_row.float()
        if self.bias is not None:
            y_fp32 = y_fp32 + self.bias.float()
        return y_fp32.to(x.dtype)

    def effective_bpw(self, include_scales: bool = True) -> dict[str, float | int]:
        """Compute binary and total effective bits per logical weight."""
        logical_weights = self.in_features * self.out_features
        binary_bits = self.rank * (self.in_features + self.out_features)
        binary_bpw = binary_bits / logical_weights

        scale_elems = self.out_features + self.rank + self.in_features
        if self.bias is not None:
            scale_elems += self.out_features
        scale_bits = (scale_elems * 32) if include_scales else 0
        total_bpw = (binary_bits + scale_bits) / logical_weights

        return {
            "rank": self.rank,
            "binary_bpw": binary_bpw,
            "total_bpw": total_bpw,
        }

    def scale_parameters(self) -> Iterator[nn.Parameter]:
        """Yield FP32 compensation/scale parameters (useful for cheap expert tuning)."""
        yield self.s_row
        yield self.s_lat
        yield self.s_col
        if self.bias is not None:
            yield self.bias

    def extra_repr(self) -> str:
        bpw = self.effective_bpw()
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, binary_bpw={bpw['binary_bpw']:.3f}, "
            f"total_bpw={bpw['total_bpw']:.3f}, bias={self.bias is not None}"
        )
