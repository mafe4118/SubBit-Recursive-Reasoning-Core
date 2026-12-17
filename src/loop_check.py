"""Inter-loop FP32 drift and rounding-error stabilization check."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .littlebit import RMSNorm


class LoopCheck(nn.Module):
    """Stabilizes hidden-state energy and prevents quantization rounding drift across loops."""

    def __init__(
        self,
        d_model: int,
        max_loops: int = 8,
        clamp_val: float = 12.0,
        eps: float = 1e-6,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_loops = max_loops
        self.clamp_val = clamp_val
        self.enabled = enabled

        self.norm = RMSNorm(d_model, eps=eps)
        self.alpha_logits = nn.Parameter(torch.full((max_loops,), 0.5))
        self.beta_logits = nn.Parameter(torch.full((max_loops,), -4.0))

    def forward(
        self,
        h_prev: torch.Tensor,
        delta: torch.Tensor,
        h0: torch.Tensor,
        step_idx: int,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        if h_prev.device.type == "cuda":
            with torch.amp.autocast("cuda", enabled=False):
                return self._forward_fp32(h_prev, delta, h0, step_idx, return_metrics)
        return self._forward_fp32(h_prev, delta, h0, step_idx, return_metrics)

    def _forward_fp32(
        self,
        h_prev: torch.Tensor,
        delta: torch.Tensor,
        h0: torch.Tensor,
        step_idx: int,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        h_prev_fp32 = h_prev.float()
        delta_fp32 = delta.float()
        h0_fp32 = h0.float()

        if not self.enabled:
            h_next_fp32 = h_prev_fp32 + delta_fp32
        else:
            delta_safe = self.clamp_val * torch.tanh(delta_fp32 / self.clamp_val)
            alpha = torch.sigmoid(self.alpha_logits[step_idx])
            beta = torch.sigmoid(self.beta_logits[step_idx])
            h_next_fp32 = self.norm(h_prev_fp32 + alpha * delta_safe + beta * h0_fp32)

        metrics: dict[str, float] | None = None
        if return_metrics:
            with torch.no_grad():
                norm_in = h_prev_fp32.norm(dim=-1).mean()
                norm_out = h_next_fp32.norm(dim=-1).mean()
                delta_norm = delta_fp32.norm(dim=-1).mean()
                eps_val = 1e-8
                norm_ratio = (norm_out / (norm_in + eps_val)).item()
                delta_ratio = (delta_norm / (norm_in + eps_val)).item()
                cos_sim = F.cosine_similarity(
                    h_prev_fp32.reshape(-1, self.d_model),
                    h_next_fp32.reshape(-1, self.d_model),
                    dim=-1,
                ).mean().item()
                metrics = {
                    "step": float(step_idx),
                    "norm_in": norm_in.item(),
                    "norm_out": norm_out.item(),
                    "norm_ratio": norm_ratio,
                    "delta_ratio": delta_ratio,
                    "cosine_sim": cos_sim,
                }

        return h_next_fp32.to(h_prev.dtype), metrics
