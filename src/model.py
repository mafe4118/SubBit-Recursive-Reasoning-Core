"""Full LittleBitRecursiveLM language model built around RecursiveExpertBlock."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import RecursiveExpertBlock
from .littlebit import RMSNorm


@dataclass
class LittleBitRecursiveConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_heads: int = 4
    n_blocks: int = 1
    mlp_ratio: float = 2.667
    num_loops: int = 4
    max_loops: int = 8
    max_seq_len: int = 256
    target_bpw: float = 0.5
    use_littlebit: bool = True
    use_loop_check: bool = True
    dropout: float = 0.0
    qk_norm: bool = False
    quant: str = "littlebit"  # how use_littlebit layers are stored: "littlebit" or full-rank "ternary"

    def to_dict(self) -> dict:
        return asdict(self)


class LittleBitRecursiveLM(nn.Module):
    """Tiny English-speaking LLM with a natively recursive LittleBit core block."""

    def __init__(self, config: LittleBitRecursiveConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.emb_norm = RMSNorm(config.d_model)

        if config.n_blocks <= 1:
            self.core = RecursiveExpertBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                mlp_ratio=config.mlp_ratio,
                max_loops=config.max_loops,
                target_bpw=config.target_bpw,
                use_littlebit=config.use_littlebit,
                use_loop_check=config.use_loop_check,
                dropout=config.dropout,
                qk_norm=config.qk_norm,
                quant=config.quant,
            )
            self.blocks = None
        else:
            self.blocks = nn.ModuleList(
                [
                    RecursiveExpertBlock(
                        d_model=config.d_model,
                        n_heads=config.n_heads,
                        mlp_ratio=config.mlp_ratio,
                        max_loops=config.max_loops,
                        target_bpw=config.target_bpw,
                        use_littlebit=config.use_littlebit,
                        use_loop_check=(config.use_loop_check and idx == config.n_blocks - 1),
                        dropout=config.dropout,
                        qk_norm=config.qk_norm,
                        quant=config.quant,
                    )
                    for idx in range(config.n_blocks)
                ]
            )
            self.core = self.blocks[0]

        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def _compute_ce(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        flat_logits = logits.reshape(-1, self.config.vocab_size)
        flat_targets = targets.reshape(-1)
        if "privateuseone" in str(logits.device):
            valid_idx = (flat_targets != -100).nonzero(as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 0:
                return F.cross_entropy(
                    flat_logits.index_select(0, valid_idx),
                    flat_targets.index_select(0, valid_idx),
                    label_smoothing=label_smoothing,
                )
            return flat_logits.sum() * 0.0
        return F.cross_entropy(
            flat_logits,
            flat_targets,
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_metrics: bool = False,
        label_smoothing: float = 0.0,
        deep_supervision_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[dict[str, float]]]:
        loops = num_loops if num_loops is not None else self.config.num_loops
        h0 = self.emb_norm(self.tok_emb(input_ids))
        h_steps: list[torch.Tensor] = []

        if self.blocks is None:
            if deep_supervision_weight > 0.0 and targets is not None and loops > 1:
                from .block import precompute_rope

                _, seq_len, _ = h0.shape
                dev_key = str(h0.device)
                if (seq_len, dev_key) not in self.core._rope_cache:
                    self.core._rope_cache[(seq_len, dev_key)] = precompute_rope(
                        seq_len, self.core.head_dim, device=h0.device
                    )
                cos, sin = self.core._rope_cache[(seq_len, dev_key)]
                mask_key = (seq_len, dev_key, h0.dtype)
                if mask_key not in self.core._mask_cache:
                    self.core._mask_cache[mask_key] = (
                        torch.triu(
                            torch.full((seq_len, seq_len), -1e4, dtype=h0.dtype),
                            diagonal=1,
                        )
                        .view(1, 1, seq_len, seq_len)
                        .to(h0.device)
                    )
                causal_mask = self.core._mask_cache[mask_key]
                h = h0
                metrics = []
                for step_idx in range(loops):
                    delta = self.core.forward_once(h, cos, sin, causal_mask, step_idx)
                    h, m = self.core.loop_check(
                        h_prev=h,
                        delta=delta,
                        h0=h0,
                        step_idx=step_idx,
                        return_metrics=return_metrics,
                    )
                    if m is not None:
                        metrics.append(m)
                    if step_idx < loops - 1:
                        h_steps.append(h)
            else:
                h, metrics = self.core.forward_recursive(
                    h0,
                    num_loops=loops,
                    return_metrics=return_metrics,
                )
        else:
            from .block import precompute_rope

            _, seq_len, _ = h0.shape
            dev_key = str(h0.device)
            h = h0
            metrics = []
            for step_idx in range(loops):
                h_loop = h
                for blk in self.blocks:
                    if (seq_len, dev_key) not in blk._rope_cache:
                        blk._rope_cache[(seq_len, dev_key)] = precompute_rope(
                            seq_len, blk.head_dim, device=h0.device
                        )
                    cos, sin = blk._rope_cache[(seq_len, dev_key)]
                    mask_key = (seq_len, dev_key, h0.dtype)
                    if mask_key not in blk._mask_cache:
                        blk._mask_cache[mask_key] = (
                            torch.triu(
                                torch.full((seq_len, seq_len), -1e4, dtype=h0.dtype),
                                diagonal=1,
                            )
                            .view(1, 1, seq_len, seq_len)
                            .to(h0.device)
                        )
                    causal_mask = blk._mask_cache[mask_key]
                    h_loop = h_loop + blk.forward_once(h_loop, cos, sin, causal_mask, step_idx)
                h, m = self.blocks[-1].loop_check(
                    h_prev=h,
                    delta=h_loop - h,
                    h0=h0,
                    step_idx=step_idx,
                    return_metrics=return_metrics,
                )
                if m is not None:
                    metrics.append(m)
                if deep_supervision_weight > 0.0 and targets is not None and step_idx < loops - 1:
                    h_steps.append(h)

        logits = self.lm_head(self.final_norm(h))

        loss: torch.Tensor | None = None
        if targets is not None:
            final_loss = self._compute_ce(logits, targets, label_smoothing=label_smoothing)
            if deep_supervision_weight > 0.0 and h_steps:
                weights = [float(t + 1) for t in range(len(h_steps))]
                w_sum = sum(weights)
                aux_loss = logits.new_zeros(())
                for t, h_mid in enumerate(h_steps):
                    mid_logits = self.lm_head(self.final_norm(h_mid))
                    aux_loss = aux_loss + (weights[t] / w_sum) * self._compute_ce(
                        mid_logits, targets, label_smoothing=label_smoothing
                    )
                loss = (1.0 - deep_supervision_weight) * final_loss + deep_supervision_weight * aux_loss
            else:
                loss = final_loss
        return logits, loss, metrics

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 60,
        temperature: float = 0.8,
        top_k: int = 40,
        repetition_penalty: float = 1.15,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive top-k temperature sampling (DirectML-safe CPU sampling step)."""
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.max_seq_len :]
            logits, _, _ = self.forward(idx_cond)
            last_logits = logits[:, -1, :].detach().float().cpu()

            if repetition_penalty != 1.0:
                seen = torch.unique(idx[0].detach().cpu())
                for tok_id in seen.tolist():
                    val = last_logits[0, tok_id]
                    last_logits[0, tok_id] = (
                        val / repetition_penalty if val > 0 else val * repetition_penalty
                    )

            if temperature <= 0.0:
                next_id = torch.argmax(last_logits, dim=-1, keepdim=True)
            else:
                scaled = last_logits / temperature
                if top_k > 0 and top_k < scaled.shape[-1]:
                    v, _ = torch.topk(scaled, top_k)
                    cutoff = v[:, [-1]]
                    scaled = scaled.masked_fill(scaled < cutoff, -float("inf"))
                probs = F.softmax(scaled, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            next_id = next_id.to(idx.device)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_token_id is not None and int(next_id[0, 0].item()) == eos_token_id:
                break
        return idx

    def summary_stats(self) -> dict[str, float | int]:
        """Return core bit stats plus total unique trainable and embedding parameter counts."""
        if self.blocks is None:
            core_stats = self.core.bit_stats()
        else:
            per_blk = [b.bit_stats() for b in self.blocks]
            total_logical = sum(int(s["logical_params"]) for s in per_blk)
            total_kb = sum(float(s["packed_kb"]) for s in per_blk)
            avg_bin = sum(
                float(s["avg_binary_bpw"]) * int(s["logical_params"]) for s in per_blk
            ) / max(1, total_logical)
            avg_tot = sum(
                float(s["avg_total_bpw"]) * int(s["logical_params"]) for s in per_blk
            ) / max(1, total_logical)
            core_stats = {
                "logical_params": total_logical,
                "avg_binary_bpw": avg_bin,
                "avg_total_bpw": avg_tot,
                "packed_kb": total_kb,
            }
        unique_params = sum(p.numel() for p in self.parameters())
        emb_params = self.tok_emb.weight.numel()
        return {
            **core_stats,
            "unique_trainable_params": unique_params,
            "emb_params": emb_params,
        }


def convert_fp32_to_littlebit(
    fp32_model: LittleBitRecursiveLM | nn.Module,
    target_bpw: float = 0.75,
    init: str = "svid",
    quant: str = "littlebit",
) -> LittleBitRecursiveLM:
    """Convert an FP32 LittleBitRecursiveLM (or DDP-wrapped) into LittleBit (or ternary) layers for QAT."""
    from dataclasses import replace

    from .littlebit import LittleBitLinear, TernaryLinear

    raw_model = getattr(fp32_model, "module", fp32_model)
    new_cfg = replace(raw_model.config, use_littlebit=True, target_bpw=target_bpw, quant=quant)
    lb_model = LittleBitRecursiveLM(new_cfg)

    with torch.no_grad():
        lb_model.tok_emb.weight.copy_(raw_model.tok_emb.weight.detach().cpu())
        lb_model.emb_norm.weight.copy_(raw_model.emb_norm.weight.detach().cpu())
        lb_model.final_norm.weight.copy_(raw_model.final_norm.weight.detach().cpu())
        lb_model.lm_head.weight.copy_(raw_model.lm_head.weight.detach().cpu())

        src_blocks = (
            list(raw_model.blocks) if raw_model.blocks is not None else [raw_model.core]
        )
        dst_blocks = (
            list(lb_model.blocks) if lb_model.blocks is not None else [lb_model.core]
        )

        for src_b, dst_b in zip(src_blocks, dst_blocks):
            dst_b.norm1.weight.copy_(src_b.norm1.weight.detach().cpu())
            dst_b.norm2.weight.copy_(src_b.norm2.weight.detach().cpu())
            dst_b.step_embed.weight.copy_(src_b.step_embed.weight.detach().cpu())
            dst_b.step_scale.copy_(src_b.step_scale.detach().cpu())
            dst_b.loop_check.load_state_dict(
                {k: v.detach().cpu() for k, v in src_b.loop_check.state_dict().items()}
            )
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down"):
                src_lin = getattr(src_b, attr)
                if isinstance(src_lin, nn.Linear):
                    if quant == "ternary":
                        new_lin = TernaryLinear.from_linear(src_lin)
                    else:
                        new_lin = LittleBitLinear.from_linear(src_lin, target_bpw=target_bpw, init=init)
                    setattr(dst_b, attr, new_lin)
    return lb_model
