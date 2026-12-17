"""Convert FP32 LittleBitRecursiveLM via Dual-SVID and run LittleBit QAT."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.data import TokenBatchSampler
from src.device import device_name, get_device
from src.model import (
    LittleBitRecursiveConfig,
    LittleBitRecursiveLM,
    convert_fp32_to_littlebit,
)

warnings.filterwarnings("ignore", message=".*aten::lerp.*")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _lr_for_step(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, int(0.10 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.1 + 0.9 * cosine)


@torch.no_grad()
def evaluate(
    model: LittleBitRecursiveLM,
    val_sampler: TokenBatchSampler,
    device: torch.device,
    eval_batches: int,
) -> tuple[float, float, list[dict[str, float]]]:
    model.eval()
    losses: list[float] = []
    last_metrics: list[dict[str, float]] = []

    for i in range(eval_batches):
        x, y = val_sampler.next_batch(device)
        _, loss, metrics = model(x, targets=y, return_metrics=(i == 0))
        assert loss is not None
        losses.append(float(loss.item()))
        if i == 0:
            last_metrics = metrics

    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(mean_loss, 20.0))
    model.train()
    return mean_loss, ppl, last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-SVID convert + LittleBit QAT")
    parser.add_argument("--fp32-ckpt", type=Path, required=True)
    parser.add_argument("--target-bpw", type=float, default=0.75)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=Path("data_v7"))
    parser.add_argument(
        "--save-dir", type=Path, default=Path("checkpoints_v7/littlebit_qat")
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device(args.device)
    _set_seed(args.seed)
    print(f"Dual-SVID + QAT | Device={device_name(device)}")

    train_sampler = TokenBatchSampler(
        args.data_dir / "train_tokens.npy",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    val_sampler_fp32 = TokenBatchSampler(
        args.data_dir / "val_tokens.npy",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed + 1,
    )

    ckpt = torch.load(args.fp32_ckpt, map_location="cpu", weights_only=False)
    fp32_cfg = LittleBitRecursiveConfig(**ckpt["config"])
    fp32_model = LittleBitRecursiveLM(fp32_cfg)
    fp32_model.load_state_dict(ckpt["state_dict"])
    fp32_model = fp32_model.to(device)

    fp32_loss, fp32_ppl, _ = evaluate(fp32_model, val_sampler_fp32, device, args.eval_batches)
    print(f"FP32 baseline: val_loss={fp32_loss:.4f} (ppl={fp32_ppl:.2f})")

    lb_model = convert_fp32_to_littlebit(fp32_model.cpu(), target_bpw=args.target_bpw).to(device)
    del fp32_model
    stats = lb_model.summary_stats()
    print(
        f"Converted LittleBit: logical_core={stats['logical_params']:,} | "
        f"binary_bpw={stats['avg_binary_bpw']:.4f} | total_bpw={stats['avg_total_bpw']:.4f} | "
        f"packed_kb={stats['packed_kb']:.2f} KB"
    )

    val_sampler_svid = TokenBatchSampler(
        args.data_dir / "val_tokens.npy",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed + 1,
    )
    svid_loss, svid_ppl, _ = evaluate(lb_model, val_sampler_svid, device, args.eval_batches)
    print(f"Immediate Dual-SVID: val_loss={svid_loss:.4f} (ppl={svid_ppl:.2f})")

    decay_params = [p for p in lb_model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in lb_model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        foreach=False,
        fused=False,
    )

    history: list[dict] = []
    step_times: list[float] = []
    best_val_loss = float("inf")
    best_step = 0
    consec_nan = 0
    args.save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = args.save_dir / "checkpoint.pt"
    lb_model.train()

    for step in range(1, args.steps + 1):
        lr_now = _lr_for_step(step - 1, args.steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now

        t0 = time.perf_counter()
        x, y = train_sampler.next_batch(device)
        _, loss, _ = lb_model(x, targets=y, return_metrics=False)
        assert loss is not None
        if not torch.isfinite(loss):
            consec_nan += 1
            print(f"Warning: non-finite loss at step {step} (consec={consec_nan}), skipping")
            optimizer.zero_grad(set_to_none=True)
            if consec_nan >= 5:
                raise RuntimeError(f"Non-finite loss for {consec_nan} consecutive steps")
            continue
        consec_nan = 0

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(lb_model.parameters(), 1.0)
        if not torch.isfinite(total_norm):
            consec_nan += 1
            print(f"Warning: non-finite grad norm at step {step} (consec={consec_nan}), skipping")
            optimizer.zero_grad(set_to_none=True)
            if consec_nan >= 5:
                raise RuntimeError(f"Non-finite grad norm for {consec_nan} consecutive steps")
            continue
        consec_nan = 0
        optimizer.step()
        t1 = time.perf_counter()
        step_times.append(t1 - t0)

        if step % args.eval_every == 0 or step == args.steps:
            val_eval_sampler = TokenBatchSampler(
                args.data_dir / "val_tokens.npy",
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                seed=args.seed + 1,
            )
            val_loss, val_ppl, loop_metrics = evaluate(
                lb_model, val_eval_sampler, device, args.eval_batches
            )
            avg_ms = (
                sum(step_times[-args.eval_every :]) / len(step_times[-args.eval_every :])
            ) * 1000.0
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_step = step
                cpu_state = {k: v.detach().cpu() for k, v in lb_model.state_dict().items()}
                torch.save(
                    {"config": lb_model.config.to_dict(), "state_dict": cpu_state},
                    ckpt_out,
                )
            entry = {
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "ms_per_step": round(avg_ms, 2),
                "is_best": is_best,
                "loop_metrics": loop_metrics,
            }
            history.append(entry)
            tag = " *" if is_best else ""
            print(
                f"QAT step {step:4d}/{args.steps} | train={entry['train_loss']:.4f} | "
                f"val={entry['val_loss']:.4f} (ppl={entry['val_ppl']:.2f}){tag} | "
                f"{entry['ms_per_step']:.1f} ms/step"
            )

    summary = {
        "fp32_ckpt": str(args.fp32_ckpt),
        "device": device_name(device),
        "fp32_val_loss": round(fp32_loss, 4),
        "fp32_val_ppl": round(fp32_ppl, 2),
        "svid_val_loss": round(svid_loss, 4),
        "svid_val_ppl": round(svid_ppl, 2),
        "best_qat_step": best_step,
        "best_qat_val_loss": round(best_val_loss, 4),
        "best_qat_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 2),
        "bit_stats": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()
        },
        "history": history,
    }
    (args.save_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Dual-SVID + QAT checkpoint to {ckpt_out}")


if __name__ == "__main__":
    main()
