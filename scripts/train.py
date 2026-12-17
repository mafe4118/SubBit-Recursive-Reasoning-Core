"""Training and ablation script for LittleBitRecursiveLM on TinyStories."""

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

from src.data import TokenBatchSampler, prepare_tinystories
from src.device import device_name, get_device
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM
from src.tokenizer import SimpleTokenizer

warnings.filterwarnings("ignore", message=".*aten::lerp.*")
warnings.filterwarnings("ignore", message=".*aten::index_add.*")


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
    parser = argparse.ArgumentParser(description="Train LittleBitRecursiveLM on TinyStories")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["fp32", "littlebit_no_check", "littlebit_check"],
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-blocks", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--target-bpw", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Select device BEFORE any autograd backward call
    device = get_device(args.device)
    _set_seed(args.seed)
    print(f"Mode={args.mode} | Device={device_name(device)}")

    paths = prepare_tinystories(args.data_dir)
    tok = SimpleTokenizer.from_file(paths["tokenizer"])
    train_sampler = TokenBatchSampler(
        paths["train_tokens"], batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed
    )
    val_sampler = TokenBatchSampler(
        paths["val_tokens"], batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed + 1
    )
    print(f"Tokens: train={len(train_sampler.tokens):,} | val={len(val_sampler.tokens):,}")

    use_littlebit = args.mode != "fp32"
    use_loop_check = args.mode != "littlebit_no_check"

    config = LittleBitRecursiveConfig(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_blocks=args.n_blocks,
        mlp_ratio=2.667,
        num_loops=args.num_loops,
        max_loops=8,
        max_seq_len=max(256, args.seq_len),
        target_bpw=args.target_bpw,
        use_littlebit=use_littlebit,
        use_loop_check=use_loop_check,
        dropout=0.0,
    )
    model = LittleBitRecursiveLM(config)
    if args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Initialized weights from {args.init_from}")
    model = model.to(device)
    stats = model.summary_stats()
    print(
        f"Stats: logical_core={stats['logical_params']:,} | "
        f"binary_bpw={stats['avg_binary_bpw']:.4f} | total_bpw={stats['avg_total_bpw']:.4f} | "
        f"packed_kb={stats['packed_kb']:.2f} KB | trainable={stats['unique_trainable_params']:,}"
    )

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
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
    consec_nan = 0
    model.train()

    for step in range(1, args.steps + 1):
        lr_now = _lr_for_step(step - 1, args.steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now

        t0 = time.perf_counter()
        x, y = train_sampler.next_batch(device)
        _, loss, _ = model(x, targets=y, return_metrics=False)
        assert loss is not None
        if not torch.isfinite(loss):
            consec_nan += 1
            print(f"Warning: non-finite loss at step {step} (consec={consec_nan}), skipping")
            optimizer.zero_grad(set_to_none=True)
            if consec_nan >= 5:
                raise RuntimeError(f"Non-finite loss for {consec_nan} consecutive steps at step {step}")
            continue
        consec_nan = 0

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(total_norm):
            consec_nan += 1
            print(f"Warning: non-finite grad norm at step {step} (consec={consec_nan}), skipping")
            optimizer.zero_grad(set_to_none=True)
            if consec_nan >= 5:
                raise RuntimeError(f"Non-finite grad norm for {consec_nan} consecutive steps at step {step}")
            continue
        consec_nan = 0
        optimizer.step()
        t1 = time.perf_counter()
        step_times.append(t1 - t0)

        if step % args.eval_every == 0 or step == args.steps:
            val_loss, val_ppl, loop_metrics = evaluate(
                model, val_sampler, device, args.eval_batches
            )
            avg_ms = (sum(step_times[-args.eval_every :]) / len(step_times[-args.eval_every :])) * 1000.0
            entry = {
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "ms_per_step": round(avg_ms, 2),
                "loop_metrics": loop_metrics,
            }
            history.append(entry)
            print(
                f"step {step:4d}/{args.steps} | train={entry['train_loss']:.4f} | "
                f"val={entry['val_loss']:.4f} (ppl={entry['val_ppl']:.2f}) | "
                f"{entry['ms_per_step']:.1f} ms/step"
            )

    prompt = "Once upon a time, a little"
    prompt_ids = torch.tensor(
        [tok.encode(prompt, add_bos=True)], dtype=torch.long, device=device
    )
    gen_ids = model.generate(
        prompt_ids,
        max_new_tokens=60,
        temperature=0.8,
        top_k=40,
        eos_token_id=tok.eos_id,
    )
    sample_text = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)

    out_dir = args.save_dir / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {"config": config.to_dict(), "state_dict": cpu_state},
        out_dir / "checkpoint.pt",
    )

    final = history[-1]
    summary = {
        "mode": args.mode,
        "device": device_name(device),
        "steps": args.steps,
        "final_val_loss": final["val_loss"],
        "final_val_ppl": final["val_ppl"],
        "avg_ms_per_step": round((sum(step_times) / len(step_times)) * 1000.0, 2),
        "bit_stats": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()
        },
        "final_loop_metrics": final["loop_metrics"],
        "sample_prompt": prompt,
        "sample_generation": sample_text,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved checkpoint and metrics to {out_dir}")
    print(f"Sample: {sample_text}")


if __name__ == "__main__":
    main()
