"""Stage 2 Conversational Supervised Fine-Tuning (SFT) for LittleBitRecursiveLM."""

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

from src.chat_data import ChatBatchSampler, prepare_chat_dataset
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
    val_sampler: ChatBatchSampler,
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


def _reply(
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    user_msg: str,
    device: torch.device,
    max_new_tokens: int = 60,
) -> str:
    prompt = f"User: {user_msg.strip()}\nAssistant:"
    prompt_ids = torch.tensor(
        [[tok.bos_id] + tok.encode(prompt, add_bos=False, add_eos=False)],
        dtype=torch.long,
        device=device,
    )
    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
        top_k=30,
        repetition_penalty=1.15,
        eos_token_id=tok.eos_id,
    )
    gen_only = out_ids[0, prompt_ids.shape[1] :].tolist()
    text = tok.decode(gen_only, skip_special_tokens=True)
    if "\nUser:" in text:
        text = text.split("\nUser:", 1)[0]
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Conversational SFT")
    parser.add_argument(
        "--init-from",
        type=Path,
        default=Path("checkpoints_v2/littlebit_check/checkpoint.pt"),
    )
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument(
        "--save-dir", type=Path, default=Path("checkpoints_v2/littlebit_chat")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device(args.device)
    _set_seed(args.seed)
    print(f"Stage 2 Chat SFT | Device={device_name(device)}")

    tok_path = args.tokenizer if args.tokenizer is not None else (args.data_dir / "tokenizer.json")
    tok = SimpleTokenizer.from_file(tok_path)
    train_pt = args.data_dir / "chat_train.pt"
    val_pt = args.data_dir / "chat_val.pt"
    if train_pt.exists() and val_pt.exists():
        chat_paths = {"train": train_pt, "val": val_pt}
    else:
        chat_paths = prepare_chat_dataset(
            args.data_dir, tok_path, max_seq_len=args.seq_len, seed=args.seed
        )

    train_sampler = ChatBatchSampler(
        chat_paths["train"],
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        pad_id=tok.pad_id,
        seed=args.seed,
    )
    val_sampler = ChatBatchSampler(
        chat_paths["val"],
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        pad_id=tok.pad_id,
        seed=args.seed + 1,
    )
    print(f"Chat pairs: train={len(train_sampler):,} | val={len(val_sampler):,}")

    ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
    config = LittleBitRecursiveConfig(**ckpt["config"])
    config.dropout = args.dropout
    model = LittleBitRecursiveLM(config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)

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
    best_val_loss = float("inf")
    best_step = 0
    consec_nan = 0
    args.save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = args.save_dir / "checkpoint.pt"
    model.train()

    for step in range(1, args.steps + 1):
        lr_now = _lr_for_step(step - 1, args.steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now

        t0 = time.perf_counter()
        x, y = train_sampler.next_batch(device)
        _, loss, _ = model(
            x, targets=y, return_metrics=False, label_smoothing=args.label_smoothing
        )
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
            avg_ms = (
                sum(step_times[-args.eval_every :]) / len(step_times[-args.eval_every :])
            ) * 1000.0
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_step = step
                cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(
                    {"config": config.to_dict(), "state_dict": cpu_state},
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
                f"step {step:4d}/{args.steps} | train={entry['train_loss']:.4f} | "
                f"val={entry['val_loss']:.4f} (ppl={entry['val_ppl']:.2f}){tag} | "
                f"{entry['ms_per_step']:.1f} ms/step"
            )

    # Reload best checkpoint for sample generation and parity check
    reloaded_ckpt = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    reloaded = LittleBitRecursiveLM(LittleBitRecursiveConfig(**reloaded_ckpt["config"]))
    reloaded.load_state_dict(reloaded_ckpt["state_dict"])
    reloaded = reloaded.to(device)

    test_prompts = [
        "hello",
        "what are you",
        "what is 1+1",
        "How are you today?",
        "Tell me a short story about a dog.",
    ]
    samples = [{"user": p, "assistant": _reply(reloaded, tok, p, device)} for p in test_prompts]

    reloaded_val_loss, reloaded_val_ppl, _ = evaluate(
        reloaded,
        ChatBatchSampler(
            chat_paths["val"],
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            pad_id=tok.pad_id,
            seed=args.seed + 1,
        ),
        device,
        args.eval_batches,
    )
    print(
        f"Best step={best_step} (val={best_val_loss:.4f}) | "
        f"Reloaded parity check: val={reloaded_val_loss:.4f} (ppl={reloaded_val_ppl:.2f})"
    )

    final = history[-1]
    summary = {
        "init_from": str(args.init_from),
        "device": device_name(device),
        "steps": args.steps,
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 4),
        "train_pairs": len(train_sampler),
        "val_pairs": len(val_sampler),
        "final_val_loss": final["val_loss"],
        "final_val_ppl": final["val_ppl"],
        "reloaded_val_loss": round(reloaded_val_loss, 4),
        "reloaded_val_ppl": round(reloaded_val_ppl, 2),
        "avg_ms_per_step": round((sum(step_times) / len(step_times)) * 1000.0, 2),
        "final_loop_metrics": final["loop_metrics"],
        "sample_conversations": samples,
        "history": history,
    }
    (args.save_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved chat checkpoint and metrics to {args.save_dir}")
    for s in samples:
        print(f"  User: {s['user']}\n  Assistant: {s['assistant']}\n")


if __name__ == "__main__":
    main()
