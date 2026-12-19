"""Kaggle T4 x2 DDP + FP16 AMP 3-stage training script for LittleBitRecursiveLM (v8)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from src.chat_data import ChatBatchSampler
from src.clean_val import has_clean_val
from src.data import TokenBatchSampler
from src.device import device_name, get_device
from src.model import (
    LittleBitRecursiveConfig,
    LittleBitRecursiveLM,
    convert_fp32_to_littlebit,
)
from src.optim import MuonAdamW
from src.streaming_data import (
    StreamingPackedPretrainDataset,
    build_prose_replay_shard,
    prepare_v8_sft_dataset,
    train_v8_tokenizer_and_val,
)
from src.tokenizer import SimpleTokenizer


def _init_dist(prefer_device: str = "auto") -> tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and torch.cuda.is_available():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}"), rank, world_size, True

    dev = get_device(prefer_device)
    return dev, 0, 1, False


def _cleanup_dist(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_for_step(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (0.1 + 0.9 * cosine)


def _amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return (use_amp, amp_dtype, use_scaler). Prefers native BF16 on L4/A100, FP16+Scaler on T4."""
    if device.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def evaluate_lm(
    model: torch.nn.Module,
    val_sampler: TokenBatchSampler,
    device: torch.device,
    eval_batches: int,
    use_amp: bool,
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[float, float, list[dict[str, float]]]:
    raw = getattr(model, "module", model)
    raw.eval()
    losses: list[float] = []
    last_metrics: list[dict[str, float]] = []
    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

    for i in range(eval_batches):
        x, y = val_sampler.next_batch(device)
        with ctx:
            _, loss, metrics = raw(x, targets=y, return_metrics=(i == 0))
        assert loss is not None
        losses.append(float(loss.item()))
        if i == 0:
            last_metrics = metrics

    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(mean_loss, 20.0))
    raw.train()
    return mean_loss, ppl, last_metrics


@torch.no_grad()
def evaluate_per_loop_ppl(
    model: torch.nn.Module,
    val_sampler: TokenBatchSampler,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype = torch.float16,
) -> list[float]:
    raw = getattr(model, "module", model)
    raw.eval()
    x, y = val_sampler.next_batch(device)
    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
    ppls: list[float] = []
    for k in range(1, raw.config.num_loops + 1):
        with ctx:
            _, loss, _ = raw(x, targets=y, num_loops=k)
        assert loss is not None
        ppls.append(round(math.exp(min(float(loss.item()), 20.0)), 2))
    raw.train()
    return ppls


def chunked_kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temp: float = 2.0,
    chunk_tokens: int = 2048,
) -> torch.Tensor:
    """Memory-bounded FP32 KL(teacher || student) * temp^2 over flattened tokens."""
    s_flat = student_logits.reshape(-1, student_logits.shape[-1])
    t_flat = teacher_logits.reshape(-1, teacher_logits.shape[-1])
    total_tokens = s_flat.shape[0]
    if total_tokens == 0:
        return student_logits.sum() * 0.0

    total_kl = s_flat.new_zeros((), dtype=torch.float32)
    for start in range(0, total_tokens, chunk_tokens):
        end = min(start + chunk_tokens, total_tokens)
        s_log_p = F.log_softmax(s_flat[start:end].float() / temp, dim=-1)
        t_log_p = F.log_softmax(t_flat[start:end].float() / temp, dim=-1)
        total_kl = total_kl + F.kl_div(s_log_p, t_log_p, reduction="sum", log_target=True)
    return (total_kl / float(total_tokens)) * (temp * temp)


def _save_ckpt(path: Path, model: torch.nn.Module, extra: dict | None = None) -> None:
    raw = getattr(model, "module", model)
    cpu_state = {k: v.detach().cpu() for k, v in raw.state_dict().items()}
    payload = {"config": raw.config.to_dict(), "state_dict": cpu_state}
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a session killed mid-save cannot corrupt the checkpoint we resume from.
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _time_is_up(deadline: float | None, device: torch.device, is_ddp: bool) -> bool:
    """True once the time budget is spent. Rank 0 decides, so every rank stops on the same step."""
    if deadline is None:
        return False
    stop = time.perf_counter() >= deadline
    if is_ddp:
        flag = torch.tensor([int(stop)], device=device)
        dist.broadcast(flag, src=0)
        stop = bool(flag.item())
    return stop


def _write_run_metrics(save_dir: Path, stage: str, step: int, total_steps: int, history: list[dict]) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "stage": stage,
        "step": step,
        "total_steps": total_steps,
        "complete": step >= total_steps,
        "history": history,
    }
    (save_dir / "metrics.json").write_text(json.dumps(report, indent=2))


def _make_adamw(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        foreach=False,
        fused=False,
    )


_HIDDEN_LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down")


def _make_muon(model: torch.nn.Module, lr: float, muon_lr: float) -> torch.optim.Optimizer:
    """Muon on the FP32 attention/MLP matrices; AdamW with the usual lr on embeddings, head, norms and scalars."""
    hidden, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        parts = name.split(".")
        if p.ndim == 2 and parts[-1] == "weight" and len(parts) >= 2 and parts[-2] in _HIDDEN_LAYERS:
            hidden.append(p)
        else:
            (decay if p.ndim >= 2 else no_decay).append(p)
    if not hidden:
        raise ValueError("Muon found no FP32 hidden matrices; it is only meant for FP32 pretraining")
    return MuonAdamW(
        [
            {"params": hidden, "kind": "muon", "lr_scale": muon_lr / lr, "weight_decay": 0.0},
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


class TokenFileDataset:
    """Reads pre-tokenized (seq_len + 1)-token windows in order, so every ablation sees identical data."""

    def __init__(self, path: Path, rank: int, world_size: int, skip: int, seq_len: int, needed: int) -> None:
        self.windows = np.load(path, mmap_mode="r")
        self.rank, self.world_size = rank, world_size
        self.docs_seen = skip
        if self.windows.ndim != 2 or self.windows.shape[1] != seq_len + 1:
            raise ValueError(f"{path} must have shape (n, {seq_len + 1}), found {self.windows.shape}")
        if needed > len(self.windows):
            raise ValueError(f"{path} has {len(self.windows):,} windows but this run needs {needed:,}")

    def __iter__(self):
        for i in range(self.docs_seen, len(self.windows)):
            if i % self.world_size == self.rank:
                # Round up to a full round over all ranks, so a resumed run repeats no rank's last window
                self.docs_seen = (i // self.world_size + 1) * self.world_size
                w = torch.from_numpy(self.windows[i].astype(np.int64))
                yield w[:-1], w[1:]


def run_tokenizer_stage(args: argparse.Namespace, rank: int, is_ddp: bool) -> None:
    if rank == 0:
        if args.dry_run:
            args.data_dir.mkdir(parents=True, exist_ok=True)
            txt = args.data_dir / "dry_corpus.txt"
            txt.write_text("hello world how are you today\n" * 200, encoding="utf-8")
            from src.tokenizer import TOOL_SPECIAL_TOKENS, train_bpe_tokenizer

            tok_path = args.data_dir / "tokenizer.json"
            train_bpe_tokenizer(txt, tok_path, vocab_size=256, extra_special_tokens=TOOL_SPECIAL_TOKENS)
            tok = SimpleTokenizer.from_file(tok_path)
            arr = np.asarray([tok.bos_id, 10, 11, 12, tok.eos_id] * 400, dtype=np.uint16)
            np.save(args.data_dir / "val_tokens.npy", arr)
            print(f"[dry-run] Tokenizer & val shard saved to {args.data_dir}")
        else:
            paths = train_v8_tokenizer_and_val(
                args.data_dir, vocab_size=args.vocab_size, seed=args.seed, recipe=args.data_recipe
            )
            print(f"Tokenizer & validation shard ready: {paths}")
    if is_ddp:
        dist.barrier()


def _check_resume(path: Path, res: dict, model: torch.nn.Module, data_recipe: str, settings: dict) -> None:
    """Refuse to continue a checkpoint with settings that would silently change the run."""
    saved_recipe = res.get("data_recipe", "v10")  # checkpoints from before recipes existed used v10
    if saved_recipe != data_recipe:
        hint = " Pass --data-recipe v10 to continue it." if saved_recipe == "v10" else ""
        raise ValueError(f"{path} was trained on data recipe {saved_recipe!r}, not {data_recipe!r}.{hint}")
    saved = dict(res.get("settings") or {"optimizer": "adamw"})  # older checkpoints: AdamW, seeds not recorded
    now = dict(settings)
    # These change the model without changing any tensor shape, so load_state_dict cannot notice
    saved_cfg = LittleBitRecursiveConfig(**res["config"])
    for key in ("qk_norm", "num_loops", "n_heads"):
        saved[key], now[key] = getattr(saved_cfg, key), getattr(model.config, key)
    diff = [f"{k}: saved {v!r}, now {now[k]!r}" for k, v in saved.items() if k in now and v != now[k]]
    if diff:
        raise ValueError(f"{path} was saved with different settings ({'; '.join(diff)}). Use the saved ones to resume.")


def run_pretrain_or_qat(
    args: argparse.Namespace,
    stage: str,
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
) -> None:
    # Counted from the start of the stage, so model conversion and stream skipping use up budget too.
    deadline = time.perf_counter() + args.max_hours * 3600.0 if args.max_hours > 0 else None
    use_amp, amp_dtype, use_scaler = _amp_config(device)
    amp_label = "BF16" if (use_amp and amp_dtype == torch.bfloat16) else ("FP16" if use_amp else "FP32")
    tok = SimpleTokenizer.from_file(args.data_dir / "tokenizer.json")
    seq_len = 32 if args.dry_run else args.seq_len
    batch_size = 4 if args.dry_run else args.batch_size
    grad_accum = 1 if args.dry_run else args.grad_accum
    target_tokens = 512 if args.dry_run else args.target_tokens
    eval_every_steps = 2 if args.dry_run else args.eval_every

    tokens_per_step = batch_size * grad_accum * seq_len * world_size
    total_steps = max(2, math.ceil(target_tokens / tokens_per_step))

    save_dir = args.save_dir / ("fp32" if stage == "pretrain" else "littlebit_qat")
    best_path = save_dir / "best.pt"
    latest_path = save_dir / "latest.pt"

    teacher: torch.nn.Module | None = None
    if stage == "pretrain":
        if args.dry_run:
            cfg = LittleBitRecursiveConfig(
                vocab_size=tok.vocab_size,
                d_model=64,
                n_heads=4,
                n_blocks=2,
                num_loops=4,
                max_seq_len=64,
                use_littlebit=False,
                use_loop_check=True,
            )
            model = LittleBitRecursiveLM(cfg)
            if args.init_from is not None:
                init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
                cfg = LittleBitRecursiveConfig(**init_ckpt["config"])
                model = LittleBitRecursiveLM(cfg)
                model.load_state_dict(init_ckpt["state_dict"])
        elif args.init_from is not None and not latest_path.exists():
            init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
            cfg = LittleBitRecursiveConfig(**init_ckpt["config"])
            model = LittleBitRecursiveLM(cfg)
            model.load_state_dict(init_ckpt["state_dict"])
            if rank == 0:
                print(f"[pretrain] Initialized weights from {args.init_from}")
        else:
            cfg = LittleBitRecursiveConfig(
                vocab_size=tok.vocab_size,
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_blocks=args.n_blocks,
                num_loops=args.num_loops,
                max_seq_len=args.seq_len,
                target_bpw=args.target_bpw,
                use_littlebit=False,
                use_loop_check=True,
                qk_norm=args.qk_norm,
            )
            model = LittleBitRecursiveLM(cfg)
    else:
        fp32_path = args.fp32_ckpt or (args.save_dir / "fp32" / "best.pt")
        ckpt = torch.load(fp32_path, map_location="cpu", weights_only=False)
        fp32_model = LittleBitRecursiveLM(LittleBitRecursiveConfig(**ckpt["config"]))
        fp32_model.load_state_dict(ckpt["state_dict"])
        fp32_model = fp32_model.to(device)
        val_s = TokenBatchSampler(args.data_dir / "val_tokens.npy", batch_size, seq_len, seed=args.seed + 1)
        fp32_loss, fp32_ppl, _ = evaluate_lm(fp32_model, val_s, device, 4 if args.dry_run else 20, use_amp, amp_dtype)
        model = convert_fp32_to_littlebit(
            fp32_model.cpu(), target_bpw=args.target_bpw, init=args.qat_init, quant=args.quant
        )
        if args.distill_alpha > 0.0:
            teacher = fp32_model.to(device).eval()
            teacher.requires_grad_(False)
        else:
            del fp32_model
        if rank == 0:
            svid_loss, svid_ppl, _ = evaluate_lm(
                model.to(device),
                TokenBatchSampler(args.data_dir / "val_tokens.npy", batch_size, seq_len, seed=args.seed + 1),
                device,
                4 if args.dry_run else 20,
                use_amp,
                amp_dtype,
            )
            print(f"FP32 val={fp32_loss:.4f} (ppl={fp32_ppl:.2f}) -> Converted, untrained val={svid_loss:.4f} (ppl={svid_ppl:.2f})")

    data_recipe = f"file:{args.tokens_file.name}+{args.tokens_offset}" if args.tokens_file else args.data_recipe
    if rank == 0 and data_recipe == "clean" and not args.dry_run and not has_clean_val(args.data_dir):
        print(
            f"WARNING: {args.data_dir / 'val_tokens.npy'} is not the held-out validation set, so val numbers may look "
            "too good. Run --stage tokenizer in a new --data-dir to build it."
        )
    settings = {"optimizer": args.optimizer, "seed": args.seed, "stream_seed": args.stream_seed}
    start_step = 0
    best_val_loss = float("inf")
    skip_docs = args.skip_docs
    saved_opt_state = None
    saved_scaler_state = None
    history: list[dict] = []
    if latest_path.exists() and not args.dry_run:
        res = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(res["state_dict"])
        start_step = int(res.get("step", 0))
        best_val_loss = float(res.get("best_val_loss", float("inf")))
        skip_docs = int(res.get("skip_docs", 0))
        saved_opt_state = res.get("optimizer")
        saved_scaler_state = res.get("scaler")
        history = list(res.get("history") or [])
        saved_total = res.get("total_steps")
        if saved_total is not None and int(saved_total) != total_steps:
            raise ValueError(
                f"{latest_path} was saved by a {saved_total}-step run, but these settings give {total_steps} steps. "
                "Resuming would change the learning-rate schedule; use the same --target-tokens, batch and GPU count."
            )
        _check_resume(latest_path, res, model, data_recipe, settings)
        if not best_path.exists():
            best_val_loss = float("inf")  # best.pt did not travel with latest.pt, so let the next eval recreate it
        if rank == 0:
            print(f"Resumed {stage} from step {start_step}/{total_steps}")

    model = model.to(device)
    if rank == 0:
        stats = model.summary_stats()
        print(
            f"[{stage}] Device={device_name(device)} | world={world_size} | AMP={amp_label} | "
            f"core={stats['packed_kb']:.2f} KB ({stats['avg_binary_bpw']:.4f} bin BPW) | "
            f"distill_alpha={args.distill_alpha} | steps={total_steps}"
        )

    if is_ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=True)

    if args.optimizer == "muon":
        optimizer = _make_muon(model, args.lr, args.muon_lr)
    else:
        optimizer = _make_adamw(model, args.lr)
    if saved_opt_state is not None:
        try:
            optimizer.load_state_dict(saved_opt_state)
        except Exception as exc:
            if rank == 0:
                print(f"Warning: could not restore optimizer state ({exc}); continuing with fresh optimizer.")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if saved_scaler_state:
        scaler.load_state_dict(saved_scaler_state)

    if args.tokens_file is not None:
        first = args.tokens_offset // seq_len
        needed = first + total_steps * grad_accum * batch_size * world_size
        ds = TokenFileDataset(args.tokens_file, rank, world_size, max(first, skip_docs), seq_len, needed)
    else:
        ds = StreamingPackedPretrainDataset(
            args.data_dir / "tokenizer.json",
            seq_len=seq_len,
            rank=rank,
            world_size=world_size,
            skip_docs=skip_docs,
            synthetic_only=args.dry_run,
            stream_seed=args.stream_seed,
            recipe=args.data_recipe,
        )
    it = iter(ds)
    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

    model.train()
    t_start = time.perf_counter()
    last_step = start_step
    for step in range(start_step + 1, total_steps + 1):
        lr_now = _lr_for_step(step - 1, total_steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now * g.get("lr_scale", 1.0)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(grad_accum):
            xs, ys = [], []
            for _ in range(batch_size):
                xi, yi = next(it)
                xs.append(xi)
                ys.append(yi)
            xb = torch.stack(xs).to(device, non_blocking=True)
            yb = torch.stack(ys).to(device, non_blocking=True)

            sync_ctx = model.no_sync() if (is_ddp and micro < grad_accum - 1) else nullcontext()
            with sync_ctx:
                with ctx:
                    s_logits, ce_loss, _ = model(
                        xb,
                        targets=yb,
                        deep_supervision_weight=args.deep_sup,
                    )
                    assert ce_loss is not None
                    if teacher is not None:
                        with torch.no_grad():
                            t_logits, _, _ = teacher(xb)
                        kd_loss = chunked_kl_distill_loss(
                            s_logits, t_logits, temp=args.distill_temp
                        )
                        loss = (1.0 - args.distill_alpha) * ce_loss + args.distill_alpha * kd_loss
                    else:
                        loss = ce_loss
                    loss_scaled = loss / float(grad_accum)
                scaler.scale(loss_scaled).backward()
                step_loss += float(loss.item()) / float(grad_accum)

        scaler.unscale_(optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(total_norm):
            scaler.step(optimizer)
        scaler.update()
        last_step = step
        stop_now = _time_is_up(deadline, device, is_ddp)

        if rank == 0 and (step % eval_every_steps == 0 or step == total_steps or stop_now):
            val_s = TokenBatchSampler(args.data_dir / "val_tokens.npy", batch_size, seq_len, seed=args.seed + 1)
            val_loss, val_ppl, loop_metrics = evaluate_lm(
                model, val_s, device, 4 if args.dry_run else 20, use_amp, amp_dtype
            )
            loop_ppls = evaluate_per_loop_ppl(model, val_s, device, use_amp, amp_dtype)
            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_sec = (step - start_step) * tokens_per_step / elapsed
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                _save_ckpt(best_path, model, {"step": step, "val_loss": val_loss})
            entry = {
                "step": step,
                "tokens": step * tokens_per_step,
                "train_loss": round(step_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "loop_ppls": loop_ppls,
                "tok_per_sec": round(tok_sec, 1),
                "loop_metrics": loop_metrics,
            }
            history.append(entry)
            _save_ckpt(
                latest_path,
                model,
                {
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "skip_docs": ds.docs_seen,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "total_steps": total_steps,
                    "history": history,
                    "data_recipe": data_recipe,
                    "settings": settings,
                },
            )
            _write_run_metrics(save_dir, stage, step, total_steps, history)
            print(
                f"[{stage}] step {step}/{total_steps} ({entry['tokens']:,} tok) | "
                f"val={val_loss:.4f} (ppl={val_ppl:.2f}) | loop_ppls={loop_ppls} | {tok_sec:,.0f} tok/s"
            )
        if is_ddp:
            dist.barrier()
        if stop_now and step < total_steps:
            if rank == 0:
                print(
                    f"[{stage}] Time budget of {args.max_hours:g} h reached: saved {latest_path} at step "
                    f"{step}/{total_steps}. Run the same command again to continue."
                )
            break

    if rank == 0:
        _write_run_metrics(save_dir, stage, last_step, total_steps, history)


def run_sft(
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
    is_ddp: bool,
) -> None:
    use_amp, amp_dtype, use_scaler = _amp_config(device)
    amp_label = "BF16" if (use_amp and amp_dtype == torch.bfloat16) else ("FP16" if use_amp else "FP32")
    tok_path = args.data_dir / "tokenizer.json"
    tok = SimpleTokenizer.from_file(tok_path)
    seq_len = 32 if args.dry_run else args.seq_len
    batch_size = 4 if args.dry_run else args.batch_size
    grad_accum = 1 if args.dry_run else args.grad_accum
    steps = 4 if args.dry_run else args.steps
    eval_every = 2 if args.dry_run else args.eval_every

    prose_npy = args.data_dir / "prose_replay.npy"
    use_prose_replay = args.prose_replay_ratio > 0.0
    if rank == 0:
        if args.dry_run:
            sft_dir = args.data_dir
            items = [(torch.randint(0, tok.vocab_size, (20,)), torch.randint(0, tok.vocab_size, (20,))) for _ in range(16)]
            torch.save(items, sft_dir / "chat_train.pt")
            torch.save(items[:8], sft_dir / "chat_val.pt")
            if use_prose_replay:
                np.save(prose_npy, np.random.randint(0, tok.vocab_size, size=(1024,), dtype=np.uint16))
        else:
            prepare_v8_sft_dataset(
                args.data_dir,
                tok_path,
                max_seq_len=seq_len,
                seed=args.seed,
                rebuild=args.rebuild_sft,
            )
            if use_prose_replay:
                try:
                    build_prose_replay_shard(
                        args.data_dir,
                        tok_path,
                        target_tokens=500_000,
                        seed=args.seed,
                        rebuild=args.rebuild_sft,
                    )
                except Exception as exc:
                    print(f"Warning: could not build prose_replay.npy ({exc}); continuing without prose replay.")
    if is_ddp:
        dist.barrier()

    init_ckpt = args.init_from or (args.save_dir / "littlebit_qat" / "best.pt")
    ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    cfg = LittleBitRecursiveConfig(**ckpt["config"])
    cfg.dropout = args.dropout
    model: torch.nn.Module = LittleBitRecursiveLM(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[device.index], find_unused_parameters=True)

    train_s = ChatBatchSampler(args.data_dir / "chat_train.pt", batch_size, seq_len, tok.pad_id, seed=args.seed + rank)
    prose_s = (
        TokenBatchSampler(prose_npy, batch_size, seq_len, seed=args.seed + 100 + rank)
        if (use_prose_replay and prose_npy.exists())
        else None
    )
    replay_rng = random.Random(args.seed + 999 + rank)
    optimizer = _make_adamw(model, args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()

    sft_dir = args.save_dir / "littlebit_chat"
    ckpt_out = sft_dir / "checkpoint.pt"
    best_val = float("inf")
    sft_history: list[dict] = []
    val_prose_path = args.data_dir / "val_tokens.npy"

    if rank == 0:
        print(
            f"[sft] Device={device_name(device)} | world={world_size} | steps={steps} | "
            f"lr={args.lr} | deep_sup={args.deep_sup} | "
            f"prose_replay={args.prose_replay_ratio if prose_s is not None else 0.0:.2f}"
        )

    model.train()
    for step in range(1, steps + 1):
        lr_now = _lr_for_step(step - 1, steps, args.lr)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        for micro in range(grad_accum):
            if prose_s is not None and replay_rng.random() < args.prose_replay_ratio:
                x, y = prose_s.next_batch(device)
            else:
                x, y = train_s.next_batch(device)
            sync_ctx = model.no_sync() if (is_ddp and micro < grad_accum - 1) else nullcontext()
            with sync_ctx:
                with ctx:
                    _, loss, _ = model(x, targets=y, deep_supervision_weight=args.deep_sup)
                    assert loss is not None
                    loss_scaled = loss / float(grad_accum)
                scaler.scale(loss_scaled).backward()
        scaler.unscale_(optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(total_norm):
            scaler.step(optimizer)
        scaler.update()

        if rank == 0 and (step % eval_every == 0 or step == steps):
            val_s = ChatBatchSampler(args.data_dir / "chat_val.pt", batch_size, seq_len, tok.pad_id, seed=args.seed + 1)
            raw = getattr(model, "module", model)
            raw.eval()
            losses = []
            with torch.no_grad():
                for _ in range(4 if args.dry_run else 20):
                    vx, vy = val_s.next_batch(device)
                    with ctx:
                        _, vl, _ = raw(vx, targets=vy)
                    assert vl is not None
                    losses.append(float(vl.item()))
            prose_loop_ppls: list[float] | None = None
            if val_prose_path.exists():
                val_prose_s = TokenBatchSampler(val_prose_path, batch_size, seq_len, seed=args.seed + 1)
                prose_loop_ppls = evaluate_per_loop_ppl(model, val_prose_s, device, use_amp, amp_dtype)
            raw.train()
            vloss = sum(losses) / len(losses)
            vppl = math.exp(min(vloss, 20.0))
            if vloss < best_val:
                best_val = vloss
                _save_ckpt(ckpt_out, model, {"step": step, "val_loss": vloss})
            rec: dict[str, object] = {"step": step, "val_loss": round(vloss, 4), "val_ppl": round(vppl, 2)}
            if prose_loop_ppls is not None:
                rec["prose_loop_ppls"] = prose_loop_ppls
            sft_history.append(rec)
            loop_str = f" | prose_loop_ppls={prose_loop_ppls}" if prose_loop_ppls is not None else ""
            print(f"[sft] step {step}/{steps} | val={vloss:.4f} (ppl={vppl:.2f}){loop_str}")
        if is_ddp:
            dist.barrier()

    if rank == 0:
        sft_dir.mkdir(parents=True, exist_ok=True)
        (sft_dir / "metrics.json").write_text(json.dumps({"stage": "sft", "history": sft_history}, indent=2))
        print(f"Saved final SFT checkpoint to {ckpt_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle T4 x2 DDP + FP16 AMP trainer")
    parser.add_argument("--stage", required=True, choices=["tokenizer", "pretrain", "qat", "sft"])
    parser.add_argument("--data-dir", type=Path, default=Path("data_v8"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints_v8"))
    parser.add_argument("--fp32-ckpt", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-blocks", type=int, default=2)
    parser.add_argument("--num-loops", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--target-bpw", type=float, default=0.75)
    parser.add_argument("--target-tokens", type=int, default=500_000_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument(
        "--max-hours",
        type=float,
        default=0.0,
        help="pretrain/qat: save and exit cleanly after this many hours (0 = no limit); rerun to resume",
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--deep-sup", type=float, default=0.2)
    parser.add_argument("--distill-alpha", type=float, default=0.0)
    parser.add_argument("--distill-temp", type=float, default=2.0)
    parser.add_argument("--stream-seed", type=int, default=None)
    parser.add_argument(
        "--skip-docs",
        type=int,
        default=0,
        help="with --init-from: start after this many documents ('skip_docs' in the old latest.pt, same recipe and seed)",
    )
    parser.add_argument(
        "--data-recipe",
        choices=["clean", "v10"],
        default="clean",
        help="clean: no repeated sources, whole documents, validation held out; v10: what v8-v10 trained on",
    )
    parser.add_argument("--tokens-file", type=Path, default=None, help="train on pre-tokenized windows (.npy)")
    parser.add_argument("--tokens-offset", type=int, default=0, help="skip this many tokens of --tokens-file")
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw", help="pretrain optimizer")
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--qk-norm", action="store_true")
    parser.add_argument("--quant", choices=["littlebit", "ternary"], default="littlebit")
    parser.add_argument("--qat-init", choices=["svid", "greedy"], default="svid", help="FP32 -> LittleBit conversion")
    parser.add_argument("--rebuild-sft", action="store_true")
    parser.add_argument("--prose-replay-ratio", type=float, default=0.15)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    device, rank, world_size, is_ddp = _init_dist(args.device)
    _set_seed(args.seed + rank)
    try:
        if args.stage == "tokenizer":
            run_tokenizer_stage(args, rank, is_ddp)
        elif args.stage in ("pretrain", "qat"):
            run_pretrain_or_qat(args, args.stage, device, rank, world_size, is_ddp)
        else:
            run_sft(args, device, rank, world_size, is_ddp)
    finally:
        _cleanup_dist(is_ddp)


if __name__ == "__main__":
    main()
