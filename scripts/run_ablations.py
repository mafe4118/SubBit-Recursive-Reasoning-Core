"""Small, cheap training experiments that decide the v11 recipe (see docs/TRAINING_DIAGNOSIS.md).

  prepare   tokenize both data recipes once and build held-out validation
  run       train every experiment, one per GPU at a time; rerun to resume
  summary   write summary.md / summary.json from whatever has finished
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.clean_val import collect_clean_val_texts, ensure_clean_val, evaluate_clean, write_text_atomic
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM, convert_fp32_to_littlebit
from src.streaming_data import StreamingPackedPretrainDataset
from src.tokenizer import SimpleTokenizer

SEQ = 512
ROWS = 128  # sequences per optimizer step, as in v10
MODEL = ["--d-model", "512", "--n-heads", "8", "--n-blocks", "2"]
M = 1_000_000
PRETRAIN_TOKENS = 100 * M
QAT_TOKENS = 50 * M
QAT_OFFSET = 100 * M  # QAT reads text that the 100M-token teachers have not seen


@dataclass
class Run:
    name: str
    stage: str  # "pretrain" or "qat"
    question: str
    args: list[str] = field(default_factory=list)
    data: str = "clean"
    tokens: int = PRETRAIN_TOKENS
    teacher: str = "v8"  # "v8" or the name of a pretrain run
    minutes: float = 72.0  # rough time on one T4


def _qat(name: str, question: str, *args: str, teacher: str = "v8", minutes: float = 66.0) -> Run:
    return Run(name, "qat", question, list(args), tokens=QAT_TOKENS, teacher=teacher, minutes=minutes)


# Most informative first, in case the session ends early
RUNS: list[Run] = [
    Run("p_old_data", "pretrain", "Old data recipe", data="v10"),
    Run("p_clean", "pretrain", "Clean data recipe (baseline)"),
    _qat("q_075_old_init", "Today's method", "--target-bpw", "0.75"),
    _qat("q_075_greedy", "Better conversion", "--target-bpw", "0.75", "--qat-init", "greedy"),
    _qat("q_150_greedy", "Double the bits", "--target-bpw", "1.5", "--qat-init", "greedy", minutes=80),
    _qat("q_158_ternary", "Full rank, about the same size as 1.5", "--quant", "ternary"),
    Run("p_muon", "pretrain", "Muon optimizer", ["--optimizer", "muon"], minutes=80),
    Run("p_clean_seed2", "pretrain", "Noise check: second seed", ["--seed", "43"]),
    Run("p_k2", "pretrain", "2 loops, same tokens", ["--num-loops", "2"], minutes=40),
    Run("p_k2_2x", "pretrain", "2 loops, about the same compute", ["--num-loops", "2"], tokens=2 * PRETRAIN_TOKENS, minutes=80),
    _qat("q_from_clean", "Compress the AdamW model", "--target-bpw", "0.75", "--qat-init", "greedy", teacher="p_clean"),
    _qat("q_from_muon", "Compress the Muon model", "--target-bpw", "0.75", "--qat-init", "greedy", teacher="p_muon"),
    Run("p_lr_8e-4", "pretrain", "2x learning rate", ["--lr", "8e-4"]),
    Run("p_lr_16e-4", "pretrain", "4x learning rate", ["--lr", "1.6e-3"]),
    Run("p_qknorm", "pretrain", "QK-norm", ["--qk-norm"]),
    _qat("q_100_greedy", "1.0 BPW", "--target-bpw", "1.0", "--qat-init", "greedy", minutes=72),
    _qat("q_075_lr_1e-4", "Half QAT learning rate", "--target-bpw", "0.75", "--qat-init", "greedy", "--lr", "1e-4"),
    _qat("q_075_lr_4e-4", "Double QAT learning rate", "--target-bpw", "0.75", "--qat-init", "greedy", "--lr", "4e-4"),
]
BY_NAME = {r.name: r for r in RUNS}


# ---------------------------------------------------------------- prepare


def _write_windows(recipe: str, tok_path: Path, out: Path, tokens: int, synthetic: bool, seq: int) -> str:
    n = math.ceil(tokens / seq)
    part = out.with_suffix(".part.npy")
    ds = StreamingPackedPretrainDataset(tok_path, seq, recipe=recipe, stream_seed=7 if recipe == "clean" else None, synthetic_only=synthetic)
    arr = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint16, shape=(n, seq + 1))
    t0, i = time.time(), 0
    while i < n:
        before = i
        for x, y in ds:
            arr[i, :-1], arr[i, -1] = x.numpy(), int(y[-1])
            i += 1
            if i % 20_000 == 0:
                print(f"[{recipe}] {i * seq / M:.0f}M / {n * seq / M:.0f}M tokens, {i * seq / (time.time() - t0):,.0f} tok/s", flush=True)
            if i == n:
                break
        if i == before or (i < n and not synthetic):
            raise RuntimeError(f"The {recipe} stream ended after {i:,} of {n:,} windows")
    arr.flush()
    del arr
    os.replace(part, out)
    shares = {k: round(v / max(1, sum(ds.tokens_by_source.values())), 3) for k, v in ds.tokens_by_source.items()}
    return f"[{recipe}] done: {n:,} windows" + (f", token shares {shares}" if recipe == "clean" and not synthetic else "")


def _has_windows(path: Path, tokens: int) -> bool:
    """False if the file is missing or was made for a smaller run, such as a smoke test."""
    if not path.exists():
        return False
    rows, width = np.load(path, mmap_mode="r").shape
    return width == SEQ + 1 and rows >= math.ceil(tokens / SEQ)


def prepare(args: argparse.Namespace) -> None:
    args.data_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.data_dir / "tokenizer.json"
    if not tok_path.exists():
        tok_path.write_bytes(args.tokenizer.read_bytes())

    def fake_texts() -> dict[str, list[str]]:
        return {s: [f"This is held out {s} text number {i}, written only for a test. " * 12 for i in range(40)] for s in ("edu", "wiki", "chat")}

    ensure_clean_val(args.data_dir, SimpleTokenizer.from_file(tok_path), fake_texts if args.synthetic else collect_clean_val_texts)
    print("Validation:", (args.data_dir / "val_clean" / "meta.json").read_text().replace("\n", ""))
    need = {r: max((_scaled(x.tokens, args.scale) + (_scaled(QAT_OFFSET, args.scale) if x.stage == "qat" else 0)) for x in RUNS if x.data == r) for r in ("clean", "v10")}
    jobs = {r: args.data_dir / f"windows_{r}.npy" for r in need if not _has_windows(args.data_dir / f"windows_{r}.npy", need[r])}
    pool = ProcessPoolExecutor(2)
    try:
        futures = [pool.submit(_write_windows, r, tok_path, p, need[r], args.synthetic, SEQ) for r, p in jobs.items()]
        for f in futures:
            print(f.result(), flush=True)
    finally:
        # Streaming readers can keep a worker alive for minutes after its file is complete
        for proc in list((pool._processes or {}).values()):
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------- run


def _scaled(tokens: int, scale: float) -> int:
    step = ROWS * SEQ
    return max(4, round(tokens * scale / step)) * step


def _load(path: Path) -> LittleBitRecursiveLM:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = LittleBitRecursiveLM(LittleBitRecursiveConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model


def _core_mb(model: LittleBitRecursiveLM) -> float:
    return float(model.summary_stats()["packed_kb"]) / 1024.0


def _conversion_error(fp32: LittleBitRecursiveLM, converted: LittleBitRecursiveLM) -> float:
    """Mean relative weight error over all layers, read back by pushing the identity through each layer."""
    errs = []
    for a, b in zip(fp32.blocks, converted.blocks):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down"):
            w = getattr(a, name).weight.detach()
            with torch.no_grad():
                approx = getattr(b, name)(torch.eye(w.shape[1])).T
            errs.append(float((w - approx).norm() / w.norm()))
    return sum(errs) / len(errs)


def _finish(run: Run, stage_dir: Path, out: Path, data_dir: Path, device: torch.device, scale: float) -> None:
    """Score the final weights on held-out text, keep them as final.pt, and drop the large optimizer file."""
    model = _load(stage_dir / "latest.pt")
    amp = torch.float16 if device.type == "cuda" else None
    windows = 10_000 if scale >= 1 else 16
    result = {"name": run.name, "stage": run.stage, "question": run.question, "tokens": _scaled(run.tokens, scale), "scale": scale, "teacher": run.teacher}
    result["core_mb"] = _core_mb(model)
    result["clean"] = evaluate_clean(model.to(device), data_dir, device, SEQ, max_windows=windows, amp_dtype=amp)
    if run.stage == "pretrain":
        # Does this recipe give a model that survives compression? (asked by Gemini, mainly for Muon)
        result["conversion_075"] = {}
        for init in ("svid", "greedy"):
            conv = convert_fp32_to_littlebit(model.cpu(), 0.75, init=init)
            err = _conversion_error(model, conv)
            scores = evaluate_clean(conv.to(device), data_dir, device, SEQ, max_windows=min(windows, 64), amp_dtype=amp)
            result["conversion_075"][init] = {"weight_error": err, "edu_bits_per_char": scores["edu"]["bits_per_char"]}
    payload = torch.load(stage_dir / "latest.pt", map_location="cpu", weights_only=False)
    tmp = out / "final.pt.tmp"
    torch.save({k: payload[k] for k in ("config", "state_dict", "step")}, tmp)
    os.replace(tmp, out / "final.pt")
    write_text_atomic(out / "result.json", json.dumps(result, indent=2))
    for name in ("latest.pt", "best.pt"):
        (stage_dir / name).unlink(missing_ok=True)


def _claim_out(out: Path, scale: float) -> None:
    """Keep one scale per output folder: results, checkpoints and teacher.json all depend on it."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "scale.txt"
    if not marker.exists():
        write_text_atomic(marker, repr(scale))
    elif float(marker.read_text()) != scale:
        raise SystemExit(f"{out} holds a run with --scale {marker.read_text()}, not {scale}. Use a different --out.")


def _train_cmd(run: Run, args: argparse.Namespace, out: Path, hours_left: float, teacher: Path | None) -> list[str]:
    tokens = _scaled(run.tokens, args.scale)
    micro = args.micro_batch
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts" / "train_kaggle.py"), "--stage", run.stage,
        "--data-dir", str(args.data_dir), "--save-dir", str(out), "--device", "cpu" if args.cpu else "auto",
        *MODEL, "--seq-len", str(SEQ),
        "--batch-size", str(micro), "--grad-accum", str(ROWS // micro), "--target-tokens", str(tokens),
        "--tokens-file", str(args.data_dir / f"windows_{run.data}.npy"),
        "--eval-every", str(max(1, min(150, tokens // (ROWS * SEQ) // 2))), "--max-hours", f"{hours_left:.4f}",
        "--deep-sup", "0.2", "--lr", "4e-4" if run.stage == "pretrain" else "2e-4",
    ]
    if run.stage == "qat":
        cmd += ["--fp32-ckpt", str(teacher), "--distill-alpha", "0.5", "--distill-temp", "2.0"]
        cmd += ["--tokens-offset", str(_scaled(QAT_OFFSET, args.scale))]
    return cmd + run.args  # later flags win, so run.args overrides the defaults above


def run_all(args: argparse.Namespace) -> None:
    deadline = time.time() + args.max_hours * 3600
    gpus = 0 if args.cpu else torch.cuda.device_count()
    if gpus == 0 and not args.cpu:
        raise SystemExit("No CUDA GPU found. Turn on GPU T4 x2, or pass --cpu for a tiny test.")
    todo = [r for r in RUNS if not args.only or r.name in args.only]
    for r in todo:
        if r.teacher in BY_NAME and r.teacher not in [x.name for x in todo] and not (args.out / r.teacher / "final.pt").exists():
            raise SystemExit(f"{r.name} needs {r.teacher}; add it to --only")
    pending = [r for r in todo if not (args.out / r.name / "result.json").exists()]
    print(f"{len(todo) - len(pending)} runs already finished, {len(pending)} to do on {max(1, gpus)} device(s)", flush=True)
    lock, running, failed = threading.Lock(), set(), set()

    def teacher_path(r: Run) -> Path:
        return args.teacher if r.teacher == "v8" else args.out / r.teacher / "final.pt"

    def pick() -> Run | None | str:
        hours = (deadline - time.time()) / 3600
        for r in pending:
            if r.stage == "qat" and r.teacher != "v8" and not (args.out / r.teacher / "result.json").exists():
                if r.teacher in failed:
                    pending.remove(r); failed.add(r.name)
                    return "again"
                continue
            if hours < 0.15 * args.scale:
                return None
            pending.remove(r); running.add(r.name)
            return r
        waiting = any(r.teacher in running for r in pending)
        return "wait" if waiting else None

    def worker(gpu: int) -> None:
        while True:
            with lock:
                r = pick()
            if r is None:
                return
            if isinstance(r, str):
                time.sleep(0 if r == "again" else 2)
                continue
            out = args.out / r.name
            out.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            if not args.cpu:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            hours = max(0.001, (deadline - time.time()) / 3600)
            t0 = time.time()
            print(f"[gpu {gpu}] start {r.name}: {r.question}", flush=True)
            try:
                with open(out / "log.txt", "a", encoding="utf-8") as log:
                    code = subprocess.run(_train_cmd(r, args, out, hours, teacher_path(r)), stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
                stage_dir = out / ("fp32" if r.stage == "pretrain" else "littlebit_qat")
                if code != 0:
                    raise RuntimeError(f"training exited with code {code}")
                if not json.loads((stage_dir / "metrics.json").read_text())["complete"]:
                    print(f"[gpu {gpu}] {r.name} paused: out of time, will resume next session", flush=True)
                    failed.add(r.name)  # only stops dependants in this session
                    continue
                _finish(r, stage_dir, out, args.data_dir, torch.device("cpu" if args.cpu else f"cuda:{gpu}"), args.scale)
                print(f"[gpu {gpu}] done {r.name} in {(time.time() - t0) / 60:.0f} min", flush=True)
            except Exception as exc:
                failed.add(r.name)
                tail = (out / "log.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
                print(f"[gpu {gpu}] FAILED {r.name}: {exc}\n{tail}", flush=True)
            finally:
                running.discard(r.name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summarize(args.out)
    left = [r.name for r in todo if not (args.out / r.name / "result.json").exists()]
    print("ALL DONE" if not left else f"NOT FINISHED: {', '.join(left)}. Attach this output and run again.", flush=True)


# ---------------------------------------------------------------- summary


def summarize(out: Path) -> None:
    res = {}
    for r in RUNS:
        f = out / r.name / "result.json"
        if f.exists():
            res[r.name] = json.loads(f.read_text())
    bpc = lambda n, s="edu": res[n]["clean"][s]["bits_per_char"]
    lines = [
        "# Ablation results", "",
        "Held-out text only. Lower bits/char is better. The change column is for unseen FineWeb-Edu.", "",
    ]
    if any(v["scale"] < 1 for v in res.values()):
        lines += ["**SMOKE TEST: only a few training steps, so these numbers mean nothing.**", ""]
    if {"p_clean", "p_clean_seed2"} <= res.keys():
        noise = 100 * abs(bpc("p_clean_seed2") / bpc("p_clean") - 1)
        lines += [f"**Noise:** changing only the seed moves edu bits/char by {noise:.2f}%. Treat smaller differences as ties.", ""]
    for stage, base, title in (("pretrain", "p_clean", "Pretraining (100M tokens)"), ("qat", "q_075_old_init", "Compression (50M tokens)")):
        rows = [r for r in RUNS if r.stage == stage and r.name in res]
        if not rows:
            continue
        extra = "| Error after 0.75 BPW conversion (old / greedy) " if stage == "pretrain" else "| Core MB | Loss added to its teacher (nats) "
        lines += [f"## {title}", "", f"| Run | What changed | Edu | Wiki | Chat | Edu vs `{base}` | Ppl by loop {extra}|", "|" + " :--- |" * 2 + " :---: |" * (6 if stage == "pretrain" else 7)]
        for r in rows:
            c = res[r.name]["clean"]
            delta = f"{100 * (bpc(r.name) / bpc(base) - 1):+.2f}%" if base in res else "n/a"
            loops = " → ".join(f"{math.exp(min(v, 20)):.1f}" for v in c["edu"]["loop_losses"])
            if stage == "pretrain":
                cv = res[r.name]["conversion_075"]
                tail = f"{cv['svid']['weight_error']:.3f} / {cv['greedy']['weight_error']:.3f}"
            else:
                t = res.get(r.teacher)
                gap = f"{c['edu']['loss'] - t['clean']['edu']['loss']:+.3f}" if t else ("see teacher.json" if not (out / "teacher.json").exists() else f"{c['edu']['loss'] - json.loads((out / 'teacher.json').read_text())['edu']['loss']:+.3f}")
                tail = f"{res[r.name]['core_mb']:.2f} | {gap}"
            lines.append(f"| `{r.name}` | {r.question} | {bpc(r.name):.4f} | {bpc(r.name, 'wiki'):.4f} | {bpc(r.name, 'chat'):.4f} | {delta} | {loops} | {tail} |")
        lines.append("")
    if {"q_from_clean", "q_from_muon"} <= res.keys():
        d = 100 * (bpc("q_from_muon") / bpc("q_from_clean") - 1)
        lines += [f"**Muon after compression:** {d:+.2f}% edu bits/char vs the AdamW model compressed the same way.", ""]
    if {"q_150_greedy", "q_158_ternary"} <= res.keys():
        d = 100 * (bpc("q_158_ternary") / bpc("q_150_greedy") - 1)
        lines += [f"**Rank or rounding:** full-rank ternary is {d:+.2f}% vs LittleBit 1.5 BPW. Clearly negative points to rank as the bottleneck; clearly positive means the learned factors matter more.", ""]
    missing = [r.name for r in RUNS if r.name not in res]
    if missing:
        lines += ["Not finished: " + ", ".join(f"`{m}`" for m in missing), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    write_text_atomic(out / "summary.json", json.dumps(res, indent=2))
    print("\n".join(lines), flush=True)


def score_teacher(args: argparse.Namespace) -> None:
    """Score the v8 teacher on the same held-out text, so compression loss can be reported."""
    if (args.out / "teacher.json").exists():
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    amp = torch.float16 if device.type == "cuda" else None
    res = evaluate_clean(_load(args.teacher).to(device), args.data_dir, device, SEQ, max_windows=10_000 if args.scale >= 1 else 16, amp_dtype=amp)
    write_text_atomic(args.out / "teacher.json", json.dumps(res, indent=2))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["prepare", "run", "summary"])
    p.add_argument("--data-dir", type=Path, default=Path("data_ablation"))
    p.add_argument("--out", type=Path, default=Path("ablation_out"))
    p.add_argument("--teacher", type=Path, help="v8 FP32 best.pt (512x2, 8k vocab)")
    p.add_argument("--tokenizer", type=Path, help="tokenizer.json that belongs to --teacher")
    p.add_argument("--max-hours", type=float, default=10.0)
    p.add_argument("--only", nargs="*", default=[], help="run names; default is all")
    p.add_argument("--scale", type=float, default=1.0, help="multiply every token budget (small value = smoke test)")
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--tiny", action="store_true", help="toy model and sequences (tests only)")
    p.add_argument("--synthetic", action="store_true", help="fake text, no downloads (tests only)")
    args = p.parse_args()
    if args.tiny:
        global SEQ, ROWS, MODEL
        SEQ, ROWS, args.micro_batch = 32, 4, 2
        MODEL = ["--d-model", "32", "--n-heads", "2", "--n-blocks", "2", "--num-loops", "4"]
    unknown = set(args.only) - BY_NAME.keys()
    if unknown:
        raise SystemExit(f"Unknown runs: {sorted(unknown)}")
    if args.command == "prepare":
        prepare(args)
        sys.stdout.flush()
        os._exit(0)  # same reason: do not wait for idle download threads
    elif args.command == "run":
        _claim_out(args.out, args.scale)
        score_teacher(args)
        run_all(args)
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
