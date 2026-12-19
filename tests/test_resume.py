"""Stop/resume tests for the pretrain and QAT stages of scripts/train_kaggle.py (CPU, synthetic data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

import scripts.train_kaggle as tk

SEQ, BATCH, STEPS = 16, 2, 6
TINY_HOURS = "0.000000001"  # already over budget, so the run stops after exactly one step


@pytest.fixture()
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data, save = tmp_path / "data", tmp_path / "ckpt"
    skips: list[int] = []
    real_ds = tk.StreamingPackedPretrainDataset

    def synthetic_ds(*args, **kwargs):
        skips.append(kwargs["skip_docs"])
        kwargs["synthetic_only"] = True
        return real_ds(*args, **kwargs)

    monkeypatch.setattr(tk, "StreamingPackedPretrainDataset", synthetic_ds)

    def call(*extra: str) -> None:
        argv = ["train_kaggle.py", "--device", "cpu", "--data-dir", str(data), "--save-dir", str(save), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        tk.main()

    call("--stage", "tokenizer", "--dry-run")

    def train(stage: str, *extra: str, steps: int = STEPS) -> None:
        call(
            "--stage", stage, "--d-model", "32", "--n-heads", "2", "--n-blocks", "1", "--num-loops", "2",
            "--seq-len", str(SEQ), "--batch-size", str(BATCH), "--grad-accum", "1", "--eval-every", "2",
            "--target-tokens", str(SEQ * BATCH * steps), "--distill-alpha", "0.5", *extra,
        )

    train.save = save
    train.skips = skips
    return train


def _metrics(folder: Path) -> dict:
    return json.loads((folder / "metrics.json").read_text())


def test_stop_then_resume_finishes_with_full_history(run) -> None:
    run("pretrain")
    qat = run.save / "littlebit_qat"
    assert _metrics(run.save / "fp32")["complete"] is True

    run("qat", "--max-hours", TINY_HOURS)
    first = _metrics(qat)
    assert (first["step"], first["total_steps"], first["complete"]) == (1, STEPS, False)
    ckpt = torch.load(qat / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 1 and ckpt["optimizer"]["state"] and ckpt["skip_docs"] > 0

    run("qat", "--max-hours", TINY_HOURS)
    assert _metrics(qat)["step"] == 2
    assert run.skips[-1] == ckpt["skip_docs"]  # continues in the data stream instead of repeating it

    run("qat")
    done = _metrics(qat)
    assert done["complete"] is True
    assert [h["step"] for h in done["history"]] == [1, 2, 4, 6]
    assert not list(qat.glob("*.tmp"))

    run("qat")  # rerunning a finished stage must not train further or lose the log
    assert _metrics(qat) == done


def test_resume_refuses_a_different_schedule(run) -> None:
    run("pretrain", "--max-hours", TINY_HOURS)
    with pytest.raises(ValueError, match="learning-rate schedule"):
        run("pretrain", steps=STEPS + 4)


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (["--qk-norm"], "qk_norm"),
        (["--optimizer", "muon"], "optimizer"),
        (["--seed", "7"], "seed"),
        (["--stream-seed", "7"], "stream_seed"),
        (["--num-loops", "3"], "num_loops"),
    ],
)
def test_resume_refuses_different_settings(run, flags: list[str], named: str) -> None:
    run("pretrain", "--max-hours", TINY_HOURS)
    with pytest.raises(ValueError, match=f"different settings.*{named}: saved"):
        run("pretrain", *flags)


def test_resume_recreates_missing_best_checkpoint(run) -> None:
    run("pretrain", "--max-hours", TINY_HOURS)
    best = run.save / "fp32" / "best.pt"
    latest = run.save / "fp32" / "latest.pt"
    ckpt = torch.load(latest, map_location="cpu", weights_only=False)
    ckpt["best_val_loss"] = 0.0  # unbeatable, so only the missing-file rule can recreate best.pt
    torch.save(ckpt, latest)
    best.unlink()
    run("pretrain")
    assert best.exists()


def test_old_checkpoints_without_new_fields_still_resume(run) -> None:
    run("pretrain", "--max-hours", TINY_HOURS)
    latest = run.save / "fp32" / "latest.pt"
    ckpt = torch.load(latest, map_location="cpu", weights_only=False)
    for key in ("scaler", "total_steps", "history", "data_recipe", "settings"):
        del ckpt[key]
    torch.save(ckpt, latest)
    with pytest.raises(ValueError, match="--data-recipe v10"):  # it was trained on the old recipe
        run("pretrain")
    with pytest.raises(ValueError, match="optimizer"):
        run("pretrain", "--data-recipe", "v10", "--optimizer", "muon")
    run("pretrain", "--data-recipe", "v10")
    assert _metrics(run.save / "fp32")["complete"] is True


def test_failed_save_keeps_previous_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tk.LittleBitRecursiveConfig(
        vocab_size=32, d_model=16, n_heads=2, n_blocks=1, num_loops=2, max_seq_len=8, use_littlebit=False
    )
    model, path = tk.LittleBitRecursiveLM(cfg), tmp_path / "latest.pt"
    tk._save_ckpt(path, model, {"step": 1})

    def dies_midway(_payload, target) -> None:
        Path(target).write_bytes(b"half a checkpoint")
        raise RuntimeError("session killed")

    monkeypatch.setattr(tk.torch, "save", dies_midway)
    with pytest.raises(RuntimeError):
        tk._save_ckpt(path, model, {"step": 2})
    assert torch.load(path, map_location="cpu", weights_only=False)["step"] == 1
