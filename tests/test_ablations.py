"""Tests for the clean data recipe, held-out validation, new layers/optimizer, and the ablation runner."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import scripts.run_ablations as ra
import scripts.train_kaggle as tk
import src.streaming_data as sd
from src.clean_val import ensure_clean_val, evaluate_clean, has_clean_val, write_clean_val, write_text_atomic
from src.littlebit import LittleBitLinear, TernaryLinear
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM, convert_fp32_to_littlebit
from src.optim import MuonAdamW, orthogonalize
from src.tokenizer import SimpleTokenizer, train_bpe_tokenizer

ROOT = Path(__file__).resolve().parent.parent


def _model(**kw) -> LittleBitRecursiveLM:
    base = dict(vocab_size=64, d_model=32, n_heads=2, n_blocks=2, num_loops=2, max_seq_len=32, use_littlebit=False)
    return LittleBitRecursiveLM(LittleBitRecursiveConfig(**{**base, **kw}))


@pytest.fixture()
def tok_path(tmp_path: Path) -> Path:
    corpus = tmp_path / "c.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog 0123456789\n" * 200, encoding="utf-8")
    train_bpe_tokenizer(corpus, tmp_path / "tokenizer.json", vocab_size=200)
    return tmp_path / "tokenizer.json"


# ------------------------------------------------------------ data recipe


class _Rows:
    """Stand-in for a streaming dataset."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def shuffle(self, seed: int, buffer_size: int) -> "_Rows":
        return self

    def skip(self, n: int) -> "_Rows":
        return _Rows(self.rows[n % len(self.rows) :])

    def __iter__(self):
        return iter(self.rows)


@pytest.fixture()
def fake_hub(monkeypatch: pytest.MonkeyPatch):
    opened: list[tuple] = []
    words = "the quick brown fox jumps over the lazy dog "

    def load_dataset(name, config=None, data_files=None, split="train", streaming=True):
        opened.append((name, config, data_files))
        if "fineweb" in name:
            label = "unseen" if data_files == sd.EDU_VAL_FILE else "edu"
            return _Rows([{"text": f"{label} {i} " + words * 200} for i in range(400)])
        if "wikipedia" in name:
            return _Rows([{"title": f"Article {i}", "text": f"wiki Article {i} " + words * 20} for i in range(4000)])
        return _Rows([{"messages": [{"role": "user", "content": f"chat {i} " + words}, {"role": "assistant", "content": words * 10}]} for i in range(4000)])

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    return opened


def test_clean_recipe_hits_token_shares_without_repeats(tok_path: Path, fake_hub) -> None:
    ds = sd.StreamingPackedPretrainDataset(tok_path, seq_len=32, recipe="clean", shuffle_windows=8)
    docs = list(itertools.islice(ds._iter_clean_documents(), 600))
    assert len({t for _, t in docs}) == len(docs)
    assert max(len(t) for s, t in docs if s == "edu") > 4000  # whole documents, no cut
    chars = {s: sum(len(t) for q, t in docs if q == s) for s in sd.CLEAN_TOKEN_SHARES}
    for s, share in sd.CLEAN_TOKEN_SHARES.items():
        assert chars[s] / sum(chars.values()) == pytest.approx(share, abs=0.03)
    assert not any(sd.is_held_out_article(" ".join(t.split()[1:3])) for s, t in docs if s == "wiki")
    edu_files = next(o[2] for o in fake_hub if "fineweb" in o[0])
    assert sd.EDU_VAL_FILE not in edu_files and len(edu_files) == 13
    assert not any(o[1] == "everyday-conversations" for o in fake_hub)


def test_network_error_continues_without_repeating_or_losing_documents(tok_path: Path, fake_hub, monkeypatch) -> None:
    def docs(ds) -> list:
        return list(itertools.islice(ds._iter_clean_documents(), 300))

    make = lambda: sd.StreamingPackedPretrainDataset(tok_path, recipe="clean", retry_backoff_sec=0.0)
    expected = docs(make())

    real_iter, drops = _Rows.__iter__, iter([0, 3, 40, 41, 90])  # one drop per opened stream, then no more

    def flaky(self):
        limit = next(drops, None)
        for i, row in enumerate(real_iter(self)):
            if i == limit:
                raise ConnectionError("dropped")
            yield row

    monkeypatch.setattr(_Rows, "__iter__", flaky)
    opened = len(fake_hub)
    assert docs(make()) == expected
    assert len(fake_hub) - opened > 3  # the streams really were reopened


def test_clean_windows_are_shifted_by_one_and_split_over_ranks(tok_path: Path, fake_hub) -> None:
    ds = sd.StreamingPackedPretrainDataset(tok_path, seq_len=32, recipe="clean", shuffle_windows=8)
    for x, y in itertools.islice(ds, 50):
        assert len(x) == len(y) == 32 and torch.equal(x[1:], y[:-1])
    with pytest.raises(ValueError):
        sd.StreamingPackedPretrainDataset(tok_path, recipe="nope")


def test_token_file_resume_neither_skips_nor_repeats(tmp_path: Path) -> None:
    np.save(tmp_path / "w.npy", np.arange(12 * 5, dtype=np.uint16).reshape(12, 5))

    def ds(rank: int, skip: int):
        return tk.TokenFileDataset(tmp_path / "w.npy", rank, 2, skip, 4, 12)

    first, seen = [], []
    for rank in (0, 1):
        d = ds(rank, 0)
        first += [int(x[0]) // 5 for x, _ in itertools.islice(d, 3)]
        seen.append(d.docs_seen)
    assert seen == [6, 6]
    rest = [int(x[0]) // 5 for rank in (0, 1) for x, _ in ds(rank, seen[0])]
    assert sorted(first + rest) == list(range(12))
    with pytest.raises(ValueError, match="needs"):
        tk.TokenFileDataset(tmp_path / "w.npy", 0, 1, 0, 4, 13)


# ------------------------------------------------------------ validation


def test_evaluate_clean_matches_the_model_and_restores_it(tok_path: Path, tmp_path: Path) -> None:
    tok = SimpleTokenizer.from_file(tok_path)
    texts = {s: [f"{s} the quick brown fox jumps over the lazy dog " * 5] * 8 for s in ("edu", "wiki", "chat")}
    write_clean_val(tmp_path, tok, texts)
    model = _model(vocab_size=tok.vocab_size, num_loops=3).train()
    res = evaluate_clean(model, tmp_path, torch.device("cpu"), seq_len=32, batch_size=3)
    assert model.training and not model.blocks[-1].loop_check._forward_hooks
    ids = torch.from_numpy(np.load(tmp_path / "val_clean" / "edu.npy").astype(np.int64))
    n = res["edu"]["windows"]
    x, y = ids[: n * 32].view(n, 32), ids[1 : n * 32 + 1].view(n, 32)
    model.eval()
    for k in (1, 2, 3):
        with torch.no_grad():
            assert float(model(x, targets=y, num_loops=k)[1]) == pytest.approx(res["edu"]["loop_losses"][k - 1], abs=1e-4)
    meta = json.loads((tmp_path / "val_clean" / "meta.json").read_text())["edu"]
    assert res["edu"]["bits_per_char"] == pytest.approx(res["edu"]["loss"] * meta["tokens"] / meta["chars"] / math.log(2))


def test_tokenizer_stage_validates_on_held_out_text(tmp_path: Path, fake_hub) -> None:
    for recipe in ("clean", "v10"):
        paths = sd.train_v8_tokenizer_and_val(tmp_path / recipe, vocab_size=200, recipe=recipe)
        text = SimpleTokenizer.from_file(paths["tokenizer"]).decode(np.load(paths["val_tokens"]).tolist())
        assert ("unseen 1 " in text) is (recipe == "clean")
        assert has_clean_val(tmp_path / recipe) is (recipe == "clean")
    opened = len(fake_hub)
    sd.train_v8_tokenizer_and_val(tmp_path / "clean", vocab_size=200, recipe="clean")
    assert len(fake_hub) == opened  # already complete, so nothing is downloaded again


def test_validation_is_never_overwritten_and_survives_interruption(tok_path: Path, tmp_path: Path, monkeypatch) -> None:
    tok = SimpleTokenizer.from_file(tok_path)
    texts = lambda: {s: [f"{s} the quick brown fox"] * 4 for s in ("edu", "wiki", "chat")}
    old = tmp_path / "old"
    old.mkdir()
    np.save(old / "val_tokens.npy", np.arange(5))
    with pytest.raises(FileExistsError, match="data-dir"):
        ensure_clean_val(old, tok, texts)
    assert np.load(old / "val_tokens.npy").tolist() == [0, 1, 2, 3, 4]

    new, real_save = tmp_path / "new", np.save
    for dies_at in ("wiki.npy", "val_tokens.npy"):

        def save(path, arr):
            real_save(path, arr)
            if Path(path).name == dies_at:
                raise KeyboardInterrupt

        monkeypatch.setattr(np, "save", save)
        with pytest.raises(KeyboardInterrupt):
            ensure_clean_val(new, tok, texts)
        assert not has_clean_val(new)
    monkeypatch.setattr(np, "save", real_save)
    ensure_clean_val(new, tok, texts)
    assert has_clean_val(new)


# ------------------------------------------------------------ layers and optimizer


@pytest.mark.parametrize("bpw", [0.75, 1.5])
def test_greedy_init_beats_svid(bpw: float) -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(48, 128, bias=False)
    eye = torch.eye(48)

    def err(layer) -> float:
        with torch.no_grad():
            return float((layer(eye).T - lin.weight).norm() / lin.weight.norm())

    svid = LittleBitLinear.from_linear(lin, bpw)
    greedy = LittleBitLinear.from_linear(lin, bpw, init="greedy")
    assert greedy.rank == svid.rank and greedy.effective_bpw() == svid.effective_bpw()
    assert err(greedy) < 0.95 * err(svid)
    greedy(eye).pow(2).sum().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in greedy.parameters())


def test_ternary_layer_uses_three_values_and_trains() -> None:
    lin = torch.nn.Linear(32, 64, bias=False)
    layer = TernaryLinear.from_linear(lin)
    q = layer.quantized_weight().detach()
    assert len(torch.unique((q / q.abs().max()).round())) == 3
    layer(torch.randn(4, 32)).pow(2).sum().backward()
    assert layer.weight.grad.abs().sum() > 0


def test_ternary_and_qk_norm_models_survive_conversion_and_reload() -> None:
    fp = _model(qk_norm=True).eval()
    x = torch.randint(0, 64, (2, 16))
    for kw in ({"quant": "ternary"}, {"init": "greedy"}):
        lb = convert_fp32_to_littlebit(fp, 0.75, **kw).eval()
        again = LittleBitRecursiveLM(LittleBitRecursiveConfig(**lb.config.to_dict())).eval()
        again.load_state_dict(lb.state_dict())
        assert again.config.qk_norm
        assert torch.allclose(lb(x)[0], again(x)[0])
    assert convert_fp32_to_littlebit(fp, 0.75, quant="ternary").summary_stats()["avg_binary_bpw"] == pytest.approx(math.log2(3), abs=1e-3)


def test_old_configs_without_new_fields_still_load() -> None:
    cfg = _model().config.to_dict()
    del cfg["qk_norm"], cfg["quant"]
    assert LittleBitRecursiveConfig(**cfg).qk_norm is False


def test_orthogonalize_and_muon_step() -> None:
    for shape in ((16, 40), (40, 16)):
        s = torch.linalg.svdvals(orthogonalize(torch.randn(shape)))
        assert s.min() > 0.4 and s.max() < 1.4
    model = _model()
    opt = tk._make_muon(model, lr=4e-4, muon_lr=0.02)
    hidden = opt.param_groups[0]
    assert hidden["kind"] == "muon" and len(hidden["params"]) == 2 * 7
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(model.parameters()))
    x = torch.randint(0, 64, (8, 17))
    losses = []
    for _ in range(25):
        opt.zero_grad()
        loss = model(x[:, :-1], targets=x[:, 1:])[1]
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0] - 0.3
    clone = tk._make_muon(model, lr=4e-4, muon_lr=0.02)
    clone.load_state_dict(opt.state_dict())
    with pytest.raises(ValueError, match="FP32"):
        tk._make_muon(convert_fp32_to_littlebit(model, 0.75), 4e-4, 0.02)


def test_muon_adamw_group_matches_torch_adamw() -> None:
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(5, 3))
    b = torch.nn.Parameter(a.detach().clone())
    ours = MuonAdamW([{"params": [a], "weight_decay": 0.01}], lr=1e-2)
    ref = torch.optim.AdamW([b], lr=1e-2, weight_decay=0.01, foreach=False)
    for _ in range(5):
        g = torch.randn(5, 3)
        a.grad, b.grad = g.clone(), g.clone()
        ours.step(), ref.step()
    assert torch.allclose(a, b, atol=1e-6)


# ------------------------------------------------------------ runner


def test_smoke_test_files_are_not_reused_by_a_real_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ra, "SEQ", 4)
    path = tmp_path / "w.npy"
    assert not ra._has_windows(path, 40)
    np.save(path, np.zeros((10, 5), dtype=np.uint16))
    assert ra._has_windows(path, 40) and ra._has_windows(path, 8)
    assert not ra._has_windows(path, 41)

    ra._claim_out(tmp_path / "o", 0.003)
    ra._claim_out(tmp_path / "o", 0.003)
    with pytest.raises(SystemExit, match="different --out"):
        ra._claim_out(tmp_path / "o", 1.0)


def test_killed_write_leaves_the_old_file(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "result.json"
    write_text_atomic(path, "old")

    def dies_midway(self, *_a, **_k):
        self.write_bytes(b"ne")
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", dies_midway)
    with pytest.raises(KeyboardInterrupt):
        write_text_atomic(path, "new")
    assert path.read_text() == "old"


def test_runner_trains_resumes_and_summarizes(tmp_path: Path) -> None:
    """Whole flow on CPU with a toy model: prepare, out of time, resume, dependent runs, summary."""

    def cli(module: str, *a: object) -> str:
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / module), *map(str, a)], capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        return r.stdout

    cli("train_kaggle.py", "--stage", "tokenizer", "--dry-run", "--data-dir", tmp_path / "t")
    cli("train_kaggle.py", "--stage", "pretrain", "--data-dir", tmp_path / "t", "--save-dir", tmp_path / "v8", "--device", "cpu", "--dry-run")
    # A dry-run teacher is d_model 64; the runner only needs it to share the tokenizer
    common = ["--data-dir", tmp_path / "d", "--out", tmp_path / "o", "--tiny", "--cpu", "--synthetic", "--scale", "0.00001",
              "--teacher", tmp_path / "v8" / "fp32" / "best.pt", "--tokenizer", tmp_path / "t" / "tokenizer.json"]
    cli("run_ablations.py", "prepare", *common)
    runs = ["p_old_data", "p_clean", "p_clean_seed2", "p_k2", "p_muon", "p_qknorm", "q_075_old_init", "q_150_greedy", "q_158_ternary", "q_from_muon", "q_from_clean"]
    out = cli("run_ablations.py", "run", *common, "--only", "p_clean", "q_from_clean", "--max-hours", "0.000001")
    assert "NOT FINISHED" in out
    out = cli("run_ablations.py", "run", *common, "--only", *runs)
    assert "ALL DONE" in out and "FAILED" not in out, out
    res = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert set(res) == set(runs)
    assert set(res["p_muon"]["conversion_075"]) == {"svid", "greedy"}
    assert len(res["p_k2"]["clean"]["edu"]["loop_losses"]) == 2
    md = (tmp_path / "o" / "summary.md").read_text(encoding="utf-8")
    assert "SMOKE TEST" in md and "Muon after compression" in md and "Rank or rounding" in md and "**Noise:**" in md
    assert not list((tmp_path / "o").rglob("latest.pt"))
    assert "11 runs already finished, 0 to do" in cli("run_ablations.py", "run", *common, "--only", *runs)
