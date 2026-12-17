"""Unit and overfit sanity tests for DirectMLAdamW and LittleBitRecursiveLM."""

from __future__ import annotations

import torch

from src.device import get_device
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM
from src.optim import DirectMLAdamW

# Ensure DirectML backend is registered before PyTorch autograd engine initializes
_DML_DEV = get_device("directml")


def test_directml_adamw_step() -> None:
    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    w = torch.randn(32, 32, device=dev, requires_grad=True)
    x = torch.randn(8, 32, device=dev)
    opt = DirectMLAdamW([w], lr=5e-2, weight_decay=0.01)

    loss0 = (x @ w).pow(2).mean()
    loss0.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    loss1 = (x @ w).pow(2).mean()
    assert torch.isfinite(loss1)
    assert loss1.item() < loss0.item()


def test_all_modes_forward_backward_generate() -> None:
    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    modes = [
        (False, True),   # fp32
        (True, False),   # littlebit_no_check
        (True, True),    # littlebit_check
    ]
    for use_lb, use_lc in modes:
        cfg = LittleBitRecursiveConfig(
            vocab_size=128,
            d_model=64,
            n_heads=4,
            num_loops=3,
            max_loops=4,
            max_seq_len=32,
            use_littlebit=use_lb,
            use_loop_check=use_lc,
        )
        model = LittleBitRecursiveLM(cfg).to(dev)
        x = torch.randint(0, 128, (2, 16), device=dev)
        y = torch.randint(0, 128, (2, 16), device=dev)

        logits, loss, metrics = model(x, targets=y, return_metrics=True)
        assert logits.shape == (2, 16, 128)
        assert loss is not None and torch.isfinite(loss)
        assert len(metrics) == 3

        loss.backward()
        for name, p in model.named_parameters():
            if not use_lc and "loop_check." in name:
                continue
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

        gen = model.generate(x[:1, :4], max_new_tokens=5, temperature=0.8, top_k=10)
        assert gen.shape == (1, 9)


def test_single_batch_overfit_littlebit_check() -> None:
    torch.manual_seed(0)
    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    cfg = LittleBitRecursiveConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        num_loops=3,
        max_loops=4,
        max_seq_len=32,
        use_littlebit=True,
        use_loop_check=True,
    )
    model = LittleBitRecursiveLM(cfg).to(dev)
    opt = DirectMLAdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    tokens = torch.randint(0, 64, (4, 17), device=dev)
    x = tokens[:, :-1]
    y = tokens[:, 1:]

    losses: list[float] = []
    for _ in range(40):
        _, loss, _ = model(x, targets=y)
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Did not overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_checkpoint_save_reload_parity(tmp_path) -> None:
    torch.manual_seed(0)
    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    cfg = LittleBitRecursiveConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        num_loops=3,
        max_loops=4,
        max_seq_len=32,
        use_littlebit=True,
        use_loop_check=True,
    )
    model = LittleBitRecursiveLM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False, fused=False)
    x = torch.randint(0, 64, (2, 12), device=dev)
    y = torch.randint(0, 64, (2, 12), device=dev)
    _, loss, _ = model(x, targets=y)
    assert loss is not None
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        logits_before, _, _ = model(x)

    ckpt_path = tmp_path / "ckpt.pt"
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.to_dict(), "state_dict": cpu_state}, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reloaded = LittleBitRecursiveLM(LittleBitRecursiveConfig(**ckpt["config"]))
    reloaded.load_state_dict(ckpt["state_dict"])
    reloaded = reloaded.to(dev)
    reloaded.eval()
    with torch.no_grad():
        logits_after, _, _ = reloaded(x)

    diff = (logits_before - logits_after).abs().max().item()
    assert diff < 1e-4, f"Reload parity failed: max diff={diff}"


def test_multi_block_recursive_forward_backward() -> None:
    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    cfg = LittleBitRecursiveConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_blocks=2,
        num_loops=3,
        max_loops=4,
        max_seq_len=32,
        use_littlebit=True,
        use_loop_check=True,
    )
    model = LittleBitRecursiveLM(cfg).to(dev)
    stats = model.summary_stats()
    assert stats["logical_params"] > 0 and stats["packed_kb"] > 0

    x = torch.randint(0, 64, (2, 12), device=dev)
    y = torch.randint(0, 64, (2, 12), device=dev)
    logits, loss, metrics = model(x, targets=y, return_metrics=True)
    assert logits.shape == (2, 12, 64)
    assert loss is not None and torch.isfinite(loss)
    assert len(metrics) == 3  # 1 LoopCheck per full multi-block loop

    loss.backward()
    for name, p in model.named_parameters():
        if "blocks.0.loop_check." in name:
            continue
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


def test_convert_fp32_to_littlebit() -> None:
    from src.model import convert_fp32_to_littlebit

    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    cfg = LittleBitRecursiveConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_blocks=2,
        num_loops=3,
        max_loops=4,
        max_seq_len=32,
        use_littlebit=False,
        use_loop_check=True,
    )
    fp32 = LittleBitRecursiveLM(cfg)
    lb = convert_fp32_to_littlebit(fp32, target_bpw=0.75).to(dev)
    stats = lb.summary_stats()
    assert stats["avg_binary_bpw"] < 1.0

    x = torch.randint(0, 64, (2, 12), device=dev)
    logits, _, _ = lb(x)
    assert torch.isfinite(logits).all()


def test_deep_supervision_forward_backward() -> None:
    dev = _DML_DEV if "privateuseone" in str(_DML_DEV) else torch.device("cpu")
    cfg = LittleBitRecursiveConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_blocks=2,
        num_loops=4,
        max_loops=4,
        max_seq_len=32,
        use_littlebit=True,
        use_loop_check=True,
    )
    model = LittleBitRecursiveLM(cfg).to(dev)
    x = torch.randint(0, 64, (2, 12), device=dev)
    y = torch.randint(0, 64, (2, 12), device=dev)
    _, loss, _ = model(x, targets=y, deep_supervision_weight=0.2)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if "blocks.0.loop_check." in name:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"


def test_streaming_dataset_recovers_from_transient_oserror(tmp_path: Path) -> None:
    from src.streaming_data import StreamingPackedPretrainDataset
    from src.tokenizer import train_bpe_tokenizer

    corpus = tmp_path / "c.txt"
    corpus.write_text("Once upon a time a tiny recursive model learned to read books carefully.\n" * 40, encoding="utf-8")
    tok_path = tmp_path / "tok.json"
    train_bpe_tokenizer(corpus, tok_path, vocab_size=128)

    ds = StreamingPackedPretrainDataset(
        tok_path=tok_path,
        seq_len=16,
        max_stream_retries=3,
        retry_backoff_sec=0.0,
    )
    calls = {"edu": 0}

    def fake_open(name: str, config: str | None, cycle: int):
        if "fineweb" in name:
            calls["edu"] += 1
            if calls["edu"] == 1:
                def broken():
                    raise OSError(9, "Bad file descriptor")
                    yield {}  # pragma: no cover
                return broken()
            return iter([{"text": "A long enough science paragraph about planets orbiting stars in the galaxy. " * 4}] * 20)
        if "wikipedia" in name:
            return iter([{"text": "A long enough encyclopedia entry about rivers flowing toward the ocean. " * 4}] * 20)
        return iter([{"messages": [{"role": "user", "content": "Hello there!"}, {"role": "assistant", "content": "Hi, how can I help you with your question today?"}]}] * 20)

    ds._open_stream = fake_open  # type: ignore[method-assign]
    x, y = next(iter(ds))
    assert x.shape == (16,) and y.shape == (16,)
    assert calls["edu"] >= 2


def test_new_sft_generators_zero_benchmark_overlap() -> None:
    import json
    from pathlib import Path
    from src.streaming_data import build_diverse_search_examples, build_multi_turn_recall_examples

    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "littlebit_core_bench.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    bench_prompts: set[str] = set()
    for cat in bench.get("grounded_trust", {}).values():
        for item in cat:
            bench_prompts.add(item["question"].strip().lower())
    for cat in bench.get("tool_calibration", {}).values():
        for item in cat:
            bench_prompts.add(item["prompt"].strip().lower())
    for item in bench.get("multi_turn_memory", []):
        bench_prompts.add(item["turn1"].strip().lower())
        bench_prompts.add(item["turn2"].strip().lower())
    for cat in bench.get("core_reasoning", {}).values():
        for item in cat:
            bench_prompts.add(item["prompt"].strip().lower())

    search_pairs = build_diverse_search_examples(seed=42)
    assert len(search_pairs) >= 400
    for q, ans in search_pairs:
        assert q.strip().lower() not in bench_prompts, f"Benchmark overlap in search: {q}"
        assert "<|search|>" in ans and "<|/search|>" in ans

    mt_examples = build_multi_turn_recall_examples(max_examples=600, seed=42)
    assert len(mt_examples) >= 200
    for turns in mt_examples:
        for u, _ in turns:
            assert u.strip().lower() not in bench_prompts, f"Benchmark overlap in multi-turn: {u}"
