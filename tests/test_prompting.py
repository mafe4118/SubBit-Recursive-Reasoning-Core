"""Tests for token-budgeted multi-turn prompt encoding (src/prompting.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.prompting import encode_chat_prompt
from src.tokenizer import TOOL_SPECIAL_TOKENS, SimpleTokenizer, train_bpe_tokenizer

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks" / "littlebit_core_bench.json"
REAL_TOKENIZERS = [ROOT / "checkpoints_v9" / "tokenizer.json", ROOT / "checkpoints_v10_fp32" / "tokenizer.json"]


@pytest.fixture(scope="module")
def tok(tmp_path_factory) -> SimpleTokenizer:
    d = tmp_path_factory.mktemp("tok")
    corpus = d / "corpus.txt"
    corpus.write_text(
        "User: my dog is called Milo\nAssistant: That is a lovely name for a dog.\n" * 30
        + "Context: the sky is blue and the grass is green\n" * 10
        + "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 ?.,!'\"-:;()\n" * 5,
        encoding="utf-8",
    )
    path = d / "tok.json"
    train_bpe_tokenizer(corpus, path, vocab_size=300, extra_special_tokens=TOOL_SPECIAL_TOKENS)
    return SimpleTokenizer.from_file(path)


def _legacy_benchmark_ids(tok, user_msg, max_seq_len, context=None, history=None):
    """Verbatim copy of the pre-change v1.0 benchmark encoder (1-turn cap)."""
    ids = [tok.bos_id]
    if history:
        for prev_u, prev_a in history[-1:]:
            ids.extend(tok.encode(f"User: {prev_u}\nAssistant: {prev_a}", add_bos=False, add_eos=False))
            ids.append(tok.eos_id)
            ids.extend(tok.encode("\n", add_bos=False, add_eos=False))
    if context:
        ids.extend(tok.encode(f"Context: {context.strip()}\n", add_bos=False, add_eos=False))
    ids.extend(tok.encode(f"User: {user_msg.strip()}\nAssistant:", add_bos=False, add_eos=False))
    if len(ids) > max_seq_len - 4:
        keep = max(1, max_seq_len - 5)
        ids = [tok.bos_id] + ids[-keep:]
    return ids


def test_keeps_all_turns_that_fit_and_recalls_distance_3(tok) -> None:
    history = [
        ("my dog is called Milo", "That is a lovely name."),
        ("the sky is blue", "Yes it is."),
        ("the grass is green", "Indeed."),
    ]
    info = encode_chat_prompt(tok, "what is my dog called", 512, history=history, reserve_tokens=64)
    assert info.turns_kept == 3 and info.turns_total == 3 and not info.truncated
    text = tok.decode(info.ids, skip_special_tokens=True)
    assert "Milo" in text
    assert text.index("Milo") < text.index("sky") < text.index("grass") < text.index("what is my dog called")


def test_drops_oldest_turns_first_and_respects_reserve(tok) -> None:
    history = [(f"my dog is called Milo {i}", "That is a lovely name for a dog.") for i in range(40)]
    max_seq, reserve = 128, 32
    info = encode_chat_prompt(tok, "what is my dog called", max_seq, history=history, reserve_tokens=reserve)
    assert 0 < info.turns_kept < 40
    assert len(info.ids) <= max_seq - reserve
    text = tok.decode(info.ids, skip_special_tokens=True)
    assert "Milo 39" in text and "Milo 0 " not in text  # newest kept, oldest dropped
    assert text.rstrip().endswith("Assistant:")
    assert info.ids[0] == tok.bos_id


def test_max_history_turns_cap_and_zero(tok) -> None:
    history = [("a", "b"), ("c", "d"), ("e", "f")]
    assert encode_chat_prompt(tok, "x", 512, history=history, max_history_turns=1).turns_kept == 1
    assert encode_chat_prompt(tok, "x", 512, history=history, max_history_turns=0).turns_kept == 0


def test_oversized_current_message_is_flagged(tok) -> None:
    info = encode_chat_prompt(tok, "the sky is blue " * 200, 128, history=[("a", "b")], reserve_tokens=16)
    assert info.truncated and info.turns_kept == 0
    assert len(info.ids) == 128 - 16 and info.ids[0] == tok.bos_id


def test_benchmark_v1_prompts_unchanged_with_synthetic_tokenizer(tok) -> None:
    from scripts.benchmark import encode_prompt_ids

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    long_reply = "That is a lovely name for a dog. " * 4
    for max_seq in (128, 256, 512):
        for it in bench["multi_turn_memory"]:
            h = [(it["turn1"], long_reply)]
            new = encode_prompt_ids(tok, it["turn2"], max_seq, history=h)
            old = _legacy_benchmark_ids(tok, it["turn2"], max_seq, history=h)
            untruncated = _legacy_benchmark_ids(tok, it["turn2"], 10**6, history=h)
            if len(untruncated) <= max_seq - 4:
                assert new == old
            else:
                # Intentional change: drop the old turn whole instead of cutting the prompt mid-sentence,
                # so the prompt is exactly <bos> + the full current question, with no turn-1 fragments.
                tail = tok.encode(f"User: {it['turn2'].strip()}\nAssistant:", add_bos=False, add_eos=False)
                assert new == [tok.bos_id] + tail
                assert len(new) <= max_seq - 4
        for it in bench["grounded_trust"]["invented_facts"]:
            assert encode_prompt_ids(tok, it["question"], max_seq, context=it["context"]) == _legacy_benchmark_ids(
                tok, it["question"], max_seq, context=it["context"]
            )


@pytest.mark.parametrize("tok_path", [p for p in REAL_TOKENIZERS if p.exists()] or [None])
def test_benchmark_v1_prompts_unchanged_with_real_tokenizer(tok_path) -> None:
    if tok_path is None:
        pytest.skip("no local release tokenizer")
    from scripts.benchmark import encode_prompt_ids

    rtok = SimpleTokenizer.from_file(tok_path)
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    reply = "Got it, I will remember that for you. " * 3  # ~40-token turn-1 reply like the bench generates
    n = 0
    for cat in bench["grounded_trust"].values():
        for it in cat:
            assert encode_prompt_ids(rtok, it["question"], 512, context=it["context"]) == _legacy_benchmark_ids(
                rtok, it["question"], 512, context=it["context"]
            )
            n += 1
    for cat in bench["tool_calibration"].values():
        for it in cat:
            assert encode_prompt_ids(rtok, it["prompt"], 512, context=it.get("context")) == _legacy_benchmark_ids(
                rtok, it["prompt"], 512, context=it.get("context")
            )
            n += 1
    for it in bench["multi_turn_memory"]:
        h = [(it["turn1"], reply)]
        assert encode_prompt_ids(rtok, it["turn1"], 512) == _legacy_benchmark_ids(rtok, it["turn1"], 512)
        assert encode_prompt_ids(rtok, it["turn2"], 512, history=h) == _legacy_benchmark_ids(rtok, it["turn2"], 512, history=h)
        n += 2
    for cat in bench["core_reasoning"].values():
        for it in cat:
            assert encode_prompt_ids(rtok, it["prompt"], 512) == _legacy_benchmark_ids(rtok, it["prompt"], 512)
            n += 1
    assert n == 520


@pytest.mark.parametrize("reserve", [64, 127, 128, 500])
def test_prompt_never_exceeds_window_even_with_huge_reserve(tok, reserve) -> None:
    max_seq = 128
    info = encode_chat_prompt(tok, "the sky is blue " * 300, max_seq, history=[("a", "b")], reserve_tokens=reserve)
    assert len(info.ids) <= max_seq
    assert len(info.ids) <= info.budget
    assert info.budget >= max_seq // 2  # reply reservation is capped at half the window
    assert info.ids[0] == tok.bos_id and info.truncated
