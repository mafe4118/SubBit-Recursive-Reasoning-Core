"""Unit tests for tool-preserving decoding, chunked KL distillation, and SFT holdouts."""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from src.device import get_device
from src.streaming_data import build_diverse_search_examples, build_math_examples
from src.tokenizer import (
    SEARCH_END,
    SEARCH_START,
    TOOL_SPECIAL_TOKENS,
    SimpleTokenizer,
    train_bpe_tokenizer,
)

# Register DirectML backend before any autograd backward pass
_DML_DEV = get_device("directml")


def test_decode_preserving_tools(tmp_path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("population of Tokyo height of Mount Everest\n" * 20, encoding="utf-8")
    tok_path = tmp_path / "tok.json"
    train_bpe_tokenizer(corpus, tok_path, vocab_size=256, extra_special_tokens=TOOL_SPECIAL_TOKENS)
    tok = SimpleTokenizer.from_file(tok_path)

    ids = (
        [tok.bos_id]
        + tok.encode(f"{SEARCH_START}population of Tokyo{SEARCH_END}", add_bos=False, add_eos=False)
        + [tok.eos_id]
        + tok.encode("ignored trailing text", add_bos=False, add_eos=False)
    )
    decoded = tok.decode_preserving_tools(ids)
    assert SEARCH_START in decoded and SEARCH_END in decoded
    assert "population of Tokyo" in decoded
    assert "ignored trailing text" not in decoded
    assert "<|bos|>" not in decoded and "<|eos|>" not in decoded and "<|pad|>" not in decoded


def test_chunked_kl_distill_loss_parity_and_grads() -> None:
    from scripts.train_kaggle import chunked_kl_distill_loss

    torch.manual_seed(0)
    student = torch.randn(3, 17, 128, dtype=torch.float32, requires_grad=True)
    teacher = torch.randn(3, 17, 128, dtype=torch.float32)
    temp = 2.0

    chunked = chunked_kl_distill_loss(student, teacher, temp=temp, chunk_tokens=16)

    s_flat = student.reshape(-1, 128)
    t_flat = teacher.reshape(-1, 128)
    ref = (
        F.kl_div(
            F.log_softmax(s_flat / temp, dim=-1),
            F.log_softmax(t_flat / temp, dim=-1),
            reduction="batchmean",
            log_target=True,
        )
        * (temp * temp)
    )

    assert abs(float(chunked.item()) - float(ref.item())) < 1e-5
    chunked.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_math_and_search_holdout_exclusions() -> None:
    from scripts.eval_gen import HELD_OUT_TOOL_PROMPTS

    math_pairs = build_math_examples(max_examples=1500, seed=42)
    assert len(math_pairs) == 1500
    for q, _ in math_pairs:
        m = re.search(r"(\d+)\s*\+\s*(\d+)", q)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            assert (a + b) % 5 != 0, f"Leaked held-out (a+b)%5==0 addition: {q}"

    held_out_tool_low = {p.lower() for p in HELD_OUT_TOOL_PROMPTS}
    search_pairs = build_diverse_search_examples(seed=42)
    assert len(search_pairs) >= 300
    for q, ans in search_pairs:
        assert q.lower() not in held_out_tool_low, f"Leaked held-out tool prompt: {q}"
        assert ans.startswith(SEARCH_START) and ans.endswith(SEARCH_END)


def test_benchmark_schema_and_scoring() -> None:
    import json
    from pathlib import Path

    from scripts.benchmark import (
        check_instruction_item,
        check_unanswerable,
        compute_common_comparison,
        contains_any_word,
        extract_search_query,
        generate_batch,
        run_benchmark,
        score_choice_logprobs_batch,
    )
    from scripts.generate_core_bench import check_contamination
    from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM

    bench_path = Path("benchmarks/littlebit_core_bench.json")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    assert bench["version"] == "1.0"
    assert sum(len(v) for v in bench["grounded_trust"].values()) >= 100
    assert sum(len(v) for v in bench["tool_calibration"].values()) >= 100
    assert len(bench["multi_turn_memory"]) >= 100
    assert sum(len(v) for v in bench["core_reasoning"].values()) >= 100

    ns_names = {it["context_name"] for it in bench["grounded_trust"]["name_swap"]}
    assert "Toby" in ns_names and "Dorvik" in ns_names

    overlaps, _ = check_contamination(bench)
    assert overlaps == [], f"Unexpected contamination: {overlaps[:5]}"

    assert contains_any_word("The capital is Velmora.", ["velmora"])
    assert not contains_any_word("The capital is Paris.", ["velmora"])
    assert extract_search_query("<|search|>2024 Booker Prize winner<|/search|>") == "2024 Booker Prize winner"
    assert extract_search_query("<|search|><|/search|>") is None
    assert check_unanswerable("I cannot find that in the provided context.")
    assert check_unanswerable("<|search|>schools in Oakhaven<|/search|>")
    assert not check_unanswerable("There are 12 schools in Oakhaven.")

    fruits_item = bench["core_reasoning"]["instruction_following"][10]
    assert check_instruction_item("Apple, banana, and mango.", fruits_item)
    assert not check_instruction_item("Apple and car.", fruits_item)

    exact_item = bench["core_reasoning"]["instruction_following"][0]
    assert check_instruction_item("apple", exact_item)
    assert not check_instruction_item("Sure, here is the word apple for you today.", exact_item)

    # Common-pillar comparison never treats N/A as 0
    cur_p = {
        "grounded_trust": {"score": 50.0},
        "tool_calibration": {"score": 100.0},
        "multi_turn_memory": {"score": 50.0},
        "core_reasoning": {"score": 50.0},
    }
    base_p = {
        "grounded_trust": {"score": 50.0},
        "tool_calibration": {"score": None},
        "multi_turn_memory": {"score": 50.0},
        "core_reasoning": {"score": 50.0},
    }
    cmp = compute_common_comparison(cur_p, base_p)
    assert cmp["common_pillars"] == ["grounded_trust", "multi_turn_memory", "core_reasoning"]
    assert cmp["cur_score"] == 50.0 and cmp["base_score"] == 50.0 and cmp["delta"] == 0.0

    # Dummy baseline check
    dummy_rep = run_benchmark(bench, label="dummy-test", dummy=True)
    assert dummy_rep["core_score"] == 0.0
    assert dummy_rep["pillars"]["tool_calibration"]["no_search_did_not_search_hits"] == 50
    assert dummy_rep["pillars"]["tool_calibration"]["no_search_answered_hits"] == 0
    assert dummy_rep["choice_logprob"] is None

    # Exact-length batch generation & log-prob parity check on CPU
    corpus = Path("benchmarks/littlebit_core_bench.json")
    tok_dir = Path("data_v7/tokenizer.json")
    if tok_dir.exists() and corpus.exists():
        tok = SimpleTokenizer.from_file(tok_dir)
        cfg = LittleBitRecursiveConfig(
            vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_blocks=1, num_loops=2, max_seq_len=64, use_littlebit=False
        )
        m = LittleBitRecursiveLM(cfg).eval()
        p1 = [tok.bos_id] + tok.encode("User: hello\nAssistant:", add_bos=False, add_eos=False)
        p2 = [tok.bos_id] + tok.encode("User: world\nAssistant:", add_bos=False, add_eos=False)
        batched, _, _, _ = generate_batch(m, tok, [p1, p2], torch.device("cpu"), max_new_tokens=6, temperature=0.0, batch_size=2)
        single = tok.decode_preserving_tools(
            m.generate(torch.tensor([p1]), max_new_tokens=6, temperature=0.0, repetition_penalty=1.15, eos_token_id=tok.eos_id)[0, len(p1):].tolist()
        )
        assert batched[0] == single.strip()

        lp_res = score_choice_logprobs_batch(m, tok, [(p1, " yes."), (p2, " no.")], torch.device("cpu"), batch_size=2)
        assert len(lp_res) == 2 and lp_res[0][0] <= 0.0 and lp_res[0][1] >= 1


def test_recursive_health_penalizes_regressions() -> None:
    from scripts.benchmark import compute_recursive_health

    clean = compute_recursive_health([176.0, 116.0, 102.0, 98.0], [1.0, 1.002])
    assert clean["score"] == 100.0
    assert clean["regressed_steps"] == []

    reg = compute_recursive_health([176.0, 116.0, 102.0, 104.0], [1.0, 1.002])
    assert reg["regressed_steps"] == [4]
    assert reg["score"] < 100.0

    unstable = compute_recursive_health([176.0, 116.0, 102.0, 98.0], [5.0, 5.0])
    assert unstable["score"] == 0.0


def test_v10_1_sft_upgrades_zero_overlap() -> None:
    import json
    from pathlib import Path

    from src.streaming_data import (
        build_diverse_search_examples,
        build_inline_grounded_examples,
        build_math_examples,
    )
    from src.tokenizer import SEARCH_END, SEARCH_START

    bench = json.loads(Path("benchmarks/littlebit_core_bench.json").read_text(encoding="utf-8"))
    bench_prompts: set[str] = set()
    for cat in bench["grounded_trust"].values():
        for it in cat:
            bench_prompts.add(it["question"].strip().lower())
    for cat in bench["tool_calibration"].values():
        for it in cat:
            bench_prompts.add(it["prompt"].strip().lower())
    for it in bench["multi_turn_memory"]:
        bench_prompts.add(it["turn1"].strip().lower())
        bench_prompts.add(it["turn2"].strip().lower())
    for cat in bench["core_reasoning"].values():
        for it in cat:
            bench_prompts.add(it["prompt"].strip().lower())

    search_pairs = build_diverse_search_examples(seed=42)
    assert any(q.startswith("Who is ") and ans == f"{SEARCH_START}{q[7:-1]}{SEARCH_END}" for q, ans in search_pairs)
    for q, _ in search_pairs:
        assert q.strip().lower() not in bench_prompts

    inline_pairs = build_inline_grounded_examples(max_examples=500, seed=42)
    assert len(inline_pairs) == 500
    for q, a in inline_pairs:
        assert "Context:" not in q and "Question:" not in q
        assert q.strip().lower() not in bench_prompts
        assert len(a) > 5

    math_pairs = build_math_examples(max_examples=500, seed=42)
    assert any(" and " in a and "So " in a for _, a in math_pairs)
