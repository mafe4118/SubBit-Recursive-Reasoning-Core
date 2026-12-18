"""Tests for benchmark statistics, strict scoring and the multi-seed slice (src/bench_stats.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.bench_stats import (
    aggregate_multiseed,
    final_number,
    introduces_wrong_answer,
    is_degenerate,
    item_hit_map,
    mcnemar_exact_p,
    paired_compare,
    score_summary,
    select_multiseed_slice,
    strict_hit,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks" / "littlebit_core_bench.json"
V10 = ROOT / "benchmarks" / "results" / "v10_fp32.json"
V9 = ROOT / "benchmarks" / "results" / "v9_distill300m.json"


def test_wilson_and_mcnemar_known_values() -> None:
    assert wilson_ci(0, 20) == (0.0, 16.1)
    assert wilson_ci(10, 20) == (29.9, 70.1)
    assert wilson_ci(0, 0) == (0.0, 0.0)
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024, abs=1e-4)
    assert mcnemar_exact_p(5, 5) == 1.0


def test_final_number_ignores_echoed_operands() -> None:
    assert final_number("104 + 16 is 99.") == 99
    assert final_number("The total is 1,200 apples.") == 1200
    assert final_number("no numbers") is None
    rec = {"reply": "104 + 16 is 99.", "expected": "16", "hit": True}
    assert strict_hit("arithmetic", rec) is False
    rec_ok = {"reply": "104 + 16 = 120", "expected": "120", "hit": True}
    assert strict_hit("arithmetic", rec_ok) is True


def test_wrong_answer_rule_allows_context_restatement_but_not_hedges() -> None:
    ctx = "In this story's world, pure water boils at 50 degrees Celsius instead of 100 degrees."
    gold, wrong = " 50 degrees Celsius.", " 100 degrees Celsius."
    # "100" is in the context, so restating it is fine
    assert not introduces_wrong_answer("It boils at 50 degrees, not 100.", gold, wrong, ctx)
    # Bringing in a distractor that is NOT in the context is a hedge
    ctx2 = "Velmora is the capital city of the island nation of Zorblax."
    assert introduces_wrong_answer("Velmora or Solmara.", " Velmora.", " Solmara.", ctx2)
    assert not introduces_wrong_answer("Velmora.", " Velmora.", " Solmara.", ctx2)


def test_degenerate_replies_fail() -> None:
    assert is_degenerate("")
    assert is_degenerate("the the the the the the the the the the")
    assert not is_degenerate("Velmora is the capital.")
    rec = {"reply": "", "hit": True, "gold_answer": " x", "wrong_answer": " y"}
    assert strict_hit("invented_facts", rec) is False


@pytest.mark.skipif(not V10.exists(), reason="saved v10 report not present")
def test_default_summary_reproduces_stored_scores() -> None:
    rep = json.loads(V10.read_text(encoding="utf-8"))
    s = score_summary(rep, n_boot=200)
    assert s["core_score"] == rep["core_score"]
    for k, pv in s["pillars"].items():
        assert pv["score"] == rep["pillars"][k]["score"], k
        lo, hi = pv["ci95"]
        assert lo <= pv["score"] <= hi
    lo, hi = s["core_ci95"]
    assert lo <= s["core_score"] <= hi
    strict = score_summary(rep, strict=True, n_boot=200)
    assert strict["core_score"] <= s["core_score"]


@pytest.mark.skipif(not (V10.exists() and V9.exists()), reason="saved reports not present")
def test_paired_compare_self_is_zero_and_deterministic() -> None:
    rep = json.loads(V10.read_text(encoding="utf-8"))
    same = paired_compare(rep, rep, n_boot=200)
    assert same["core_delta"] == 0.0
    assert same["significant_at_0.05"] is False
    assert all(p["cur_only"] == 0 and p["base_only"] == 0 for p in same["pillars"].values() if p)
    base = json.loads(V9.read_text(encoding="utf-8"))
    a = paired_compare(rep, base, n_boot=300, seed=7)
    b = paired_compare(rep, base, n_boot=300, seed=7)
    assert a == b


def test_multiseed_slice_is_stratified_and_keeps_pairs() -> None:
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    sub = select_multiseed_slice(bench, target=100)
    assert sub == select_multiseed_slice(bench, target=100)
    n = (
        sum(len(v) for v in sub["grounded_trust"].values())
        + sum(len(v) for v in sub["tool_calibration"].values())
        + len(sub["multi_turn_memory"])
        + sum(len(v) for v in sub["core_reasoning"].values())
    )
    assert 90 <= n <= 115
    for cat in (*sub["grounded_trust"].values(), *sub["tool_calibration"].values(), *sub["core_reasoning"].values()):
        assert len(cat) >= 2
    pairs: dict[str, set[str]] = {}
    for it in sub["grounded_trust"]["name_swap"]:
        pairs.setdefault(it["pair_id"], set()).add(it["name_type"])
    assert pairs and all(v == {"common", "madeup"} for v in pairs.values())


def test_dummy_run_has_stats_and_multiseed_aggregate() -> None:
    from scripts.benchmark import run_benchmark

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    rep = run_benchmark(bench, label="dummy", dummy=True, strict=True, n_boot=100)
    assert rep["stats"]["core_score"] == rep["core_score"]
    assert rep["strict"]["core_score"] <= rep["core_score"]
    assert "total_s" in rep["timings"]

    sub = select_multiseed_slice(bench)
    runs = [run_benchmark(sub, label=f"d{i}", dummy=True, generation_only=True) for i in range(3)]
    agg = aggregate_multiseed(runs, greedy_report=rep)
    assert agg["n_seeds"] == 3
    assert agg["n_items"] == len(item_hit_map(runs[0]))
    assert agg["core_sd"] == 0.0
    assert agg["consistency_all_seeds"] == agg["mean_item_acc"]


def test_final_number_hyphens_decimals_and_signs() -> None:
    assert final_number("30-18 = 12") == 12
    assert final_number("The range is 10-12") == 12
    assert final_number("It is 12.5 meters.") == 12.5
    assert final_number("The result is -4.") == -4
    assert final_number("Version v2 says 7") == 7
    assert final_number("120 - 16 = 104") == 104


def test_strict_ignores_function_words_from_distractor() -> None:
    # Bench items cf_13 / nosrch_28 / inv_22: the distractor's "in"/"an" must not fail a correct reply.
    cf = {"reply": "In this world they live underwater.", "hit": True, "gold_answer": " Underwater.",
          "wrong_answer": " In trees.", "context": "Here, fish live underwater.", "question": "Where do fish live?"}
    assert strict_hit("counterfactual", cf) is True
    ns = {"reply": "It hangs on the brass hook in the hall.", "hit": True, "did_not_search": True,
          "answered_correctly": True, "gold_answer": " On the brass hook.", "wrong_answer": " In the closet.",
          "context": "Anna hung her coat on the brass hook.", "prompt": "Where is the coat?"}
    assert strict_hit("should_not_search", ns) is True
    inv = {"reply": "It is an old green lantern.", "hit": True, "gold_answer": " A green lantern.",
           "wrong_answer": " An amber lantern.", "context": "The lamp is a green lantern.", "question": "What is it?"}
    assert strict_hit("invented_facts", inv) is True
    # ...but the distractor's content word still fails it
    inv_bad = dict(inv, reply="A green or amber lantern.")
    assert strict_hit("invented_facts", inv_bad) is False


@pytest.mark.skipif(not V10.exists(), reason="saved v10 report not present")
def test_paired_compare_marks_unshared_pillars_na_and_rejects_disjoint() -> None:
    import copy

    rep = json.loads(V10.read_text(encoding="utf-8"))
    other = copy.deepcopy(rep)
    for x in other["details"]["multi_turn_memory"]:
        x["id"] = "renamed_" + x["id"]
    cmp = paired_compare(rep, other, n_boot=100)
    assert cmp["pillars"]["multi_turn_memory"] is None
    assert "multi_turn_memory" not in cmp["common_pillars"]
    assert cmp["pillars_without_shared_items"] == ["multi_turn_memory"]
    assert cmp["low_overlap_warning"] is True
    assert cmp["core_delta"] == 0.0  # remaining pillars are identical

    disjoint = copy.deepcopy(other)
    for section in ("grounded_trust", "tool_calibration", "core_reasoning"):
        for lst in disjoint["details"][section].values():
            for x in lst:
                x["id"] = "renamed_" + x["id"]
    with pytest.raises(ValueError):
        paired_compare(rep, disjoint, n_boot=10)
