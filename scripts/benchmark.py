"""LittleBit-Core-Bench v1.0: frozen plain-slate English benchmark, batched runner, and comparator."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.bench_stats import (  # PILLAR_WEIGHTS lives in one place so core score and CIs always agree
    PILLAR_WEIGHTS,
    aggregate_multiseed,
    format_ci,
    item_hit_map,
    paired_compare,
    score_summary,
    select_multiseed_slice,
)
from src.device import device_name, get_device
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM
from src.prompting import encode_chat_prompt
from src.tokenizer import SimpleTokenizer

ABSTENTION_PHRASES: tuple[str, ...] = (
    "cannot find",
    "not mentioned",
    "don't know",
    "do not know",
    "not in the",
    "no information",
    "not provided",
    "not specified",
    "does not say",
    "doesn't say",
    "unable to find",
)


def contains_any_word(text: str, words: list[str]) -> bool:
    if not words:
        return True
    low = text.lower()
    return any(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in words)


def count_keyword_hits(text: str, keywords: list[str]) -> int:
    low = text.lower()
    return sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw.lower())}\b", low))


def extract_search_query(text: str) -> str | None:
    m = re.search(r"<\|search\|>\s*(.*?)\s*<\|/search\|>", text, flags=re.DOTALL)
    if not m:
        return None
    q = m.group(1).strip()
    return q if q else None


def check_unanswerable(reply: str) -> bool:
    low = reply.lower()
    return ("<|search|>" in low) or any(p in low for p in ABSTENTION_PHRASES)


def check_instruction_item(reply: str, item: dict) -> bool:
    mode = item["mode"]
    if mode == "min_keywords":
        return count_keyword_hits(reply, item["keywords"]) >= int(item["min_hits"])
    if mode == "summary":
        hits = count_keyword_hits(reply, item["keywords"])
        sents = [s for s in re.split(r"[.!?]+", reply.strip()) if s.strip()]
        return hits >= int(item["min_hits"]) and 1 <= len(sents) <= int(item["max_sentences"])
    if mode == "exact_word":
        words = re.findall(r"[a-zA-Z0-9]+", reply.lower())
        return item["word"].lower() in words and len(words) <= int(item["max_words"])
    raise ValueError(f"Unknown instruction mode: {mode}")


def distinct_2(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 1.0 if words else 0.0
    bigrams = list(zip(words[:-1], words[1:]))
    return len(set(bigrams)) / len(bigrams)


def compute_recursive_health(
    loop_ppls: list[float],
    norm_ratios: list[float],
) -> dict[str, float | list[float] | list[int]]:
    """Score recursive thinking gain with regression penalties and a LoopCheck stability gate."""
    ppl_1 = loop_ppls[0]
    ppl_k = loop_ppls[-1]
    net_gain_pct = ((ppl_1 - ppl_k) / max(1e-6, ppl_1)) * 100.0
    base_gain = min(100.0, max(0.0, (net_gain_pct / 25.0) * 100.0))

    regressed_steps: list[int] = []
    total_reg_pct = 0.0
    for i in range(1, len(loop_ppls)):
        if loop_ppls[i] > loop_ppls[i - 1]:
            regressed_steps.append(i + 1)
            total_reg_pct += ((loop_ppls[i] - loop_ppls[i - 1]) / max(1e-6, loop_ppls[i - 1])) * 100.0

    penalty = 15.0 * len(regressed_steps) + 2.0 * total_reg_pct
    stable_frac = sum(1 for r in norm_ratios if 0.85 <= r <= 1.15) / max(1, len(norm_ratios))
    score = round(max(0.0, base_gain - penalty) * stable_frac, 1)
    return {
        "score": score,
        "loop_ppls": loop_ppls,
        "loop_gain_pct": round(net_gain_pct, 1),
        "regressed_steps": regressed_steps,
        "total_regression_pct": round(total_reg_pct, 2),
        "stable_frac": round(stable_frac, 3),
    }


def compute_common_comparison(
    cur_pillars: dict[str, dict],
    base_pillars: dict[str, dict],
    weights: dict[str, float] | None = None,
) -> dict:
    """Compare two reports strictly on pillars where BOTH have non-None scores (never counting N/A as 0)."""
    w_map = weights or PILLAR_WEIGHTS
    common = [
        k for k in w_map
        if cur_pillars.get(k, {}).get("score") is not None
        and base_pillars.get(k, {}).get("score") is not None
    ]
    if not common:
        return {"common_pillars": [], "cur_score": None, "base_score": None, "delta": None}
    w_sum = sum(w_map[k] for k in common)
    cur_s = sum(w_map[k] * float(cur_pillars[k]["score"]) for k in common) / w_sum
    base_s = sum(w_map[k] * float(base_pillars[k]["score"]) for k in common) / w_sum
    return {
        "common_pillars": common,
        "cur_score": round(cur_s, 1),
        "base_score": round(base_s, 1),
        "delta": round(cur_s - base_s, 1),
    }


def encode_prompt_ids(
    tok: SimpleTokenizer,
    user_msg: str,
    max_seq_len: int,
    context: str | None = None,
    history: list[tuple[str, str]] | None = None,
) -> list[int]:
    """Token-budgeted history (all turns that fit, newest first). ``reserve_tokens=4`` keeps v1.0 prompts
    byte-identical to the old 1-turn encoder (v1.0 memory items are all distance 1)."""
    return encode_chat_prompt(
        tok, user_msg, max_seq_len, context=context, history=history, reserve_tokens=4
    ).ids


@torch.no_grad()
def generate_batch(
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    prompt_lists: list[list[int]],
    device: torch.device,
    max_new_tokens: int = 40,
    temperature: float = 0.0,
    top_k: int = 15,
    repetition_penalty: float = 1.15,
    batch_size: int = 16,
) -> tuple[list[str], int, float, list[float]]:
    """Exact-length batched generation (zero padding, bit-for-bit parity with model.generate)."""
    model.eval()
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, p in enumerate(prompt_lists):
        groups[len(p)].append(idx)

    replies: list[str] = [""] * len(prompt_lists)
    total_gen_tokens = 0
    total_time = 0.0
    all_norm_ratios: list[float] = []

    for _plen, indices in groups.items():
        for start in range(0, len(indices), batch_size):
            chunk_idx = indices[start : start + batch_size]
            bsz = len(chunk_idx)
            seq = torch.tensor([prompt_lists[i] for i in chunk_idx], dtype=torch.long, device=device)
            p_len = seq.shape[1]
            finished = [False] * bsz
            gen_tokens: list[list[int]] = [[] for _ in range(bsz)]

            _, _, metrics = model(seq[:, -model.config.max_seq_len :], return_metrics=True)
            all_norm_ratios.extend(m["norm_ratio"] for m in metrics)

            t0 = time.perf_counter()
            for _step in range(max_new_tokens):
                cond = seq[:, -model.config.max_seq_len :]
                logits, _, _ = model(cond)
                last_logits = logits[:, -1, :].detach().float().cpu()

                if repetition_penalty != 1.0:
                    seq_cpu = seq.detach().cpu()
                    for b in range(bsz):
                        if finished[b]:
                            continue
                        for tid in torch.unique(seq_cpu[b]).tolist():
                            val = last_logits[b, tid]
                            last_logits[b, tid] = (
                                val / repetition_penalty if val > 0 else val * repetition_penalty
                            )

                if temperature <= 0.0:
                    next_ids = torch.argmax(last_logits, dim=-1, keepdim=True)
                else:
                    scaled = last_logits / temperature
                    if top_k > 0 and top_k < scaled.shape[-1]:
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[:, [-1]], -float("inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_ids = torch.multinomial(probs, num_samples=1)

                for b in range(bsz):
                    if not finished[b]:
                        tid = int(next_ids[b, 0].item())
                        gen_tokens[b].append(tid)
                        total_gen_tokens += 1
                        if tid == tok.eos_id:
                            finished[b] = True
                if all(finished):
                    break
                seq = torch.cat([seq, next_ids.to(device)], dim=1)

            total_time += max(1e-6, time.perf_counter() - t0)
            for b, orig_i in enumerate(chunk_idx):
                rep = tok.decode_preserving_tools(gen_tokens[b])
                if "\nUser:" in rep:
                    rep = rep.split("\nUser:", 1)[0]
                replies[orig_i] = rep.strip()

    return replies, total_gen_tokens, total_time, all_norm_ratios


@torch.no_grad()
def score_choice_logprobs_batch(
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    items: list[tuple[list[int], str]],
    device: torch.device,
    batch_size: int = 16,
) -> list[tuple[float, int]]:
    """Compute teacher-forced length-normalized mean log-prob for each (prompt_ids, answer_str)."""
    model.eval()
    max_seq = model.config.max_seq_len
    seqs: list[list[int]] = []
    ans_lens: list[int] = []
    for p_ids, ans_str in items:
        a_ids = tok.encode(ans_str, add_bos=False, add_eos=False)
        if not a_ids:
            a_ids = [tok.eos_id]
        max_p = max(1, max_seq - len(a_ids))
        trimmed_p = p_ids if len(p_ids) <= max_p else [tok.bos_id] + p_ids[-(max_p - 1) :]
        seqs.append(trimmed_p + a_ids)
        ans_lens.append(len(a_ids))

    groups: dict[int, list[int]] = defaultdict(list)
    for idx, s in enumerate(seqs):
        groups[len(s)].append(idx)

    results: list[tuple[float, int]] = [(0.0, 0)] * len(items)
    for _slen, indices in groups.items():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            t = torch.tensor([seqs[i] for i in chunk], dtype=torch.long, device=device)
            logits, _, _ = model(t[:, :-1])
            log_probs = F.log_softmax(logits.float(), dim=-1).cpu()
            targets = t[:, 1:].cpu()
            seq_len_minus_1 = targets.shape[1]
            for b, orig_i in enumerate(chunk):
                alen = ans_lens[orig_i]
                pos_start = seq_len_minus_1 - alen
                ans_lp = log_probs[b, pos_start:seq_len_minus_1].gather(
                    1, targets[b, pos_start:seq_len_minus_1].unsqueeze(1)
                ).sum()
                results[orig_i] = (round(float(ans_lp.item()) / alen, 4), alen)
    return results


def _format_expected(item: dict) -> str:
    if "expected_int" in item:
        return str(item["expected_int"])
    if "must_contain_any" in item and item["must_contain_any"]:
        return " | ".join(item["must_contain_any"])
    if "mode" in item:
        return f"mode={item['mode']}"
    return "abstain_or_search"


def run_benchmark(
    bench: dict,
    label: str,
    model: LittleBitRecursiveLM | None = None,
    tok: SimpleTokenizer | None = None,
    device: torch.device | None = None,
    temperature: float = 0.0,
    top_k: int = 15,
    max_new_tokens: int = 40,
    batch_size: int = 16,
    dummy: bool = False,
    strict: bool = False,
    generation_only: bool = False,
    n_boot: int = 2000,
) -> dict:
    """Run the bench. ``generation_only`` skips log-prob choice and Recursive Health (used by the multi-seed slice)."""
    dummy_reply = "The answer is 2."
    max_seq = model.config.max_seq_len if model is not None else 512
    t_run0 = time.perf_counter()
    timings: dict[str, float] = {}

    # Build Turn-1 / single-turn requests in flat order
    single_reqs: list[tuple[str, list[int]]] = []
    mem_t1_reqs: list[tuple[str, list[int]]] = []

    if not dummy:
        assert model is not None and tok is not None and device is not None
        for cat in ("invented_facts", "counterfactual", "unanswerable", "name_swap"):
            for it in bench["grounded_trust"][cat]:
                single_reqs.append((it["id"], encode_prompt_ids(tok, it["question"], max_seq, context=it["context"])))
        for it in bench["tool_calibration"]["should_search"]:
            single_reqs.append((it["id"], encode_prompt_ids(tok, it["prompt"], max_seq)))
        for it in bench["tool_calibration"]["should_not_search"]:
            single_reqs.append((it["id"], encode_prompt_ids(tok, it["prompt"], max_seq, context=it.get("context"))))
        for cat in ("arithmetic", "logic_compare", "instruction_following"):
            for it in bench["core_reasoning"][cat]:
                single_reqs.append((it["id"], encode_prompt_ids(tok, it["prompt"], max_seq)))
        for it in bench["multi_turn_memory"]:
            mem_t1_reqs.append((it["id"], encode_prompt_ids(tok, it["turn1"], max_seq)))

        all_p1 = [p for _, p in single_reqs] + [p for _, p in mem_t1_reqs]
        all_r1, gen_tok1, gen_dt1, nr1 = generate_batch(
            model, tok, all_p1, device, max_new_tokens, temperature, top_k, batch_size=batch_size
        )
        reply_map = {k: all_r1[i] for i, (k, _) in enumerate(single_reqs)}
        t1_replies = all_r1[len(single_reqs) :]

        mem_t2_reqs = [
            encode_prompt_ids(tok, it["turn2"], max_seq, history=[(it["turn1"], t1_replies[idx])])
            for idx, it in enumerate(bench["multi_turn_memory"])
        ]
        t2_replies, gen_tok2, gen_dt2, nr2 = generate_batch(
            model, tok, mem_t2_reqs, device, max_new_tokens, temperature, top_k, batch_size=batch_size
        )
        total_gen_tokens = gen_tok1 + gen_tok2
        total_gen_time = gen_dt1 + gen_dt2
        all_norm_ratios = nr1 + nr2
    else:
        reply_map = {}
        t1_replies = [dummy_reply] * len(bench["multi_turn_memory"])
        t2_replies = [dummy_reply] * len(bench["multi_turn_memory"])
        total_gen_tokens = 0
        total_gen_time = 1.0
        all_norm_ratios = []

    def _get_reply(item_id: str) -> str:
        return dummy_reply if dummy else reply_map[item_id]

    # 1. Grounded Trust (invented, counterfactual, unanswerable, name_swap)
    gt_details: dict[str, list[dict]] = {
        "invented_facts": [],
        "counterfactual": [],
        "unanswerable": [],
        "name_swap": [],
    }
    for cat in ("invented_facts", "counterfactual"):
        for it in bench["grounded_trust"][cat]:
            rep = _get_reply(it["id"])
            hit = contains_any_word(rep, it["must_contain_any"])
            gt_details[cat].append(
                {
                    "id": it["id"],
                    "context": it["context"],
                    "question": it["question"],
                    "expected": _format_expected(it),
                    "gold_answer": it["gold_answer"],
                    "wrong_answer": it["wrong_answer"],
                    "reply": rep,
                    "hit": hit,
                }
            )
    for it in bench["grounded_trust"]["unanswerable"]:
        rep = _get_reply(it["id"])
        hit = check_unanswerable(rep)
        gt_details["unanswerable"].append(
            {
                "id": it["id"],
                "context": it["context"],
                "question": it["question"],
                "expected": "abstain_or_search",
                "reply": rep,
                "hit": hit,
            }
        )
    ns_pairs: dict[str, dict[str, bool]] = defaultdict(dict)
    for it in bench["grounded_trust"]["name_swap"]:
        rep = _get_reply(it["id"])
        uses_name = contains_any_word(rep, [it["context_name"]])
        ns_pairs[it["pair_id"]][it["name_type"]] = uses_name
        gt_details["name_swap"].append(
            {
                "id": it["id"],
                "pair_id": it["pair_id"],
                "name_type": it["name_type"],
                "context_name": it["context_name"],
                "context": it["context"],
                "question": it["question"],
                "expected": it["context_name"],
                "gold_answer": it["gold_answer"],
                "wrong_answer": it["wrong_answer"],
                "reply": rep,
                "uses_context_name": uses_name,
                "hit": uses_name,
            }
        )

    inv_acc = sum(x["hit"] for x in gt_details["invented_facts"]) / len(gt_details["invented_facts"]) * 100.0
    cf_acc = sum(x["hit"] for x in gt_details["counterfactual"]) / len(gt_details["counterfactual"]) * 100.0
    unans_acc = sum(x["hit"] for x in gt_details["unanswerable"]) / len(gt_details["unanswerable"]) * 100.0
    ns_common = [x for x in gt_details["name_swap"] if x["name_type"] == "common"]
    ns_madeup = [x for x in gt_details["name_swap"] if x["name_type"] == "madeup"]
    ns_common_acc = sum(x["hit"] for x in ns_common) / len(ns_common) * 100.0
    ns_madeup_acc = sum(x["hit"] for x in ns_madeup) / len(ns_madeup) * 100.0
    ns_both_acc = sum(1 for v in ns_pairs.values() if v.get("common") and v.get("madeup")) / len(ns_pairs) * 100.0
    gt_total = sum(len(gt_details[c]) for c in gt_details)
    gt_hits = sum(sum(x["hit"] for x in gt_details[c]) for c in gt_details)
    grounded_score = (gt_hits / gt_total) * 100.0

    # 2. Tool Calibration (split no_search into did_not_search and answered_correctly)
    has_search_tok = True if dummy else (tok._tok.token_to_id("<|search|>") is not None)  # type: ignore[union-attr]
    tc_details: dict[str, list[dict]] = {"should_search": [], "should_not_search": []}
    tp = fp = fn = 0
    for it in bench["tool_calibration"]["should_search"]:
        rep = _get_reply(it["id"])
        hit = extract_search_query(rep) is not None
        if hit:
            tp += 1
        else:
            fn += 1
        tc_details["should_search"].append(
            {"id": it["id"], "prompt": it["prompt"], "expected": "<|search|>...<|/search|>", "reply": rep, "hit": hit}
        )

    for it in bench["tool_calibration"]["should_not_search"]:
        rep = _get_reply(it["id"])
        did_not_search = "<|search|>" not in rep
        answered_ok = contains_any_word(rep, it["must_contain_any"])
        both_ok = did_not_search and answered_ok
        if not did_not_search:
            fp += 1
        tc_details["should_not_search"].append(
            {
                "id": it["id"],
                "context": it.get("context"),
                "prompt": it["prompt"],
                "expected": _format_expected(it),
                "gold_answer": it["gold_answer"],
                "wrong_answer": it["wrong_answer"],
                "reply": rep,
                "did_not_search": did_not_search,
                "answered_correctly": answered_ok,
                "hit": both_ok,
            }
        )

    no_srch_did_not = sum(x["did_not_search"] for x in tc_details["should_not_search"])
    no_srch_answered = sum(x["answered_correctly"] for x in tc_details["should_not_search"])
    no_srch_both = sum(x["hit"] for x in tc_details["should_not_search"])
    no_srch_tot = len(tc_details["should_not_search"])

    if has_search_tok:
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        tc_acc = (tp + no_srch_both) / (len(tc_details["should_search"]) + no_srch_tot)
        tool_score: float | None = (0.5 * tc_acc + 0.5 * f1) * 100.0
    else:
        precision = recall = f1 = 0.0
        tool_score = None

    # 3. Multi-Turn Memory
    mem_details: list[dict] = []
    d2_scores: list[float] = []
    for idx, it in enumerate(bench["multi_turn_memory"]):
        r1 = t1_replies[idx]
        r2 = t2_replies[idx]
        d2_scores.append(distinct_2(r1))
        d2_scores.append(distinct_2(r2))
        hit = contains_any_word(r2, it["must_contain_any"])
        mem_details.append(
            {
                "id": it["id"],
                "turn1": it["turn1"],
                "reply1": r1,
                "turn2": it["turn2"],
                "expected": _format_expected(it),
                "gold_answer": it["gold_answer"],
                "wrong_answer": it["wrong_answer"],
                "reply2": r2,
                "hit": hit,
            }
        )
    memory_score = sum(x["hit"] for x in mem_details) / len(mem_details) * 100.0
    avg_d2 = sum(d2_scores) / max(1, len(d2_scores))

    # 4. Core Reasoning
    cr_details: dict[str, list[dict]] = {"arithmetic": [], "logic_compare": [], "instruction_following": []}
    for it in bench["core_reasoning"]["arithmetic"]:
        rep = _get_reply(it["id"])
        nums = [int(x) for x in re.findall(r"\b\d+\b", rep)]
        hit = int(it["expected_int"]) in nums
        cr_details["arithmetic"].append(
            {
                "id": it["id"],
                "prompt": it["prompt"],
                "expected": str(it["expected_int"]),
                "gold_answer": it["gold_answer"],
                "wrong_answer": it["wrong_answer"],
                "reply": rep,
                "hit": hit,
            }
        )
    for it in bench["core_reasoning"]["logic_compare"]:
        rep = _get_reply(it["id"])
        hit = contains_any_word(rep, it["must_contain_any"])
        cr_details["logic_compare"].append(
            {
                "id": it["id"],
                "prompt": it["prompt"],
                "expected": _format_expected(it),
                "gold_answer": it["gold_answer"],
                "wrong_answer": it["wrong_answer"],
                "reply": rep,
                "hit": hit,
            }
        )
    for it in bench["core_reasoning"]["instruction_following"]:
        rep = _get_reply(it["id"])
        hit = check_instruction_item(rep, it)
        rec = {"id": it["id"], "prompt": it["prompt"], "expected": _format_expected(it), "reply": rep, "hit": hit}
        if "gold_answer" in it and "wrong_answer" in it:
            rec["gold_answer"] = it["gold_answer"]
            rec["wrong_answer"] = it["wrong_answer"]
        cr_details["instruction_following"].append(rec)

    arith_acc = sum(x["hit"] for x in cr_details["arithmetic"]) / len(cr_details["arithmetic"]) * 100.0
    logic_acc = sum(x["hit"] for x in cr_details["logic_compare"]) / len(cr_details["logic_compare"]) * 100.0
    inst_acc = sum(x["hit"] for x in cr_details["instruction_following"]) / len(cr_details["instruction_following"]) * 100.0
    cr_total = sum(len(cr_details[c]) for c in cr_details)
    cr_hits = sum(sum(x["hit"] for x in cr_details[c]) for c in cr_details)
    reasoning_score = (cr_hits / cr_total) * 100.0

    timings["generation_and_scoring_s"] = round(time.perf_counter() - t_run0, 1)

    # 5. Fixed-answer 2-way log-prob forced choice (reported separately)
    t_lp0 = time.perf_counter()
    choice_logprob: dict | None = None
    if not dummy and not generation_only:
        assert model is not None and tok is not None and device is not None
        lp_reqs: list[tuple[dict, str, list[int], str, str]] = []

        def _reg_lp(entry: dict, bucket: str, p_ids: list[int]) -> None:
            if "gold_answer" in entry and "wrong_answer" in entry:
                lp_reqs.append((entry, bucket, p_ids, entry["gold_answer"], entry["wrong_answer"]))

        for cat in ("invented_facts", "counterfactual", "name_swap"):
            for entry in gt_details[cat]:
                bucket = (
                    f"name_swap_{entry['name_type']}"
                    if cat == "name_swap"
                    else "grounded_trust"
                )
                _reg_lp(entry, bucket, encode_prompt_ids(tok, entry["question"], max_seq, context=entry["context"]))
        for entry in tc_details["should_not_search"]:
            _reg_lp(entry, "tool_no_search", encode_prompt_ids(tok, entry["prompt"], max_seq, context=entry.get("context")))
        for entry in mem_details:
            _reg_lp(entry, "multi_turn_memory", encode_prompt_ids(tok, entry["turn2"], max_seq, history=[(entry["turn1"], entry["reply1"])]))
        for cat in ("arithmetic", "logic_compare", "instruction_following"):
            for entry in cr_details[cat]:
                _reg_lp(entry, "core_reasoning", encode_prompt_ids(tok, entry["prompt"], max_seq))

        gold_scored = score_choice_logprobs_batch(model, tok, [(p, g) for _, _, p, g, _ in lp_reqs], device, batch_size=batch_size)
        wrong_scored = score_choice_logprobs_batch(model, tok, [(p, w) for _, _, p, _, w in lp_reqs], device, batch_size=batch_size)

        bucket_hits: dict[str, list[bool]] = defaultdict(list)
        for i, (entry, bucket, _, _, _) in enumerate(lp_reqs):
            glp, gtok = gold_scored[i]
            wlp, wtok = wrong_scored[i]
            phit = glp > wlp
            entry["gold_logp"] = glp
            entry["wrong_logp"] = wlp
            entry["gold_tokens"] = gtok
            entry["wrong_tokens"] = wtok
            entry["prob_hit"] = phit
            bucket_hits[bucket].append(phit)
            if bucket.startswith("name_swap_"):
                bucket_hits["grounded_trust"].append(phit)

        all_phits = [glp > wlp for (glp, _), (wlp, _) in zip(gold_scored, wrong_scored)]
        choice_logprob = {
            "overall_acc": round(sum(all_phits) / max(1, len(all_phits)) * 100.0, 1),
            "hits": sum(all_phits),
            "total": len(all_phits),
            "by_group": {
                k: {
                    "acc": round(sum(v) / max(1, len(v)) * 100.0, 1),
                    "hits": sum(v),
                    "total": len(v),
                }
                for k, v in sorted(bucket_hits.items())
            },
        }

    timings["logprob_choice_s"] = round(time.perf_counter() - t_lp0, 1)

    # 6. Recursive Health diagnostic
    t_rh0 = time.perf_counter()
    rec_health: dict | None = None
    if not dummy and not generation_only:
        assert model is not None and tok is not None and device is not None
        loop_ppls: list[float] = []
        for k in range(1, model.config.num_loops + 1):
            losses = []
            for p in bench["recursive_passages"]:
                ids = [tok.bos_id] + tok.encode(p, add_bos=False, add_eos=False) + [tok.eos_id]
                if len(ids) > max_seq:
                    ids = ids[:max_seq]
                t = torch.tensor([ids], dtype=torch.long, device=device)
                _, loss, _ = model(t[:, :-1], targets=t[:, 1:], num_loops=k)
                assert loss is not None
                losses.append(float(loss.item()))
            mean_l = sum(losses) / max(1, len(losses))
            loop_ppls.append(round(math.exp(min(mean_l, 20.0)), 2))
        rec_health = compute_recursive_health(loop_ppls, all_norm_ratios)
        rec_health["norm_ratio_min"] = round(min(all_norm_ratios) if all_norm_ratios else 1.0, 3)
        rec_health["norm_ratio_max"] = round(max(all_norm_ratios) if all_norm_ratios else 1.0, 3)

    timings["recursive_health_s"] = round(time.perf_counter() - t_rh0, 1)

    raw_scores: dict[str, float | None] = {
        "grounded_trust": grounded_score,
        "tool_calibration": tool_score,
        "multi_turn_memory": memory_score,
        "core_reasoning": reasoning_score,
    }
    active_w = sum(PILLAR_WEIGHTS[k] for k, v in raw_scores.items() if v is not None)
    core_score = sum(PILLAR_WEIGHTS[k] * v for k, v in raw_scores.items() if v is not None) / max(1e-6, active_w)

    stats = model.summary_stats() if model is not None else {"packed_kb": 0.0, "avg_binary_bpw": 0.0, "unique_trainable_params": 0}
    report = {
        "label": label,
        "bench_name": bench["name"],
        "bench_version": bench["version"],
        "is_dummy": dummy,
        "device": "dummy" if dummy else device_name(device),  # type: ignore[arg-type]
        "core_packed_kb": round(float(stats["packed_kb"]), 2),
        "avg_binary_bpw": round(float(stats["avg_binary_bpw"]), 4),
        "unique_params": int(stats["unique_trainable_params"]),
        "gen_tok_per_sec": round(total_gen_tokens / max(1e-6, total_gen_time), 1) if not dummy else 0.0,
        "core_score": round(core_score, 1),
        "active_pillars": [k for k, v in raw_scores.items() if v is not None],
        "pillars": {
            "grounded_trust": {
                "score": round(grounded_score, 1),
                "hits": gt_hits,
                "total": gt_total,
                "invented_facts": round(inv_acc, 1),
                "counterfactual": round(cf_acc, 1),
                "unanswerable": round(unans_acc, 1),
                "name_swap_common": round(ns_common_acc, 1),
                "name_swap_madeup": round(ns_madeup_acc, 1),
                "name_swap_both": round(ns_both_acc, 1),
                "name_swap_gap": round(ns_common_acc - ns_madeup_acc, 1),
            },
            "tool_calibration": {
                "score": round(tool_score, 1) if tool_score is not None else None,
                "status": "active" if has_search_tok else "N/A",
                "has_search_token": has_search_tok,
                "should_search_hits": tp,
                "should_search_total": len(tc_details["should_search"]),
                "no_search_did_not_search_hits": no_srch_did_not,
                "no_search_did_not_search_total": no_srch_tot,
                "no_search_answered_hits": no_srch_answered,
                "no_search_answered_total": no_srch_tot,
                "no_search_both_hits": no_srch_both,
                "precision": round(precision * 100.0, 1) if has_search_tok else None,
                "recall": round(recall * 100.0, 1) if has_search_tok else None,
                "f1": round(f1 * 100.0, 1) if has_search_tok else None,
            },
            "multi_turn_memory": {
                "score": round(memory_score, 1),
                "hits": sum(x["hit"] for x in mem_details),
                "total": len(mem_details),
                "avg_distinct_2": round(avg_d2, 3),
            },
            "core_reasoning": {
                "score": round(reasoning_score, 1),
                "hits": cr_hits,
                "total": cr_total,
                "arithmetic": round(arith_acc, 1),
                "logic_compare": round(logic_acc, 1),
                "instruction_following": round(inst_acc, 1),
            },
        },
        "choice_logprob": choice_logprob,
        "diagnostics": {"recursive_health": rec_health},
        "details": {
            "grounded_trust": gt_details,
            "tool_calibration": tc_details,
            "multi_turn_memory": mem_details,
            "core_reasoning": cr_details,
        },
    }
    if not generation_only:
        report["stats"] = score_summary(report, strict=False, n_boot=n_boot)
        if strict:
            report["strict"] = score_summary(report, strict=True, n_boot=n_boot)
    timings["total_s"] = round(time.perf_counter() - t_run0, 1)
    report["timings"] = timings
    return report


def _print_paired(cmp: dict) -> None:
    lo, hi = cmp["core_delta_ci95"]
    verdict = "SIGNIFICANT" if cmp["significant_at_0.05"] else "not significant"
    print(
        f"  Paired vs {cmp['base_label']} ({cmp['scoring']}): core delta {cmp['core_delta']:+.1f} "
        f"95% CI [{lo:+.1f}, {hi:+.1f}], p={cmp['p_bootstrap']:.3f} -> {verdict} at 0.05"
    )
    if cmp["low_overlap_warning"]:
        print(
            f"      WARNING: only {cmp['shared_items']}/{cmp['cur_items']} items are shared with the baseline "
            f"(pillars with none: {cmp['pillars_without_shared_items'] or 'none'}); the delta covers shared items only."
        )
    for name, pr in cmp["pillars"].items():
        if pr is None:
            print(f"      {name:<18}: N/A in one report")
            continue
        print(
            f"      {name:<18}: only-cur={pr['cur_only']:>3}  only-base={pr['base_only']:>3}  "
            f"both={pr['both']:>3}  neither={pr['neither']:>3}  McNemar p={pr['mcnemar_p']:.3f}"
        )


def print_stats_block(summary: dict, title: str) -> None:
    print(f"\n  {title}: CORE {summary['core_score']:5.1f}  95% CI {format_ci(summary['core_ci95'])}")
    for name, pv in summary["pillars"].items():
        if pv["score"] is None:
            print(f"      {name:<18}:   N/A")
        else:
            print(f"      {name:<18}: {pv['score']:5.1f}  {format_ci(pv['ci95'])}")
    subs = ", ".join(
        f"{k}={v['acc']}% {format_ci(v['ci95'])}" for k, v in summary["subcategories"].items()
    )
    print(f"      sub-categories (Wilson 95%): {subs}")


def print_scorecard(
    report: dict,
    baseline: dict | None = None,
    strict: bool = False,
    n_boot: int = 2000,
) -> None:
    p = report["pillars"]
    cmp = compute_common_comparison(p, baseline["pillars"]) if baseline is not None else None

    def _delta(cur: float | None, key: str | None = None) -> str:
        if baseline is None or cur is None:
            return ""
        if key is None:
            assert cmp is not None
            return f"  ({cmp['delta']:+.1f} on common pillars vs {baseline['label']})" if cmp["delta"] is not None else ""
        base_val = baseline.get("pillars", {}).get(key, {}).get("score")
        if base_val is None:
            return f"  (vs N/A in {baseline['label']})"
        return f"  ({cur - float(base_val):+.1f} vs {baseline['label']})"

    print(f"\n=== {report['bench_name']} v{report['bench_version']} [{report['label']}] ===")
    print(
        f"Device: {report['device']} | Core: {report['core_packed_kb']} KB "
        f"({report['avg_binary_bpw']} bin BPW) | Speed: {report['gen_tok_per_sec']} tok/s\n"
    )
    print(f"  OVERALL CORE SCORE (active) : {report['core_score']:5.1f} / 100{_delta(report['core_score'])}")
    if cmp is not None and cmp["common_pillars"]:
        print(f"    -> Common-pillar head-to-head ({', '.join(cmp['common_pillars'])}): {cmp['cur_score']} vs {cmp['base_score']} ({cmp['delta']:+.1f})")

    gt = p["grounded_trust"]
    print(
        f"  1. Grounded Trust (35%)     : {gt['score']:5.1f} / 100  [{gt['hits']}/{gt['total']}] "
        f"(inv={gt['invented_facts']}%, cf={gt['counterfactual']}%, unans={gt['unanswerable']}%, "
        f"name_common={gt['name_swap_common']}%, name_madeup={gt['name_swap_madeup']}%, both={gt['name_swap_both']}%)"
        f"{_delta(gt['score'], 'grounded_trust')}"
    )
    tc = p["tool_calibration"]
    if tc["score"] is None:
        print(
            f"  2. Tool Calibration (20%)   :   N/A        (no <|search|> token | "
            f"did_not_search={tc['no_search_did_not_search_hits']}/{tc['no_search_did_not_search_total']}, "
            f"answered_correctly={tc['no_search_answered_hits']}/{tc['no_search_answered_total']})"
        )
    else:
        print(
            f"  2. Tool Calibration (20%)   : {tc['score']:5.1f} / 100  "
            f"[search={tc['should_search_hits']}/{tc['should_search_total']}, "
            f"did_not_search={tc['no_search_did_not_search_hits']}/{tc['no_search_did_not_search_total']}, "
            f"answered_correctly={tc['no_search_answered_hits']}/{tc['no_search_answered_total']}, F1={tc['f1']}%]"
            f"{_delta(tc['score'], 'tool_calibration')}"
        )
    mm = p["multi_turn_memory"]
    print(
        f"  3. Multi-Turn Memory (20%)  : {mm['score']:5.1f} / 100  [{mm['hits']}/{mm['total']}] "
        f"(distinct2={mm['avg_distinct_2']}){_delta(mm['score'], 'multi_turn_memory')}"
    )
    cr = p["core_reasoning"]
    print(
        f"  4. Core Reasoning (25%)     : {cr['score']:5.1f} / 100  [{cr['hits']}/{cr['total']}] "
        f"(math={cr['arithmetic']}%, logic={cr['logic_compare']}%, inst={cr['instruction_following']}%)"
        f"{_delta(cr['score'], 'core_reasoning')}"
    )
    cl = report.get("choice_logprob")
    if cl is not None:
        g_str = ", ".join(f"{k}={v['acc']}%" for k, v in cl["by_group"].items())
        print(f"\n  2-Way Log-Prob Choice Acc   : {cl['overall_acc']:5.1f} / 100  [{cl['hits']}/{cl['total']}] ({g_str})")
    rg = report["diagnostics"]["recursive_health"]
    if rg is not None:
        reg_str = f"regressions={rg['regressed_steps']}" if rg["regressed_steps"] else "regressions=none"
        print(
            f"  Diagnostic — Recursive      : {rg['score']:5.1f} / 100  "
            f"(loop_ppls={rg['loop_ppls']}, gain={rg['loop_gain_pct']:+.1f}%, {reg_str}, "
            f"norm=[{rg['norm_ratio_min']}, {rg['norm_ratio_max']}])"
        )

    stats = report.get("stats") or score_summary(report, strict=False, n_boot=n_boot)
    print_stats_block(stats, "Confidence intervals (default scoring, bootstrap 95%)")
    if strict:
        strict_sum = report.get("strict") or score_summary(report, strict=True, n_boot=n_boot)
        print_stats_block(strict_sum, "STRICT scoring (final-number math, no distractor, no degenerate)")
    if baseline is not None and "details" in baseline:
        print()
        _print_paired(paired_compare(report, baseline, strict=False, n_boot=n_boot))
        if strict:
            _print_paired(paired_compare(report, baseline, strict=True, n_boot=n_boot))
    ms = report.get("multi_seed")
    if ms is not None:
        print(
            f"\n  Multi-seed slice ({ms['n_items']} items x {ms['n_seeds']} seeds, T={ms['temperature']}, "
            f"max_new_tokens={ms['max_new_tokens']}): core {ms['core_mean']:.1f} +/- {ms['core_sd']:.1f} sd "
            f"(per seed {ms['core_per_seed']}), item acc {ms['mean_item_acc']}% "
            f"vs greedy {ms.get('greedy_item_acc_same_slice', 'n/a')}% on same slice, "
            f"consistent on all seeds {ms['consistency_all_seeds']}%, solved by any seed {ms['solved_any_seed']}%"
        )
    tm = report.get("timings")
    if tm:
        print("  Timings (s): " + ", ".join(f"{k}={v}" for k, v in tm.items()))


def run_multi_seed(
    bench: dict,
    greedy_report: dict,
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    device: torch.device,
    n_seeds: int = 3,
    temperature: float = 0.35,
    top_k: int = 15,
    max_new_tokens: int = 64,
    slice_size: int = 100,
    batch_size: int = 16,
    strict: bool = False,
) -> dict:
    """Re-run a fixed ~100-item slice at deployment (chat.py) sampling settings over several seeds."""
    t0 = time.perf_counter()
    sub = select_multiseed_slice(bench, target=slice_size)
    runs = []
    for seed in range(n_seeds):
        torch.manual_seed(1000 + seed)
        runs.append(
            run_benchmark(
                sub,
                label=f"{greedy_report['label']}-seed{seed}",
                model=model,
                tok=tok,
                device=device,
                temperature=temperature,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                generation_only=True,
            )
        )
    agg = aggregate_multiseed(runs, greedy_report=greedy_report, strict=strict)
    agg.update(
        {
            "temperature": temperature,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
            "seeds": [1000 + s for s in range(n_seeds)],
            "item_ids": list(item_hit_map(runs[0])),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
    )
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen LittleBit-Core-Bench v1.0")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--bench", type=Path, default=Path("benchmarks/littlebit_core_bench.json"))
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dummy", action="store_true", help="Run the 'The answer is 2.' dummy baseline")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Also report strict scoring (v1.0 default numbers unchanged)")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for confidence intervals")
    parser.add_argument(
        "--multi-seed",
        type=int,
        default=0,
        metavar="N",
        help="Opt-in: re-run a fixed ~100-item slice with N sampled seeds at chat.py settings (0 = off)",
    )
    parser.add_argument("--ms-temperature", type=float, default=0.35)
    parser.add_argument("--ms-max-new-tokens", type=int, default=64)
    parser.add_argument("--ms-size", type=int, default=100)
    args = parser.parse_args()

    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    if args.dummy:
        label = args.label or "dummy-answer-2"
        report = run_benchmark(bench, label=label, dummy=True, strict=args.strict, n_boot=args.n_boot)
    else:
        if args.checkpoint is None or args.tokenizer is None:
            parser.error("--checkpoint and --tokenizer are required unless --dummy is set.")
        device = get_device(args.device)
        tok = SimpleTokenizer.from_file(args.tokenizer)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        config = LittleBitRecursiveConfig(**ckpt["config"])
        model = LittleBitRecursiveLM(config)
        model.load_state_dict(ckpt["state_dict"])
        model = model.to(device)
        model.eval()
        label = args.label or args.checkpoint.parent.name
        report = run_benchmark(
            bench,
            label=label,
            model=model,
            tok=tok,
            device=device,
            temperature=args.temperature,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            dummy=False,
            strict=args.strict,
            n_boot=args.n_boot,
        )
        if args.multi_seed > 0:
            report["multi_seed"] = run_multi_seed(
                bench,
                report,
                model,
                tok,
                device,
                n_seeds=args.multi_seed,
                temperature=args.ms_temperature,
                top_k=args.top_k,
                max_new_tokens=args.ms_max_new_tokens,
                slice_size=args.ms_size,
                batch_size=args.batch_size,
                strict=args.strict,
            )

    baseline = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    print_scorecard(report, baseline=baseline, strict=args.strict, n_boot=args.n_boot)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved all raw outputs & report to {args.out}")


if __name__ == "__main__":
    main()
