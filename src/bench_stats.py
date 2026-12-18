"""Statistics and strict re-scoring for LittleBit-Core-Bench reports.

Everything here works on a saved report's per-item ``details`` (no model, no torch), so old result JSONs can be
re-scored. Default v1.0 hit rules are never changed: strict scores and confidence intervals are added next to them.
"""

from __future__ import annotations

import math
import random
import re
from typing import Iterable

PILLAR_WEIGHTS: dict[str, float] = {
    "grounded_trust": 0.35,
    "tool_calibration": 0.20,
    "multi_turn_memory": 0.20,
    "core_reasoning": 0.25,
}

Z95 = 1.959964

# ---------------------------------------------------------------------------
# Basic statistics
# ---------------------------------------------------------------------------


def wilson_ci(hits: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a proportion, returned in percent."""
    if n <= 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (round(max(0.0, centre - half) * 100.0, 1), round(min(1.0, centre + half) * 100.0, 1))


def mcnemar_exact_p(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on discordant pairs)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 4)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


# ---------------------------------------------------------------------------
# Strict scoring rules
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str | None) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def distinct_2(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 1.0 if words else 0.0
    bigrams = list(zip(words[:-1], words[1:]))
    return len(set(bigrams)) / len(bigrams)


def is_degenerate(reply: str | None) -> bool:
    """Empty replies and heavy repetition loops fail regardless of keywords."""
    text = (reply or "").strip()
    if not _words(text):
        return True
    return len(text.split()) >= 8 and distinct_2(text) < 0.5


# A minus sign only counts when it is not glued to a preceding digit/word ("30-18" -> 18, "-4" -> -4);
# decimals are kept whole ("12.5" -> 12.5, not 5); "v2"-style tokens are ignored.
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def final_number(reply: str | None) -> float | None:
    """Last number in the reply (``1,200`` -> 1200). Echoed operands earlier in the reply do not count."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply or "")
    nums = _NUMBER_RE.findall(text)
    return float(nums[-1]) if nums else None


# Function words never count as "the distractor's words" (e.g. wrong " In trees." vs gold " Underwater.").
_STOPWORDS = frozenset(
    "a an the in on at of to for by with from into onto and or but is are was were be been it its "
    "he she they them his her their this that these those there here as so not no yes".split()
)


def _content_words(text: str | None) -> set[str]:
    return {w for w in _words(text) if w not in _STOPWORDS and (len(w) > 2 or w.isdigit())}


def introduces_wrong_answer(reply: str | None, gold: str | None, wrong: str | None, *given: str | None) -> bool:
    """True if the reply contains a content word that is distinctive to the wrong answer and was not in the prompt.

    Distinctive = in ``wrong`` but not in ``gold``, ignoring function words and 1–2 letter words (numbers always
    count). Words already present in the context/question/earlier turns are allowed, so faithful restatements like
    "50 degrees instead of 100" (where the context says 100) still pass, while hedges that bring in the distractor
    ("Velmora or Solmara") fail.
    """
    if not wrong:
        return False
    distinct = _content_words(wrong) - set(_words(gold))
    for text in given:
        distinct -= set(_words(text))
    if not distinct:
        return False
    reply_words = set(_words(reply))
    return bool(distinct & reply_words)


def strict_hit(kind: str, rec: dict) -> bool:
    """Strict hit for one detail record. ``kind`` is the bench category name."""
    if kind == "should_search":
        return bool(rec["hit"])

    reply = rec.get("reply2") if kind == "multi_turn_memory" else rec.get("reply")
    if is_degenerate(reply):
        return False

    if kind == "arithmetic":
        try:
            expected = float(rec["expected"])
        except (KeyError, ValueError):
            return bool(rec["hit"])
        return final_number(reply) == expected

    gold = rec.get("gold_answer")
    wrong = rec.get("wrong_answer")

    if kind in ("invented_facts", "counterfactual", "name_swap"):
        return bool(rec["hit"]) and not introduces_wrong_answer(
            reply, gold, wrong, rec.get("context"), rec.get("question")
        )
    if kind == "should_not_search":
        answered = bool(rec.get("answered_correctly", rec["hit"])) and not introduces_wrong_answer(
            reply, gold, wrong, rec.get("context"), rec.get("prompt")
        )
        return bool(rec.get("did_not_search", True)) and answered
    if kind == "multi_turn_memory":
        return bool(rec["hit"]) and not introduces_wrong_answer(
            reply, gold, wrong, rec.get("turn1"), rec.get("turn2")
        )
    if kind == "logic_compare":
        return bool(rec["hit"]) and not introduces_wrong_answer(reply, gold, wrong, rec.get("prompt"))
    # unanswerable, instruction_following: default rule + degenerate check
    return bool(rec["hit"])


# ---------------------------------------------------------------------------
# Item extraction and pillar scoring
# ---------------------------------------------------------------------------

GROUNDED_CATS = ("invented_facts", "counterfactual", "unanswerable", "name_swap")
REASONING_CATS = ("arithmetic", "logic_compare", "instruction_following")


def extract_items(report: dict, strict: bool = False) -> dict[str, list[dict]]:
    """Flatten a report's details into per-pillar item lists: {id, kind, hit[, searched, did_not_search]}."""
    d = report["details"]

    def _hit(kind: str, rec: dict) -> bool:
        return strict_hit(kind, rec) if strict else bool(rec["hit"])

    grounded = [
        {"id": r["id"], "kind": cat, "hit": _hit(cat, r)}
        for cat in GROUNDED_CATS
        for r in d["grounded_trust"].get(cat, [])
    ]
    tool_ss = [
        {"id": r["id"], "kind": "should_search", "hit": _hit("should_search", r)}
        for r in d["tool_calibration"].get("should_search", [])
    ]
    tool_ns = [
        {
            "id": r["id"],
            "kind": "should_not_search",
            "hit": _hit("should_not_search", r),
            "did_not_search": bool(r.get("did_not_search", True)),
        }
        for r in d["tool_calibration"].get("should_not_search", [])
    ]
    memory = [{"id": r["id"], "kind": "multi_turn_memory", "hit": _hit("multi_turn_memory", r)} for r in d["multi_turn_memory"]]
    reasoning = [
        {"id": r["id"], "kind": cat, "hit": _hit(cat, r)}
        for cat in REASONING_CATS
        for r in d["core_reasoning"].get(cat, [])
    ]
    return {
        "grounded_trust": grounded,
        "tool_should_search": tool_ss,
        "tool_should_not_search": tool_ns,
        "multi_turn_memory": memory,
        "core_reasoning": reasoning,
    }


def tool_active(report: dict) -> bool:
    return report["pillars"]["tool_calibration"].get("score") is not None


def _mean_pct(items: list[dict]) -> float:
    return sum(1 for x in items if x["hit"]) / max(1, len(items)) * 100.0


def tool_score(ss: list[dict], ns: list[dict]) -> float:
    """Same formula as v1.0: 0.5 * accuracy + 0.5 * search-trigger F1."""
    tp = sum(1 for x in ss if x["hit"])
    fn = len(ss) - tp
    fp = sum(1 for x in ns if not x["did_not_search"])
    both = sum(1 for x in ns if x["hit"])
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = (tp + both) / max(1, len(ss) + len(ns))
    return (0.5 * acc + 0.5 * f1) * 100.0


def pillar_scores(items: dict[str, list[dict]], with_tool: bool) -> dict[str, float | None]:
    return {
        "grounded_trust": _mean_pct(items["grounded_trust"]),
        "tool_calibration": tool_score(items["tool_should_search"], items["tool_should_not_search"]) if with_tool else None,
        "multi_turn_memory": _mean_pct(items["multi_turn_memory"]),
        "core_reasoning": _mean_pct(items["core_reasoning"]),
    }


def core_from_pillars(scores: dict[str, float | None], weights: dict[str, float] | None = None) -> float:
    w = weights or PILLAR_WEIGHTS
    active = [k for k, v in scores.items() if v is not None and k in w]
    w_sum = sum(w[k] for k in active)
    return sum(w[k] * float(scores[k]) for k in active) / max(1e-9, w_sum)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

_RESAMPLE_KEYS = ("grounded_trust", "tool_should_search", "tool_should_not_search", "multi_turn_memory", "core_reasoning")


def _resample(items: dict[str, list[dict]], rng: random.Random) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for k in _RESAMPLE_KEYS:
        lst = items[k]
        out[k] = [lst[rng.randrange(len(lst))] for _ in range(len(lst))] if lst else []
    return out


def bootstrap_scores(
    items: dict[str, list[dict]], with_tool: bool, n_boot: int = 2000, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """95% percentile bootstrap CIs for every pillar and the weighted core score (items resampled per pillar)."""
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {k: [] for k in (*PILLAR_WEIGHTS, "core_score")}
    for _ in range(n_boot):
        s = pillar_scores(_resample(items, rng), with_tool)
        for k, v in s.items():
            if v is not None:
                samples[k].append(v)
        samples["core_score"].append(core_from_pillars(s))
    out: dict[str, tuple[float, float]] = {}
    for k, vals in samples.items():
        if vals:
            vals.sort()
            out[k] = (round(_percentile(vals, 0.025), 1), round(_percentile(vals, 0.975), 1))
    return out


def score_summary(report: dict, strict: bool = False, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pillar scores + core score with 95% CIs (bootstrap for pillars/core, Wilson for sub-categories)."""
    with_tool = tool_active(report)
    items = extract_items(report, strict=strict)
    scores = pillar_scores(items, with_tool)
    core = core_from_pillars(scores)
    cis = bootstrap_scores(items, with_tool, n_boot=n_boot, seed=seed)

    sub: dict[str, dict] = {}
    for key in ("grounded_trust", "multi_turn_memory", "core_reasoning"):
        by_kind: dict[str, list[bool]] = {}
        for x in items[key]:
            by_kind.setdefault(x["kind"], []).append(x["hit"])
        for kind, hits in by_kind.items():
            h = sum(hits)
            sub[kind] = {"acc": round(h / len(hits) * 100.0, 1), "hits": h, "total": len(hits), "ci95": wilson_ci(h, len(hits))}
    ss = items["tool_should_search"]
    ns = items["tool_should_not_search"]
    if ss:
        h = sum(x["hit"] for x in ss)
        sub["should_search"] = {"acc": round(h / len(ss) * 100.0, 1), "hits": h, "total": len(ss), "ci95": wilson_ci(h, len(ss))}
    if ns:
        h = sum(x["hit"] for x in ns)
        sub["should_not_search"] = {"acc": round(h / len(ns) * 100.0, 1), "hits": h, "total": len(ns), "ci95": wilson_ci(h, len(ns))}

    return {
        "scoring": "strict" if strict else "default",
        "core_score": round(core, 1),
        "core_ci95": cis.get("core_score"),
        "pillars": {
            k: ({"score": round(v, 1), "ci95": cis.get(k)} if v is not None else {"score": None, "ci95": None})
            for k, v in scores.items()
        },
        "subcategories": sub,
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# Paired comparison of two reports on the same items
# ---------------------------------------------------------------------------


def _align(a: dict[str, list[dict]], b: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    out_a: dict[str, list[dict]] = {}
    out_b: dict[str, list[dict]] = {}
    for k in _RESAMPLE_KEYS:
        bmap = {x["id"]: x for x in b[k]}
        ids = [x["id"] for x in a[k] if x["id"] in bmap]
        amap = {x["id"]: x for x in a[k]}
        out_a[k] = [amap[i] for i in ids]
        out_b[k] = [bmap[i] for i in ids]
    return out_a, out_b


def paired_compare(
    cur: dict, base: dict, strict: bool = False, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Paired comparison on shared items: per-pillar win/loss + McNemar p, and a paired bootstrap on the core delta.

    Only pillars active in BOTH reports enter the core delta (N/A is never counted as 0).
    """
    with_tool = tool_active(cur) and tool_active(base)
    a, b = _align(extract_items(cur, strict=strict), extract_items(base, strict=strict))

    pillars: dict[str, dict] = {}
    groups = {
        "grounded_trust": ["grounded_trust"],
        "tool_calibration": ["tool_should_search", "tool_should_not_search"],
        "multi_turn_memory": ["multi_turn_memory"],
        "core_reasoning": ["core_reasoning"],
    }
    for pillar, keys in groups.items():
        if pillar == "tool_calibration" and not with_tool:
            pillars[pillar] = None  # type: ignore[assignment]
            continue
        a_only = b_only = both = neither = 0
        for k in keys:
            for xa, xb in zip(a[k], b[k]):
                if xa["hit"] and not xb["hit"]:
                    a_only += 1
                elif xb["hit"] and not xa["hit"]:
                    b_only += 1
                elif xa["hit"]:
                    both += 1
                else:
                    neither += 1
        pillars[pillar] = {
            "cur_only": a_only,
            "base_only": b_only,
            "both": both,
            "neither": neither,
            "mcnemar_p": mcnemar_exact_p(a_only, b_only),
        }

    weights = dict(PILLAR_WEIGHTS)
    if not with_tool:
        weights.pop("tool_calibration")
    # A pillar with no shared items (e.g. comparing against a different bench version) is N/A, never 0.
    empty: list[str] = []
    for pillar, keys in groups.items():
        if pillar not in weights:
            continue
        if any(len(a[k]) == 0 for k in keys):
            weights.pop(pillar)
            pillars[pillar] = None  # type: ignore[assignment]
            empty.append(pillar)
    if not weights:
        raise ValueError(
            f"No shared items between '{cur.get('label')}' and '{base.get('label')}': cannot compare "
            "(different benchmark versions?)"
        )
    shared = sum(len(a[k]) for k in _RESAMPLE_KEYS)
    cur_total = sum(len(v) for v in extract_items(cur, strict=strict).values())
    sa = pillar_scores(a, with_tool)
    sb = pillar_scores(b, with_tool)
    delta = core_from_pillars(sa, weights) - core_from_pillars(sb, weights)

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        ra: dict[str, list[dict]] = {}
        rb: dict[str, list[dict]] = {}
        for k in _RESAMPLE_KEYS:
            n = len(a[k])
            idx = [rng.randrange(n) for _ in range(n)] if n else []
            ra[k] = [a[k][i] for i in idx]
            rb[k] = [b[k][i] for i in idx]
        deltas.append(core_from_pillars(pillar_scores(ra, with_tool), weights) - core_from_pillars(pillar_scores(rb, with_tool), weights))
    deltas.sort()
    lo, hi = _percentile(deltas, 0.025), _percentile(deltas, 0.975)
    frac_le0 = sum(1 for x in deltas if x <= 0) / max(1, len(deltas))
    frac_ge0 = sum(1 for x in deltas if x >= 0) / max(1, len(deltas))
    p_boot = min(1.0, 2.0 * min(frac_le0, frac_ge0))

    return {
        "scoring": "strict" if strict else "default",
        "cur_label": cur.get("label"),
        "base_label": base.get("label"),
        "common_pillars": list(weights),
        "pillars_without_shared_items": empty,
        "shared_items": shared,
        "cur_items": cur_total,
        "low_overlap_warning": shared < 0.9 * cur_total,
        "core_delta": round(delta, 1),
        "core_delta_ci95": (round(lo, 1), round(hi, 1)),
        "p_bootstrap": round(p_boot, 4),
        "significant_at_0.05": bool(lo > 0 or hi < 0),
        "pillars": pillars,
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# Multi-seed slice selection and aggregation
# ---------------------------------------------------------------------------

def _even_pick(lst: list, k: int) -> list:
    n = len(lst)
    k = max(0, min(n, k))
    return [lst[int((i + 0.5) * n / k)] for i in range(k)] if k else []


def select_multiseed_slice(bench: dict, target: int = 100, min_per_cat: int = 2) -> dict:
    """Fixed, deterministic, stratified ~``target``-item sub-bench (same schema; name-swap pairs kept together)."""
    total = (
        sum(len(v) for v in bench["grounded_trust"].values())
        + sum(len(v) for v in bench["tool_calibration"].values())
        + len(bench["multi_turn_memory"])
        + sum(len(v) for v in bench["core_reasoning"].values())
    )
    frac = target / max(1, total)

    def _k(n: int) -> int:
        return max(min_per_cat, int(round(n * frac)))

    gt: dict[str, list[dict]] = {}
    for cat, lst in bench["grounded_trust"].items():
        if cat == "name_swap":
            pair_ids: list[str] = []
            for it in lst:
                if it["pair_id"] not in pair_ids:
                    pair_ids.append(it["pair_id"])
            keep = set(_even_pick(pair_ids, max(1, _k(len(lst)) // 2)))
            gt[cat] = [it for it in lst if it["pair_id"] in keep]
        else:
            gt[cat] = _even_pick(lst, _k(len(lst)))
    return {
        "name": bench["name"],
        "version": bench["version"],
        "description": f"Multi-seed slice (~{target} items) of {bench['name']} v{bench['version']}",
        "grounded_trust": gt,
        "tool_calibration": {cat: _even_pick(lst, _k(len(lst))) for cat, lst in bench["tool_calibration"].items()},
        "multi_turn_memory": _even_pick(bench["multi_turn_memory"], _k(len(bench["multi_turn_memory"]))),
        "core_reasoning": {cat: _even_pick(lst, _k(len(lst))) for cat, lst in bench["core_reasoning"].items()},
        "recursive_passages": [],
    }


def item_hit_map(report: dict, strict: bool = False) -> dict[str, bool]:
    items = extract_items(report, strict=strict)
    return {x["id"]: bool(x["hit"]) for k in _RESAMPLE_KEYS for x in items[k]}


def aggregate_multiseed(
    seed_reports: list[dict], greedy_report: dict | None = None, strict: bool = False
) -> dict:
    """Mean score across seeds and per-item consistency (correct on every seed)."""
    with_tool = all(tool_active(r) for r in seed_reports)
    per_seed = []
    for r in seed_reports:
        s = pillar_scores(extract_items(r, strict=strict), with_tool)
        per_seed.append({"pillars": s, "core": core_from_pillars(s)})
    maps = [item_hit_map(r, strict=strict) for r in seed_reports]
    ids = list(maps[0])
    all_ok = sum(1 for i in ids if all(m.get(i, False) for m in maps))
    any_ok = sum(1 for i in ids if any(m.get(i, False) for m in maps))
    mean_acc = sum(sum(m[i] for i in ids) / max(1, len(ids)) for m in maps) / max(1, len(maps)) * 100.0
    cores = [x["core"] for x in per_seed]
    mean_core = sum(cores) / len(cores)
    sd_core = math.sqrt(sum((c - mean_core) ** 2 for c in cores) / max(1, len(cores) - 1)) if len(cores) > 1 else 0.0

    out = {
        "scoring": "strict" if strict else "default",
        "n_seeds": len(seed_reports),
        "n_items": len(ids),
        "mean_item_acc": round(mean_acc, 1),
        "consistency_all_seeds": round(all_ok / max(1, len(ids)) * 100.0, 1),
        "solved_any_seed": round(any_ok / max(1, len(ids)) * 100.0, 1),
        "core_mean": round(mean_core, 1),
        "core_sd": round(sd_core, 1),
        "core_per_seed": [round(c, 1) for c in cores],
        "pillars_mean": {
            k: (round(sum(x["pillars"][k] for x in per_seed) / len(per_seed), 1) if per_seed[0]["pillars"][k] is not None else None)
            for k in PILLAR_WEIGHTS
        },
    }
    if greedy_report is not None:
        gmap = item_hit_map(greedy_report, strict=strict)
        shared = [i for i in ids if i in gmap]
        out["greedy_item_acc_same_slice"] = round(sum(gmap[i] for i in shared) / max(1, len(shared)) * 100.0, 1)
    return out


def format_ci(ci: Iterable[float] | None) -> str:
    if ci is None:
        return ""
    lo, hi = list(ci)
    return f"[{lo:.1f}, {hi:.1f}]"
