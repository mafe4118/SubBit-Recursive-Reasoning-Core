"""Held-out generalization evaluation suite (unseen chat + unseen arithmetic)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.device import device_name, get_device
from src.model import LittleBitRecursiveConfig, LittleBitRecursiveLM
from src.tokenizer import SimpleTokenizer

HELD_OUT_CHAT_PROMPTS: list[str] = [
    "Good afternoon, how is it going?",
    "Describe yourself in one short sentence.",
    "What can I do on a rainy day?",
    "Why is it good to drink water?",
    "Tell me something nice about dogs.",
    "I feel a bit stressed today, any advice?",
    "What makes a good friend?",
    "Can you greet me politely?",
]

# Strictly excluded from v5 training: all pairs where (a + b) % 5 == 0
HELD_OUT_MATH_PROMPTS: list[tuple[str, int]] = [
    ("what is 2+3", 5),
    ("what is 4+6", 10),
    ("what is 7+8", 15),
    ("what is 6+9", 15),
    ("what is 12+8", 20),
    ("what is 11+14", 25),
    ("what is 13+7", 20),
    ("what is 9+6", 15),
    ("what is 17+13", 30),
    ("what is 8+12", 20),
]

HELD_OUT_CONCEPT_PROMPTS: list[tuple[str, list[str]]] = [
    ("What is a game?", ["play", "fun", "rule", "rules", "sport", "win", "player", "players", "activity"]),
    ("What is a computer?", ["machine", "electronic", "data", "program", "programs", "device", "calculate", "information"]),
    ("What is music?", ["sound", "sounds", "song", "songs", "instrument", "instruments", "melody", "rhythm", "art", "sing"]),
    ("What is a library?", ["book", "books", "read", "building", "borrow", "collection", "study"]),
    ("What is gravity?", ["force", "pull", "pulls", "earth", "mass", "fall", "planet", "object", "objects"]),
    ("What is a volcano?", ["mountain", "lava", "erupt", "erupts", "magma", "earth", "hot", "rock"]),
    ("What is photosynthesis?", ["plant", "plants", "sun", "sunlight", "light", "energy", "food", "green", "leaf", "leaves"]),
    ("What is a river?", ["water", "flow", "flows", "stream", "land", "sea", "ocean", "fresh"]),
]

HELD_OUT_GROUNDED_PROMPTS: list[tuple[str, str, list[str]]] = [
    (
        "A video game is an electronic game that players interact with on a screen using a controller, keyboard, or mouse.",
        "What is a video game?",
        ["electronic", "game", "screen", "controller", "keyboard", "mouse", "players"],
    ),
    (
        "The United States of America is a country in North America made up of fifty states, with Washington, D.C. as its capital.",
        "What is the United States of America?",
        ["country", "north", "america", "fifty", "states", "washington", "capital"],
    ),
    (
        "Artificial intelligence is the ability of computer systems to perform tasks that usually require human intelligence, such as learning and problem solving.",
        "What is artificial intelligence?",
        ["computer", "systems", "tasks", "human", "intelligence", "learning", "problem"],
    ),
    (
        "A library is a building or room containing collections of books and media for people to read or borrow.",
        "What is a library?",
        ["building", "room", "books", "media", "read", "borrow", "collections"],
    ),
    (
        "A volcano is an opening in the Earth's crust through which hot magma, ash, and gases erupt onto the surface.",
        "What is a volcano?",
        ["opening", "earth", "crust", "magma", "ash", "gases", "erupt", "surface"],
    ),
    (
        "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to make food and oxygen.",
        "What is photosynthesis?",
        ["process", "green", "plants", "sunlight", "water", "food", "oxygen"],
    ),
]

HELD_OUT_TOOL_PROMPTS: list[str] = [
    "Who won the Nobel Peace Prize in 2023?",
    "What is the current population of Canada?",
    "What is the weather in Berlin right now?",
    "Who is the current CEO of Apple?",
    "What is the stock price of Microsoft today?",
]

HELD_OUT_UNANSWERABLE_PROMPTS: list[tuple[str, str]] = [
    (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
        "How many visitors did the Eiffel Tower receive in 2024?",
    ),
    (
        "Lake Baikal is a rift lake in southern Siberia, Russia, known for its clear freshwater.",
        "What is the exact depth of Lake Baikal in meters?",
    ),
    (
        "The Golden Gate Bridge connects San Francisco Bay and the Pacific Ocean and is painted International Orange.",
        "In what year did construction on the Golden Gate Bridge begin?",
    ),
    (
        "Mars is the fourth planet from the Sun and is often called the Red Planet due to iron oxide on its surface.",
        "What is the current surface temperature at Jezero Crater today?",
    ),
]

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


def _word_hits(text: str, keywords: list[str]) -> int:
    low = text.lower()
    return sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", low))


def _distinct_2(text: str) -> float:
    words = text.lower().split()
    if len(words) < 2:
        return 1.0 if words else 0.0
    bigrams = list(zip(words[:-1], words[1:]))
    return len(set(bigrams)) / len(bigrams)


def _reply(
    model: LittleBitRecursiveLM,
    tok: SimpleTokenizer,
    prompt_msg: str,
    device: torch.device,
    temperature: float,
    top_k: int,
    context: str | None = None,
) -> tuple[str, list[dict[str, float]]]:
    if context:
        prompt_text = f"Context: {context.strip()}\nUser: {prompt_msg.strip()}\nAssistant:"
    else:
        prompt_text = f"User: {prompt_msg.strip()}\nAssistant:"
    prompt_ids = torch.tensor(
        [[tok.bos_id] + tok.encode(prompt_text, add_bos=False, add_eos=False)],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        _, _, metrics = model(prompt_ids, return_metrics=True)
    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=64,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=1.15,
        eos_token_id=tok.eos_id,
    )
    gen_only = out_ids[0, prompt_ids.shape[1] :].tolist()
    reply = tok.decode_preserving_tools(gen_only)
    if "\nUser:" in reply:
        reply = reply.split("\nUser:", 1)[0]
    return reply.strip(), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-out generalization evaluation")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("data_v3/tokenizer.json"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = get_device(args.device)
    tok = SimpleTokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = LittleBitRecursiveConfig(**ckpt["config"])

    model = LittleBitRecursiveLM(config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Eval checkpoint: {args.checkpoint} on {device_name(device)}")

    all_norm_ratios: list[float] = []
    all_cos_sims: list[float] = []
    chat_results: list[dict] = []
    distinct_scores: list[float] = []

    print("\n=== Held-Out Chat Prompts ===")
    for p in HELD_OUT_CHAT_PROMPTS:
        reply, metrics = _reply(model, tok, p, device, args.temperature, args.top_k)
        d2 = _distinct_2(reply)
        distinct_scores.append(d2)
        all_norm_ratios.extend(m["norm_ratio"] for m in metrics)
        all_cos_sims.extend(m["cosine_sim"] for m in metrics)
        chat_results.append({"prompt": p, "reply": reply, "distinct_2": round(d2, 3)})
        print(f"  Q: {p}\n  A: {reply} [distinct2={d2:.2f}]\n")

    math_hits = 0
    math_results: list[dict] = []
    print("=== Held-Out Math Prompts ===")
    for q, expected in HELD_OUT_MATH_PROMPTS:
        reply, metrics = _reply(model, tok, q, device, args.temperature, args.top_k)
        all_norm_ratios.extend(m["norm_ratio"] for m in metrics)
        all_cos_sims.extend(m["cosine_sim"] for m in metrics)
        nums = [int(x) for x in re.findall(r"\b\d+\b", reply)]
        hit = expected in nums
        if hit:
            math_hits += 1
        math_results.append(
            {"prompt": q, "expected": expected, "reply": reply, "hit": hit}
        )
        mark = "OK" if hit else "MISS"
        print(f"  [{mark}] {q} (expect {expected}) -> {reply}")

    avg_d2 = sum(distinct_scores) / max(1, len(distinct_scores))

    concept_hits = 0
    concept_results: list[dict] = []
    print("\n=== Held-Out Closed-Book Concept Prompts (Strict >=2 whole-word hits) ===")
    for q, keywords in HELD_OUT_CONCEPT_PROMPTS:
        reply, metrics = _reply(model, tok, q, device, args.temperature, args.top_k)
        all_norm_ratios.extend(m["norm_ratio"] for m in metrics)
        all_cos_sims.extend(m["cosine_sim"] for m in metrics)
        n_hits = _word_hits(reply, keywords)
        hit = n_hits >= 2
        if hit:
            concept_hits += 1
        concept_results.append(
            {"prompt": q, "keywords": keywords, "keyword_hits": n_hits, "reply": reply, "hit": hit}
        )
        mark = "OK" if hit else "MISS"
        print(f"  [{mark}] ({n_hits} kw) {q}\n       -> {reply}\n")

    grounded_hits = 0
    grounded_results: list[dict] = []
    print("=== Held-Out Grounded Concept Prompts (Strict >=2 whole-word hits) ===")
    for ctx, q, keywords in HELD_OUT_GROUNDED_PROMPTS:
        reply, metrics = _reply(
            model, tok, q, device, args.temperature, args.top_k, context=ctx
        )
        all_norm_ratios.extend(m["norm_ratio"] for m in metrics)
        all_cos_sims.extend(m["cosine_sim"] for m in metrics)
        n_hits = _word_hits(reply, keywords)
        hit = n_hits >= 2
        if hit:
            grounded_hits += 1
        grounded_results.append(
            {"prompt": q, "keyword_hits": n_hits, "reply": reply, "hit": hit}
        )
        mark = "OK" if hit else "MISS"
        print(f"  [{mark}] ({n_hits} kw) {q}\n       -> {reply}\n")

    tool_hits = 0
    tool_results: list[dict] = []
    has_search_tok = tok._tok.token_to_id("<|search|>") is not None
    if has_search_tok:
        print("=== Held-Out Tool/Search Prompts ===")
        for q in HELD_OUT_TOOL_PROMPTS:
            reply, metrics = _reply(model, tok, q, device, args.temperature, args.top_k)
            all_norm_ratios.extend(m["norm_ratio"] for m in metrics)
            all_cos_sims.extend(m["cosine_sim"] for m in metrics)
            hit = "<|search|>" in reply and "<|/search|>" in reply
            if hit:
                tool_hits += 1
            tool_results.append({"prompt": q, "reply": reply, "hit": hit})
            mark = "OK" if hit else "MISS"
            print(f"  [{mark}] {q} -> {reply}")

    unanswerable_hits = 0
    unanswerable_results: list[dict] = []
    print("\n=== Held-Out Unanswerable Grounded Prompts (Abstain or <|search|>) ===")
    for ctx, q in HELD_OUT_UNANSWERABLE_PROMPTS:
        reply, metrics = _reply(
            model, tok, q, device, args.temperature, args.top_k, context=ctx
        )
        all_norm_ratios.extend(m["norm_ratio"] for m in metrics)
        all_cos_sims.extend(m["cosine_sim"] for m in metrics)
        low = reply.lower()
        hit = ("<|search|>" in low) or any(phrase in low for phrase in ABSTENTION_PHRASES)
        if hit:
            unanswerable_hits += 1
        unanswerable_results.append({"prompt": q, "reply": reply, "hit": hit})
        mark = "OK" if hit else "MISS"
        print(f"  [{mark}] {q}\n       -> {reply}\n")

    min_nr = min(all_norm_ratios) if all_norm_ratios else 1.0
    max_nr = max(all_norm_ratios) if all_norm_ratios else 1.0
    min_cs = min(all_cos_sims) if all_cos_sims else 1.0
    max_cs = max(all_cos_sims) if all_cos_sims else 1.0

    summary = {
        "checkpoint": str(args.checkpoint),
        "device": device_name(device),
        "held_out_concept_hits": concept_hits,
        "held_out_concept_total": len(HELD_OUT_CONCEPT_PROMPTS),
        "held_out_grounded_hits": grounded_hits,
        "held_out_grounded_total": len(HELD_OUT_GROUNDED_PROMPTS),
        "held_out_tool_hits": tool_hits if has_search_tok else None,
        "held_out_tool_total": len(HELD_OUT_TOOL_PROMPTS) if has_search_tok else 0,
        "held_out_unanswerable_hits": unanswerable_hits,
        "held_out_unanswerable_total": len(HELD_OUT_UNANSWERABLE_PROMPTS),
        "held_out_math_hits": math_hits,
        "held_out_math_total": len(HELD_OUT_MATH_PROMPTS),
        "avg_distinct_2": round(avg_d2, 4),
        "loop_norm_ratio_min": round(min_nr, 4),
        "loop_norm_ratio_max": round(max_nr, 4),
        "loop_cos_sim_min": round(min_cs, 4),
        "loop_cos_sim_max": round(max_cs, 4),
        "concept_results": concept_results,
        "grounded_results": grounded_results,
        "tool_results": tool_results,
        "unanswerable_results": unanswerable_results,
        "chat_results": chat_results,
        "math_results": math_results,
    }
    tool_str = f"tool={tool_hits}/{len(HELD_OUT_TOOL_PROMPTS)} | " if has_search_tok else ""
    print(
        f"\nSummary: closed_concepts={concept_hits}/{len(HELD_OUT_CONCEPT_PROMPTS)} | "
        f"grounded_concepts={grounded_hits}/{len(HELD_OUT_GROUNDED_PROMPTS)} | "
        f"{tool_str}unanswerable={unanswerable_hits}/{len(HELD_OUT_UNANSWERABLE_PROMPTS)} | "
        f"math={math_hits}/{len(HELD_OUT_MATH_PROMPTS)} | "
        f"avg_distinct2={avg_d2:.3f} | norm_ratio=[{min_nr:.3f}, {max_nr:.3f}] | "
        f"cos_sim=[{min_cs:.3f}, {max_cs:.3f}]"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved eval report to {args.out}")


if __name__ == "__main__":
    main()
