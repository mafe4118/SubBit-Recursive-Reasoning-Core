# LittleBit-Core-Bench v2 — Proposal (Draft)

> Draft by Claude, 2026-12-18. Based on reading `scripts/benchmark.py`, `scripts/generate_core_bench.py`,
> `benchmarks/littlebit_core_bench.json`, and the per-item replies in `benchmarks/results/{v9_*,v10_fp32}.json`.
> Nothing is implemented yet. **v1.0 stays frozen** so old numbers remain comparable; v2 is a new file + new runner mode.

## Goal

v1.0 answers *"can the model do the trained skill on a clean, one-sentence, template-shaped prompt?"*
The practical question is *"if someone chats with LittleBit (with `--web-search`), does it give a correct, useful answer?"*
The proposals below close that gap, in priority order.

---

## A. What v1.0 measures today (short audit)

| Pillar | Items | How it scores | Practical gap |
| :--- | :---: | :--- | :--- |
| Grounded Trust | 120 | gold keyword appears anywhere in reply; unanswerable = abstain phrase **or** `<\|search\|>` | contexts are **one sentence**; real search results are multi-paragraph, noisy, with distractors |
| Tool Calibration | 100 | `<\|search\|>…<\|/search\|>` present / absent | never checks the **query text**, never runs the search, never scores the **final answer** |
| Multi-Turn Memory | 100 | gold keyword in turn-2 reply | always distance = 1 turn, no distractor turns |
| Core Reasoning | 100 | arithmetic: expected int is *any* number in reply; logic/instr: keyword match | tiny prompt set, single phrasing each |
| Log-prob choice | 335 | gold vs one wrong answer | 50% chance floor; small differences mean little |
| Recursive Health | 12 passages | loop 1→4 PPL on 12 sentences | very small sample, short texts |

### Things found while reading the replies

1. **Benchmark ≠ deployment decoding.** The benchmark uses `temperature=0.0, max_new_tokens=40`; `chat.py` uses
   `temperature=0.35, max_new_tokens=64`. Users see sampled output. Greedy scores can be optimistic or pessimistic,
   and we don't know which.
2. **Memory is capped at 1 turn by the code, not just the bench.** Both `benchmark.encode_prompt_ids` and
   `chat._encode_history_and_prompt` keep `history[-1:]`. So the model *cannot* recall anything from 2+ turns ago in
   real chat, and the bench can't reveal that because every item is distance 1.
3. **Keyword hits accept nonsense.** v10 memory item `mem_001` counts as correct with:
   > *"The name of the ball is Milo. It is played by striking a membrane with your dog'…"*
   The keyword is there; the answer is wrong (Milo is the dog, not the ball).
4. **Lenient scorers are latent, not active yet.** I re-scored the saved v9/v10 reports with stricter rules
   (arithmetic = *final* number only; grounded = gold present **and** wrong answer absent). Scores did **not** change
   (v10: arithmetic 1→1, grounded 23→23 of 50). Good news: current numbers are honest. But as models improve, echoing
   operands (`"104 + 16 is 99"` contains `104`, `16`) or hedging (`"50 or 100"`) will start to count. Fix before it matters.
5. **Template lock-in.** v10 answers almost everything as *"Based on the context, the answer is X."* /
   *"According to the passage, it is X."* — including **unanswerable** questions, where it invents
   (`"According to the passage, it is 4."`). That template comes from SFT; one phrasing per bench item can't tell
   "learned the skill" from "learned the template".
6. **Small n per sub-score.** Unanswerable has 20 items (1 item = 5 points); counterfactual 20; logic 35. No
   confidence intervals are reported, so a ±5 move is indistinguishable from noise.
7. **No item for the SFT2 fixes.** `b42f220` (v10.1 SFT upgrade) added off-topic-context rejection and verbatim entity copy into search,
   but v1.0 has no items that test either.

---

## B. Proposed v2 additions

### B1. Statistical honesty (cheap, do first)

- **95% confidence intervals** on every pillar (Wilson interval for proportions; bootstrap over items for the
  weighted Core score). Print `44.6 ± 3.1`, not `44.6`.
- **Paired comparison** in `--compare`: on the same items, count wins/losses and run a McNemar / paired bootstrap test.
  Report "v10 > v9: significant / not significant".
- **Multi-sample decoding (opt-in, fixed slice):** the default v2 run is **greedy, n=1** over every item.
  Behind `--multi-seed`, a fixed, frozen **~100-item slice** (stratified across pillars) is re-run at deployment
  settings (`T=0.35`, `top_k=15`, `n=3`), reporting **mean accuracy** and **consistency** (correct on all seeds).
  Reason: paraphrases (B5) × seeds × the 2-pass search loop (B4) would multiply a ~3 min T4 eval ~12× to 35–40 min.
  **Runtime budget: default v2 ≤ ~6 min on a T4**; the runner prints elapsed time per pillar so regressions are visible.
- **Hidden holdout split** (`v2-holdout`): same generators, new seed + new names/entities; only the aggregate is
  ever looked at. Dev split for iterating on SFT data, holdout for release numbers.

### B2. Stricter, harder-to-game scoring

- Arithmetic: compare the **final number** in the reply (or the number after `=`/`is`).
- Keyword items: **hit = gold present AND every `wrong_answer` / distractor absent.**
- Name-swap / grounded: also fail if the reply contains `<|search|>` *after* already answering (hedging both ways).
- Memory: require the keyword in a sentence that also refers to the asked attribute, **or** use the LLM judge (B6).
- Add an **"answered at all"** check: replies that are empty, truncated mid-word at `max_new_tokens`, or pure
  repetition (distinct-2 < 0.5) fail regardless of keywords.

### B3. Realistic grounding ("search-shaped" contexts)

Replace one-sentence contexts with what `src/web_search.py` actually returns:
- **Context window budget:** v9/v10 train and run at `max_seq_len=512`, and `encode_prompt_ids` keeps only the
  **last** tokens when a prompt is too long, so an oversized context loses its start with no warning. Budget:
  context **≤ ~280 tokens** (measured with the model's tokenizer at generation time, not by word count) + question
  and format **≤ ~60** + reply **64**, with headroom. The generator rejects any item over budget, and the runner
  **counts and reports truncated prompts** (should always be 0). No KV cache in `generate()` either, so longer
  prompts make every generated token slower; the cap helps runtime too.
- **Long context:** 3–5 snippets, **180–280 tokens total**, answer in **one** snippet (vary position:
  first/middle/last to measure "lost in the middle").
- **Distractor snippets:** other snippets mention a similar entity with a *different* value
  (e.g. two people named Hollis with different birth years).
- **Off-topic context** (tests the SFT2 fix): context about Topic A, question about Topic B → should abstain or search.
- **Conflicting sources:** two snippets disagree → model should say so or prefer the one that matches the question.
- **Paraphrase gap:** the question uses different words than the context (`"Where was she born?"` vs
  `"…grew up in her birthplace, Lyon"`), so copy-by-word-overlap doesn't work.
- **Fixed-snapshot real search results:** capture ~50 real `web_search.py` results once, save them to the bench JSON
  (never call the live web during scoring → stays reproducible).

### B4. End-to-end tool use (the real user flow)

Current tool items stop at "did it emit the tag". v2 scores the full loop with a **mocked search backend**
(deterministic, results stored in the bench):

1. Prompt → model emits `<|search|>query<|/search|>`.
2. **Query quality:** does the query contain the key entity verbatim (tests the SFT2 entity-copy fix)? Score by
   entity recall, not exact string.
3. Runner injects the stored result as `<|context|>` exactly as `chat.py` does.
4. **Final answer** is scored like a grounded item.
5. Report: `trigger F1`, `query entity recall`, `end-to-end answer accuracy`. The last one is the one users feel.

Also add **"should search even though it sounds easy"** (`"Who is the current CEO of Microsoft?"`) and
**"looks current but is timeless"** (`"How many legs does a spider have today?"`) to stress calibration.

### B5. Robustness to phrasing

Each core item gets **3 paraphrases** (formal, casual/lowercase/typos, indirect). Report:
- accuracy averaged over paraphrases,
- **consistency** = item correct on all 3.
A model that only learned the SFT template will show a large gap between the two.

### B6. Open-ended quality (the part keyword checks can't see)

Most real chat isn't "extract one word". Add ~60 open prompts (explain a concept, give advice, short how-to,
small talk, follow-up questions) scored by an **LLM judge**:
- **Pairwise** (new checkpoint vs previous release, order randomized, both orders run), so the result is a win
  rate — more stable than 1–10 scores.
- Rubric: correct facts, answers the actual question, coherent English, no invented specifics.
- Judge outputs are cached in the result JSON so a re-run doesn't re-bill and the scores can be audited.
- Spot-check ~20 judgments by hand per release to make sure the judge agrees with you.
- Keep it a **separate pillar** (`open_quality`), not mixed into Core, so the deterministic score stays
  reproducible without an API key.

### B7. Multi-turn that matches real conversations

- Recall at **distance 1 / 2 / 3 turns** with short unrelated turns in between (will score ~0 beyond distance 1
  until the 1-turn history cap is lifted; that's the point, because it makes the limitation visible). Same 512-token
  budget as B3: use **fixed, pre-written filler replies** instead of the model's own (keeps the length predictable
  and the item deterministic), keep each filler turn short, and drop distance 5 unless the window grows.
- **Corrections:** "My dog is Milo." … "Actually, his name is Max." → "What's my dog's name?" → `Max`.
- **Instruction persistence:** "Answer in one word from now on." → next 2 turns obey.

### B8. Practical efficiency (deployment column)

The whole point of 0.75 BPW is running small and fast, so measure it where it would run:
- **Total on-disk size** (core + embeddings + scales), not just core KB.
- **Peak RAM**, **time-to-first-token**, and **tok/s on CPU** (Ryzen 5 3600) at batch size 1 — the realistic local
  setting — alongside GPU tok/s.
- Report **score per MB** and **score per ms/token** so FP32 vs 0.75 BPW trade-offs are explicit.

### B8b. Larger Recursive Health sample

12 short sentences is too few for a stable Loop 1→4 PPL curve. In v2, freeze **64–100 passages** (100–300 tokens
each) into the bench JSON, drawn from **held-out validation prose** (e.g. a slice of `val_tokens` decoded once),
never from the training stream. Report mean loop PPLs with a bootstrap CI, and keep the 12-sentence v1.0 number
alongside for history. (Loop PPL needs one forward pass per loop per passage, no generation, so this adds well
under a minute.)

### B9. Contamination check upgrade

The current check is exact-match on prompt strings. Templated SFT generators (`"My cat's name is X…"`) can produce
near-duplicates. Add **13-gram overlap** and **template-skeleton matching** (names/numbers replaced by placeholders)
between bench items and all SFT generators.

---

## C. Proposed v2 scorecard layout

```
Core (v1.0, frozen, greedy)        44.6 ± 3.1        ← unchanged, for history
Practical Score (v2)               xx.x ± y.y        ← new headline
  Grounded (long/noisy context)
  Search end-to-end (trigger / query / answer)
  Robustness (paraphrase consistency)
  Multi-turn (distance 1 / 3 / 5, corrections)
  Reasoning (strict scoring)
Open Quality (LLM judge, pairwise win rate vs last release)   [separate, optional]
Efficiency: total MB · peak RAM · CPU tok/s · TTFT
```

---

## D. Implementation order

| Step | What | Effort | Needs GPU? |
| :---: | :--- | :--- | :---: |
| 1 | B1 CIs + paired compare; `--multi-seed` slice (opt-in) | small | no (CPU ok for scoring) |
| 2 | B2 stricter scoring as `--strict` flag (v1.0 numbers untouched by default) | small | no |
| 3 | B3 + B4 generator: long/noisy contexts (≤280 tok), off-topic, mocked search loop, truncation counter | medium | no |
| 4 | B5 paraphrases + B7 multi-turn items (distance ≤3, fixed fillers) | medium | no |
| 5 | B8 efficiency harness + B8b larger Recursive Health set | small | no |
| 6 | B9 contamination upgrade, then freeze v2 dev + holdout | small | no |
| 7 | B6 LLM judge pillar (**last**, optional) | medium | no (API) |

Steps 1–6 ship **100% local, free and deterministic** (greedy by default); the LLM judge is an add-on that never
blocks a release number. Default v2 target: **≤ ~6 min on a T4**.

Steps 1–2 can run on the existing saved result JSONs (they already store every reply), so v7–v10 can be re-scored
with CIs today without re-running any model.

**Status (2026-12-18): Steps 1–2 implemented.** `src/bench_stats.py` (CIs, paired McNemar + bootstrap, strict
rules, multi-seed slice), `scripts/benchmark.py --strict --multi-seed N --n-boot`, `scripts/rescore.py` for saved
reports, `tests/test_bench_stats.py`. Re-score of saved reports: v10-FP32 `44.6 [40.4, 49.0]` vs v9-0.75BPW
`40.8 [36.7, 44.7]`, paired delta `+3.9 [-1.2, +8.9]`, p=0.13, **not significant** (tool calibration alone is,
p=0.007). Strict scoring moves scores ≤0.4. v9 re-run on RX 6600: main bench 191 s; `--multi-seed 3` adds 262 s
(sampled 36.6% vs greedy 37.6% on the slice; 30.7% of slice items correct on all seeds vs 43.6% on any seed).

*Revision 2026-12-18: incorporated Gemini's review: greedy-by-default with an opt-in multi-seed slice and a runtime
budget, 512-token context budget for B3/B7, larger Recursive Health set, LLM judge moved last.*
