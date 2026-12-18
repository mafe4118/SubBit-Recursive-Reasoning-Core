# Future Plans (Draft) — after `v10`

> Draft by Claude, 2026-12-18, while `v10` Stage 2 QAT (Colab L4) and `v10` FP32 SFT2 (Kaggle) are still running.
> Nothing here is started. Each plan states **why**, **what**, **done when**, and **cost**. Plans are ordered by
> how much they unblock later work, not by how exciting they are.

---

## 0. Decision gate when the `v10` runs finish

Before picking from the plans below, answer these with the finished runs:

| Question | How to check | What it decides |
| :--- | :--- | :--- |
| How much does `0.75 BPW` cost at `768×6`? | `v10-0.75BPW` vs `v10-FP32` Core score, val PPL (`28` vs `15.4` mid-QAT is a ~1.8× gap) | If gap is large → Plan 2 (QAT quality) first. If small → Plan 3/4. |
| Did SFT2 (`b42f220` (v10.1 SFT upgrade)) fix the live-chat issues? | `v10-FP32` SFT1 vs SFT2 on the bench **and** a fixed set of ~20 live chat prompts | Whether the SFT recipe is "done" or needs another pass |
| Did name-swap regress for real? | `v10-FP32` is `64% / 60%` vs `v9-0.75BPW` `84% / 96%` | If it holds after SFT2 → Plan 1.3 (grounding data) |
| Do loops still help after SFT? | Post-SFT `Recursive Health` (`77.4` on `v10-FP32` SFT1) | Whether Plan 5 (early exit) is worth building |

Record the answers in `PROGRESS.md` before choosing.

---

## 1. Evaluation hygiene (cheap, do first)

**Why:** every future decision rests on `LittleBit-Core-Bench v1.0`. It is now used to compare 6+ checkpoints, and
SFT recipes are tuned after seeing its scores, so it slowly turns into a dev set. All comparisons are single-seed.

1. **Freeze a hidden test split.** Generate `LittleBit-Core-Bench v1.1-holdout` with `scripts/generate_core_bench.py`
   using a new seed and new templates/names. Never look at per-item outputs on it; only report the final number per
   release. Keep v1.0 as the "dev" bench.
2. **Seed variance.** Re-run the bench with 2–3 generation seeds (or greedy + 2 sampled) on one checkpoint to learn the
   noise floor. A `+3` Core difference means nothing until we know the noise is smaller than that.
3. **Weak spots in the `v10-FP32` report to track explicitly:**
   - `unanswerable: 10.0` — the model almost never says "the context doesn't say". Add unanswerable SQuAD v2 rows /
     a refusal template to SFT if this does not move with SFT2.
   - `no_search_answered: 25/50` — it correctly *doesn't* search but then only answers half. Search calibration is
     solved (`F1 99%`); answer quality without search is the gap.
   - `arithmetic: 2.5%` — still near zero (see Plan 6).
4. **Live-chat regression set.** Turn the prompts that motivated `b42f220` (v10.1 SFT upgrade) (e.g. the Hearts of Iron IV query) into
   `benchmarks/live_chat_prompts.json` plus a script that dumps replies side-by-side for two checkpoints. Manual
   review, but repeatable.

**Done when:** a holdout bench exists, noise floor is measured, and both are in the README.
**Cost:** local CPU/GPU, < 1 day of work, no training.

---

## 2. Close the `0.75 BPW` quality gap (if the gate says so)

**Why:** mid-QAT `v10` is `ppl 28` vs FP32 `15.4`. At `v9` scale QAT still matched FP32 on the bench, but at `v10`
scale the larger model may lose more.

Options, cheapest first:
1. **Distill from the SFT'd FP32 model, not just the pretrain base.** Run SFT on the `0.75 BPW` model with a KD term
   against `v10-FP32-SFT2` logits (same `--distill-alpha` mechanism as Stage 2). Uses existing code paths.
2. **Mixed precision by sensitivity.** Measure per-layer error (output MSE of `LittleBitLinear` vs the FP32 layer on
   a calibration batch). Give the worst ~10–20% of layers (often attention `q/k`, the last block, the MLP down-proj)
   a higher rank / `~1.5 BPW`. Report the true average BPW.
3. **Longer QAT.** 300M → 600M distill tokens if the val curve is still falling at step 4578 (it was dropping
   ~0.5–1 ppl per 400 steps at step 3200).

**Done when:** `0.75 BPW` (or a stated mixed BPW) is within ~2 Core points of FP32 on the holdout bench.

---

## 3. The embedding problem (blocks phone export)

**Why:** the core is `~4.2 MB` at `0.75 BPW`, but `tok_emb` + `lm_head` are `2 × 16,384 × 768 = 25.2M` params —
`~100 MB` FP32, `~25 MB` even at INT8. Embeddings are now **~6× the core**. "4.5 MB model" is only true for the core.

Options:
1. **Tie `tok_emb` and `lm_head`** on CUDA (the untie was a DirectML workaround). Halves it immediately. Needs a
   short re-SFT or fine-tune after tying.
2. **Low-rank embedding factorization** (`16,384 × r` + `r × 768`, `r ≈ 128–256`) — ALBERT-style.
3. **INT4 / INT8 embedding quantization** with per-row scales.
4. **Report honestly:** add a "total on-disk size" column next to "core size" in the README tables.

**Done when:** total packed model (core + embeddings + norms/scales) is measured and < ~15 MB, with bench loss stated.

---

## 4. Tool calling + local server (from the handoff)

**Why:** search calibration already works (`F1 99%`). Generalizing it makes the model usable from agent frontends.

1. **Format:** `<|tool|>{"name": "...", "args": {...}}<|/tool|>` → runtime executes → `<|context|>...` result fed back.
   Keep `<|search|>` as a legacy alias that maps to `{"name": "web_search"}` so `v9`/`v10` checkpoints keep working.
2. **Tokenizer:** add `<|tool|>`, `<|/tool|>` as preserved specials (same mechanism as `<|search|>` in
   `src/tokenizer.py`). Adding tokens means resizing embeddings → do it at the start of an SFT run, not mid-run.
3. **Constrained decoding:** inside a `<|tool|>` span, restrict sampling to valid JSON for the known tool schemas.
   A tiny model will not reliably emit valid JSON otherwise; this is cheap and removes a whole failure class.
4. **`scripts/serve.py`:** OpenAI-compatible `/v1/chat/completions` (streaming + `tools`), reusing
   `scripts/chat.py`'s generation loop. Translate OpenAI `tools` ↔ `<|tool|>` blocks.
5. **SFT data:** 3–5 simple tools (`web_search`, `calculator`, `get_time`, `read_file`) with synthetic calls;
   include "no tool needed" negatives at the same ratio as the current search negatives.

**Done when:** a frontend (e.g. Freefall) can chat and get a tool call executed against `serve.py`; tool-call JSON
validity is 100% (by construction) and tool-choice F1 is on the bench.

**Note:** a `calculator` tool may be a faster path to usable arithmetic than training it in (see Plan 6).

---

## 5. Adaptive early exit (from the handoff)

**Why:** `K=4` costs 4× compute per token; if easy tokens converge by loop 2, stopping saves ~2×.

1. **Measure first, no training:** on held-out text, log per-token `cos_sim(h_k, h_{k-1})` and whether the loop-k
   argmax already equals the loop-4 argmax. Plot exit-rate vs. accuracy loss for thresholds `0.95–0.995`.
2. If the curve is good, add `--exit-threshold` to `generate()` in `src/model.py` (needs per-loop `final_norm` +
   `lm_head`, which deep supervision already trains).
3. Caveat: with a KV cache, a token that exits early has no loop-3/4 states for later tokens to attend to. Simplest
   fix: copy the last computed state forward (as in recurrent-depth work); measure the quality hit.

**Done when:** tok/s gain and bench delta are reported at one chosen threshold.

---

## 6. Arithmetic (long-standing 0%)

**Why:** every checkpoint is at or near `0%` arithmetic; `b42f220` (v10.1 SFT upgrade) adds place-value scratchpads.

1. Check SFT2 first — if scratchpad math moves the number, scale that data.
2. If not: **digit-level tokenization for numbers** (force BPE to split digits). Multi-digit BPE tokens are a known
   reason small models fail at arithmetic. Needs a tokenizer change → only at the next pretrain.
3. Or route to the `calculator` tool (Plan 4) and stop spending capacity on it.

---

## 7. Modular experts (Phase 4) — only after Plans 1–3

**Why later:** experts multiply every unsolved problem (bench noise, embedding size, QAT gap) by N.

1. Start with **one** expert (Grounded/Search — the strongest pillar) cloned via `clone_as_expert()`, fine-tuned on
   its domain, and compare to the general model **on that domain and off it** (forgetting check).
2. Router: start with a rule/keyword router or a tiny classifier on the first loop's pooled hidden state; a learned
   MoE gate comes later.
3. Experts should share embeddings (Plan 3 matters even more here).
4. **Coding Specialist data rule** (handoff): spec + I/O tests → comment-free code; ~5–10% commented code in inputs
   only. Use the tests as the reward/verification signal, not just as data.

**Done when:** one expert beats the general model on its domain by a margin above the measured noise floor.

---

## 8. Research rigor (for the README / a write-up)

- **Multi-seed `LoopCheck` ablation** at `v10` scale (README already flags the single seed). 3 seeds × short runs.
- **Token-matched `v10` A/B:** give the FP32 control the same extra 300M tokens the QAT model got, so the
  `FP32 vs 0.75 BPW` comparison is clean (the README notes `v9` was not token-matched).
- **Loop count ablation:** `K=2/4/6` at equal compute to show the recursion pays off vs. just more blocks.
- **Standard external evals** (e.g. HellaSwag / ARC-Easy / LAMBADA log-prob) so results are comparable to other
  small models, not only to the in-house bench.

---

## 9. Housekeeping

- Commit `benchmarks/results/v10_fp32.json` (untracked as of this draft).
- README says "26 tests", handoff says 27 → update after the next test run.
- `README.md` repository structure omits `scripts/serve.py` etc. — update as plans land.

---

## Suggested order

1. Plan 1 (eval hygiene) + housekeeping — can start **now**, no GPU needed.
2. Decision gate (§0) once both `v10` runs finish.
3. Plan 3 (embeddings) and Plan 2 (QAT gap), depending on the gate.
4. Plan 4 (tool calling + server) — highest user-facing value.
5. Plan 5 (early exit) measurement — cheap, can run alongside 4.
6. Plan 7 (experts) and Plan 8 (rigor) after that.
