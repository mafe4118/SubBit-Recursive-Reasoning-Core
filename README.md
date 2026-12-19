# SubBit Recursive Reasoning Core (LittleBit)

An open-source research project training tiny, English-speaking, natively recursive language models **from scratch** by combining three core mechanisms in a single reusable, expert-ready Transformer block (`RecursiveExpertBlock`):

1. **Sub-1-Bit Matrix Factorization (`LittleBitLinear`, `0.75 BPW`)** — low-rank binarized latent factors $U, V \in \{-1, +1\}$ with zero-safe Straight-Through Estimation (`sign_ste`), FP32 multi-scale compensation (`s_row`, `s_lat`, `s_col`), and Dual-SVID + 5-step Alternating Least Squares (ALS) initialization.
2. **Native Recursive Thinking** — weight-tied recurrent passes (`K=4` loops) over hidden states with learned step embeddings and progressive deep supervision, multiplying effective depth (`4×`) with zero extra weight storage.
3. **Inter-Loop Anti-Drift Check (`LoopCheck`)** — a lightweight FP32 stability gate (`tanh` outlier clamping + learned update/anchor gates + `RMSNorm`) between every recursive loop to prevent sub-1-bit rounding errors from compounding.

---

## Key Research Findings

### 1. FP32 `LoopCheck` Stabilizes Sub-1-Bit Recursive Loops
In a single-seed 300-step ablation at `0.50 BPW` (`70.4 KB` core):
- **Without `LoopCheck`**: hidden-state norm grew **5×** across loops (`16.10 → 80.71`, `norm_ratio` up to `3.111`), reaching `val_ppl = 2.55`.
- **With `LoopCheck`**: because `LoopCheck` applies `tanh` clamping and `RMSNorm` between loops, a steady `norm_ratio` (`1.000–1.002`) is largely built into the layer; the substantive signal is lower validation perplexity (**`2.43` vs `2.55`**), which warrants multi-seed replication.

### 2. Sub-1-Bit Compression Preserves Relative Recursive Refinement (With an Absolute PPL Gap)
After **37× compression** (`24.3 MB` FP32 → **`657.92 KB`** at `0.7499` binary BPW), Loop 1 → Loop 4 perplexity on held-out benchmark passages still dropped strictly monotonically by **`-48.4%`** (`228.34 → 117.77`, `100.0 / 100` pre-SFT Recursive Health), compared to FP32's **`-41.2%`** relative drop (`108.71 → 63.96`). However, **absolute perplexity remains substantially worse** at `0.75 BPW` (`117.77` vs `63.96` on benchmark passages; `37.55` vs `21.27` on `val_tokens`).

### 3. `0.75 BPW` vs `32.0 BPW` Comparison Across Two Scales (`v9` & `v10`)
To test whether sub-1-bit compression or parameter count drives downstream quality, we evaluated both `v9` (`512×2`, `6.2M` core params, `500M` pretrain) and `v10` (`768×6`, `42.5M` unique / `170M` effective core params, `1.0B` pretrain) with and without Stage 2 `0.75 BPW` Self-Distillation QAT on our frozen, zero-overlap 420-question benchmark (**LittleBit-Core-Bench v1.0**), reporting 95% bootstrap CIs and `--strict` scores via `scripts/rescore.py`:

| Model | Core Size & BPW | Core Score (`95% CI`) | Strict Core | Grounded Trust | Name-Swap (Common / Made-Up) | Tool Calibration (`F1`) | Multi-Turn Memory | Core Reasoning | 2-Way LP | Rec. Health |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy` (`"The answer is 2."`) | `0 KB` | `0.0` | `0.0` | `0.0` | `0% / 0%` | `0.0` (`0%`) | `0.0` | `0.0` | `N/A` | `N/A` |
| `v7-local` (16M tok, DirectML) | `390 KB` (`0.75`) | `10.2 [7.0, 13.6]` *(3p)* | `10.2` | `20.8` | `44% / 36%` | `N/A` | `2.0` | `2.0` | `74.9%` | `77.1` |
| `v8-500M` (CE QAT + old SFT) | `658 KB` (`0.75`) | `14.8 [11.5, 18.1]` | `14.8` | `33.3` | `60% / 68%` | `3.5` (`0%`) | `2.0` | `8.0` | `77.0%` | `0.0` |
| `v9-FP32` (500M + 4k SFT, no QAT) | `24.3 MB` (`32.0`) | `37.7 [33.9, 41.7]` | `37.5` | `43.3` | `60% / 72%` | `82.0` (`97.0%`) | `22.0` | `7.0` | `76.7%` | `0.0` |
| `v9-0.75BPW` (300M QAT + 4k SFT) | `658 KB` (`0.75`) | `40.8 [36.7, 44.7]` | `40.8` | `48.3` | `84% / 96%` | `78.5` (`97.0%`) | `22.0` | `15.0` | **`77.6%`** | `0.0` |
| `v10-FP32` (1B + 1.5k SFT1, no QAT) | `162 MB` (`32.0`) | `44.6 [40.4, 49.0]` | `44.2` | `46.7` | `64% / 60%` | **`86.5`** (`99.0%`) | `30.0` | **`20.0`** | `74.0%` | **`77.4`** |
| `v10-FP32-SFT2` (SFT2 ablation) | `162 MB` (`32.0`) | `44.7 [40.7, 48.8]` | `44.4` | **`52.5`** | `68% / 68%` | `85.5` (**`100.0%`**) | **`31.0`** | `12.0` | `74.6%` | `78.5` |
| **`v10-0.75BPW` (300M QAT + 1.5k SFT1)** | **`4.19 MB` (`0.75`)** | **`44.9 [40.6, 49.0]`** | **`44.7`** | **`52.5`** | **`96% / 88%`** | `81.5` (`98.0%`) | **`31.0`** | `16.0` | `75.5%` | `22.6` |

**Takeaway**: Across **two independent scales**, `0.75 BPW` Self-Distillation QAT reached statistical parity with its FP32 counterpart at **37×–38.7× smaller core size** (`v10-0.75BPW` `4.19 MB` vs `v10-FP32` `162 MB`: paired delta **`+0.2 [-4.4, +4.8], p=0.941`**; strict `+0.4 [-4.1, +4.9], p=0.838`). Scaling from `v9` to `v10` improved raw language modeling sharply (`val_ppl=26.73` on 16k vocab vs `37.55` on 8k vocab; `5/8` closed-book concepts) and moved Core by **`+4.1 [-0.2, +8.1], p=0.060`** (borderline on v1.0). Both comparisons are single-seed and not token-matched (`0.75 BPW` received `+300M` extra self-distillation tokens during Stage 2 QAT).

### 4. SFT Recursive Regression & SFT2 Ablation
- **Fixing SFT Recursive Collapse**: Running chat SFT with `deep_supervision_weight=0.0` and no prose replay crashed `Recursive Health` (`100.0 → 0.0`, `17.1%` regression). Enabling `deep_sup=0.2` + `15%` general prose replay and capping SFT at `1,500` steps (~2–3 epochs) restored `v10-FP32` post-SFT Recursive Health to **`77.4 / 100`** (`0.0%` regression) and kept `v10-0.75BPW` strictly monotonic on the 500k `val_tokens` prose shard (`[43.25 → 35.37 → 34.79 → 34.78]`), with only a tiny `+1.4%` Loop 4 tick on the 12-sentence benchmark probe.
- **SFT2 Trade-off Ablation (`v10-FP32-SFT2`)**: Adding inline grounded QA, natural phrasing, mismatched-context rejection, verbatim entity-copy `<|search|>`, and 2-digit place-value scratchpads lifted invented-fact grounding **`46.7% → 66.7%`**, but diluted reasoning/instruction data within 1,500 steps (`Core Reasoning: 20.0 → 12.0`, McNemar `p=0.057` default / `p=0.035` strict), leaving Core tied (`44.7` vs `44.6`, `p=0.96`). We therefore keep SFT1 for the `v0.10` baseline pair and save a rebalanced SFT3 + `<|calc|>` tool routing for `v11`.

### 5. AMD RX 6600 DirectML Engineering Notes
Practical `torch-directml` workarounds verified by unit tests in `tests/`:
- 4D `torch.triu` silently returns zeros on DirectML → build 2D causal mask on CPU and cache per `(seq_len, device, dtype)`.
- `model.to(device)` unties tied weights on DirectML → keep `tok_emb` and `lm_head` explicitly untied and save CPU `state_dict`s.
- `F.cross_entropy(..., ignore_index=-100)` NaNs on heavily masked SFT batches on DirectML → filter valid positions via `index_select` on DirectML (use native CE on CUDA/CPU).

---

## Training Summary (Hardware, Data & Token Budgets)

| Version | Architecture (`d × blocks × K`) | Pretrain Corpus & Budget | QAT & SFT Budget | Hardware | Final Core Size |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **v1–v5** | `256–384 × 1 × 4` (`4k` vocab) | `TinyStories` (~5–10M tok) | Dolly / SmolTalk SFT | Local RX 6600 (DirectML) | `70–140 KB` (`0.50 BPW`) |
| **v7** | `384 × 2 × 4` (`4k` vocab) | `FineWeb-Edu` + `SimpleWiki` + `SmolTalk` (`15.9M` tok) | `0.75 BPW` Dual-SVID QAT + Grounded SFT | Local RX 6600 (DirectML) | `390 KB` (`0.75 BPW`) |
| **v8** | `512 × 2 × 4` (`8k` vocab) | `FineWeb-Edu` (70%) + `SimpleWiki` (20%) + `SmolTalk` (10%), **`500M` tok** | `100M` tok CE QAT + `3k` SFT | 2× NVIDIA T4 (FP16 AMP) | `658 KB` (`0.75 BPW`) |
| **v9 (`0.75 BPW`)** | `512 × 2 × 4` (`8k` vocab) | Same **`500M` tok** FP32 teacher | **`300M` tok** Self-Distillation QAT (`α=0.5`) + `4k` Upgraded SFT (SQuAD v2, GSM8K, `<\|search\|>`, multi-turn, 15% prose replay) | 2× NVIDIA T4 (FP16 AMP) | **`658 KB`** (`0.75 BPW`) |
| **v9 (`FP32` A/B)** | `512 × 2 × 4` (`8k` vocab) | Same **`500M` tok** FP32 base | Skipped QAT + identical `4k` SFT | 2× NVIDIA T4 (FP16 AMP) | `24.3 MB` (`32.0 BPW`) |
| **v10 (`0.75 BPW`)** | `768 × 6 × 4` (`16k` vocab, `~170M` eff.) | `FineWeb-Edu` + `SimpleWiki` + `SmolTalk`, **`1.0B` tok** (`val_ppl=15.36`) | **`300M` tok** Self-Distillation QAT (`val_ppl=26.73`) + `1.5k` Clean SFT1 | NVIDIA L4 (BF16 AMP) | **`4.19 MB`** (`0.75 BPW`) |
| **v10 (`FP32` A/B + SFT2)** | `768 × 6 × 4` (`16k` vocab, `~170M` eff.) | Same **`1.0B` tok** FP32 base | Skipped QAT + `1.5k` SFT1 (and `1.5k` SFT2 ablation) | 2× NVIDIA T4 (FP16 AMP) | `162 MB` (`32.0 BPW`) |

---

## Repository Structure

```text
src/
  littlebit.py        # LittleBitLinear (0.75 BPW), sign_ste, FP32 RMSNorm, Dual-SVID + 5-step ALS
  loop_check.py       # FP32 inter-loop anti-drift check (tanh clamp + gates + RMSNorm)
  block.py            # RecursiveExpertBlock (SDPA + DirectML mask + clone_as_expert)
  model.py            # LittleBitRecursiveLM, progressive deep supervision, FP32->LittleBit conversion
  streaming_data.py   # Resilient HF streaming pretrain + SQuAD v2/Dolly/SmolTalk/GSM8K/Search SFT
  web_search.py       # Zero-API-key DuckDuckGo Instant + Wikipedia REST search for <|search|>
  prompting.py        # Token-budgeted multi-turn chat prompt encoder
  bench_stats.py      # Wilson & bootstrap 95% CIs, paired McNemar/bootstrap tests, strict rules
  tokenizer.py        # Byte-level BPE tokenizer with <|search|> / <|context|> preservation
scripts/
  train_kaggle.py     # Multi-stage CUDA trainer (DDP, BF16/FP16 AMP, Self-Distillation QAT, SFT)
  benchmark.py        # Frozen LittleBit-Core-Bench v1.0 runner (420 items, --strict, --multi-seed)
  rescore.py          # Offline re-scorer for saved benchmark JSONs (95% CIs, strict, paired tests)
  generate_core_bench.py # Deterministic generator for benchmarks/littlebit_core_bench.json
  chat.py             # Interactive CLI with --web-search, /search, multi-turn history, --show-loops
  eval_gen.py         # Held-out generation checks (concepts, grounded, tools, math)
benchmarks/
  littlebit_core_bench.json  # Frozen v1.0 benchmark (420 items, verified 0 overlap)
  results/                   # Saved JSON benchmark reports (dummy, v7, v8, v9, v10)
tests/                       # 49 unit tests (DirectML, stats/CIs, prompting, retries, 0-overlap, search)
PROGRESS.md                  # Full chronological research & engineering log
```

---

## Pretrained Checkpoints (GitHub Releases)

Download the `v0.9` reference checkpoints (`d_model=512, n_blocks=2, K=4`, `6.2M` core params) from [Releases (`V0.9`)](https://github.com/mafe4118/SubBit-Recursive-Reasoning-Core/releases/tag/V0.9) and extract into the repository root:

| Archive | Description | Packed Core | `Core-Bench v1.0` |
| :--- | :--- | :---: | :---: |
| `littlebit-v9-0.75bpw.zip` | `v9` `0.75 BPW` (`300M` Distill QAT + `4k` SFT) + `tokenizer.json` | **`658 KB`** | **`40.8 / 100`** (`97.0%` Search F1) |
| `littlebit-v9-fp32.zip` | `v9` `32.0 BPW` FP32 (`500M` pretrain + `4k` SFT) + `tokenizer.json` | `24.3 MB` | `37.7 / 100` (`97.0%` Search F1) |
| `littlebit-v9-fp32-base-500m.zip` | Raw `500M`-token pre-SFT FP32 base (`val_ppl=21.27`) + `tokenizer.json` | `24.3 MB` | Pre-SFT base (`100/100` Rec. Health) |

---

## Quickstart

### Run the Test Suite (49 Tests)
```bash
pytest -q tests/
```

### Interactive Chat with Live Web Search (Zero API Keys)
```bash
python scripts/chat.py \
  --checkpoint checkpoints_v9/littlebit_chat/checkpoint.pt \
  --tokenizer checkpoints_v9/tokenizer.json \
  --web-search --show-search-context --show-loops
```

### Run Frozen `LittleBit-Core-Bench v1.0`
```bash
python scripts/benchmark.py \
  --checkpoint checkpoints_v9/littlebit_chat/checkpoint.pt \
  --tokenizer checkpoints_v9/tokenizer.json \
  --label my-model \
  --compare benchmarks/results/v9_distill300m.json \
  --out benchmarks/results/my_model.json
```

---

## Limitations
- **Single-seed runs & token asymmetry**: `LoopCheck` (`2.43` vs `2.55` PPL) and both `v9`/`v10` (`0.75 BPW` vs `FP32`) are single-seed experiments; the `0.75 BPW` checkpoints also received `+300M` extra self-distillation tokens during Stage 2 QAT compared to the FP32 controls.
- **Absolute perplexity gap under compression**: Even after `300M` distilled QAT tokens, `0.75 BPW` trails FP32 in raw language-modeling perplexity (`v9`: `37.55` vs `21.27`; `v10`: `26.73` vs `15.36` on `val_tokens`).
- **Near-zero closed-book arithmetic**: `v9` scored `0/40` and `v10` scored `0/40` (`0.75 BPW`) to `1/40` (`FP32`) on benchmark arithmetic; BPE multi-digit tokenization and 2-digit scratchpad errors point toward explicit `<|calc|>` tool routing for `v11`.
- **Small benchmark sample size & SFT trade-offs**: On 420 items, `v10-0.75BPW` (`44.9 [40.6, 49.0]`) vs `v9-0.75BPW` (`40.8 [36.7, 44.7]`) is borderline (`+4.1, p=0.060`), and `v10-FP32-SFT2` showed that adding grounded data without rebalancing reasoning data trades off Core Reasoning (`20 → 12`, `p=0.057` default / `p=0.035` strict). See [docs/BENCHMARK_V2_PLAN.md](docs/BENCHMARK_V2_PLAN.md) for the planned v2 practical benchmark.

---

## Roadmap
- **Phase 1–3 & `v10`** *(Done)*: `LittleBitLinear` (`0.75 BPW`), `LoopCheck`, native `K=4` recursive thinking, frozen `LittleBit-Core-Bench v1.0` + statistical rescorer (`95% CIs` & paired tests), live zero-key `--web-search`, token-budgeted multi-turn memory, and `0.75 BPW` vs `FP32` parity replicated at both `658 KB` (`v9`) and `4.19 MB` (`v10`).
- **Phase 4 / `v11`** *(Next)*: Benchmark v2 (end-to-end mocked search, long noisy contexts, efficiency harness), generalized `<|tool|>` calling (`<|search|>`, `<|calc|>`, MCP/UI actions) + OpenAI-compatible local server, and cloning `RecursiveExpertBlock` (`clone_as_expert()`) into specialized `~4.2 MB` domain experts (General Chat, Math/Logic, Grounded/Search, Coding, Action Router) behind a lightweight router.
- **Phase 5** *(Future)*: Adaptive Loop-2 early-exit inference + 1-bit bit-packed exporter (`~4.2 MB` core + INT8 vocab) for offline Android / PWA (WebAssembly/WebGPU) deployment.

---

## References & Prior Work

This project builds directly on prior sub-1-bit quantization and recurrent-depth Transformer research:
- **LittleBit**: Banseok Lee, Dongkyu Kim, Youngcheon You, Youngmin Kim (2025). *LittleBit: Ultra Low-Bit Quantization via Latent Factorization* (Samsung Research / NeurIPS 2025).
- **Universal Transformers**: Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (2018). *Universal Transformers* ([arXiv:1807.03819](https://arxiv.org/abs/1807.03819)).
- **Recurrent-Depth Latent Reasoning**: Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, Tom Goldstein (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)).

**What is original to this repository**: combining sub-1-bit latent factorization (`LittleBitLinear`) natively with weight-tied recursive loops and an FP32 inter-loop stability gate (`LoopCheck`) in a single from-scratch `RecursiveExpertBlock`, the frozen zero-overlap `LittleBit-Core-Bench v1.0` suite, the empirical SFT recursive-regression diagnosis, and verified AMD DirectML workarounds.

See [PROGRESS.md](PROGRESS.md) for the complete chronological experiment log and training curves.
