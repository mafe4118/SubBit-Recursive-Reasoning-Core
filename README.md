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

### 3. `0.75 BPW` vs `32.0 BPW` Comparison (`v9`)
To investigate whether sub-1-bit compression or parameter count (`d_model=512, n_blocks=2` = `6.2M` core params) was the main driver of open-ended fluency limits, we ran the same 500M FP32 base and 4k SFT recipe with and without Stage 2 `0.75 BPW` compression on our frozen, zero-overlap 420-question benchmark (**LittleBit-Core-Bench v1.0**):

| Model | Core Size & BPW | Core Score | Grounded Trust | Name-Swap (Common / Made-Up) | Tool Calibration (`F1`) | Multi-Turn Memory | Core Reasoning | 2-Way Log-Prob Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy` (`"The answer is 2."`) | `0 KB` | `0.0` | `0.0` | `0% / 0%` | `0.0` (`0%`) | `0.0` | `0.0` | `N/A` |
| `v7-local` (16M tok, DirectML) | `390 KB` (`0.75`) | `10.2` *(3p)* | `20.8` | `44% / 36%` | `N/A` | `2.0` | `2.0` | `74.9%` |
| `v8-500M` (CE QAT + old SFT) | `658 KB` (`0.75`) | `14.8` | `33.3` | `60% / 68%` | `3.5` (`0%`) | `2.0` | `8.0` | `77.0%` |
| **`v9-0.75BPW` (300M Distill QAT + fixed SFT)** | **`658 KB` (`0.75`)** | **`40.8`** | **`48.3`** | **`84% / 96%`** | `78.5` (**`97.0%`**) | **`22.0`** | **`15.0`** | **`77.6%`** |
| `v9-FP32` (same 500M + same SFT, no QAT) | `24,320 KB` (`32.0`) | `37.7` | `43.3` | `60% / 72%` | **`82.0`** (**`97.0%`**) | **`22.0`** | `7.0` | `76.7%` |
| `v10` (`768×6`, `K=4`, `1.0B` tok — *training*) | `~4.5 MB` (`0.75`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

**Takeaway**: At **37× smaller core size**, `v9-0.75BPW` scored `40.8` vs `v9-FP32`'s `37.7` (with identical `97.0%` search F1 and `22.0` multi-turn memory). This is a **single-seed** comparison and is **not** fully token-matched (`v9-0.75BPW` received `+300M` extra self-distillation tokens during Stage 2 QAT, whereas `v9-FP32` went straight from 500M pretrain to SFT). Even so, the fact that full 32-bit FP32 still drifted in open-ended chat and scored `0%` on arithmetic strongly **suggests** that parameter count (`6.2M` core params) — not just `0.75 BPW` compression — is a primary bottleneck. This motivated scaling `v10` to `d_model=768, n_blocks=6, K=4` (`~42.5M` unique / `~170M` effective core params, `~4.5 MB` packed at `0.75 BPW`).

### 4. SFT Recursive Regression Discovery
Running chat SFT with `deep_supervision_weight=0.0` and no prose replay caused Loops 3 & 4 to regress on general English prose (`Recursive Health: 100.0 → 0.0`, `17.1%` regression). Enabling `deep_sup=0.2` + `15%` general prose replay cut regression `5.5×` (`17.1% → 3.1%`) and kept `val_tokens` strictly monotonic; capping SFT at ~2–3 epochs (`1,500` steps) prevents late-epoch overfitting.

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
| **v10** *(in progress)* | `768 × 6 × 4` (`16k` vocab, `~170M` eff.) | `FineWeb-Edu` + `SimpleWiki` + `SmolTalk`, **`1.0B` tok** | **`300M` tok** Self-Distillation QAT + `1.5k` Clean SFT (Dolly + SQuAD sentence QA + entity `<\|search\|>`) | NVIDIA L4 (BF16 AMP) | `~4.5 MB` (`0.75 BPW`) |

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
  tokenizer.py        # Byte-level BPE tokenizer with <|search|> / <|context|> preservation
scripts/
  train_kaggle.py     # Multi-stage CUDA trainer (DDP, BF16/FP16 AMP, Self-Distillation QAT, SFT)
  benchmark.py        # Frozen LittleBit-Core-Bench v1.0 runner (420 items, 0 training overlap)
  generate_core_bench.py # Deterministic generator for benchmarks/littlebit_core_bench.json
  chat.py             # Interactive CLI with --web-search, /search, and --show-loops
  eval_gen.py         # Held-out generation checks (concepts, grounded, tools, math)
benchmarks/
  littlebit_core_bench.json  # Frozen v1.0 benchmark (420 items, verified 0 overlap)
  results/                   # Saved JSON benchmark reports (dummy, v7, v8, v9, v9-fp32)
tests/                       # 26 unit tests (DirectML parity, causal mask, retries, 0-overlap, web search)
PROGRESS.md                  # Full chronological research & engineering log
```

---

## Pretrained Checkpoints (GitHub Releases)

Download the `v0.9` reference checkpoints (`d_model=512, n_blocks=2, K=4`, `6.2M` core params) from [Releases (`v0.9`)](https://github.com/mafe4118/SubBit-Recursive-Reasoning-Core/releases/tag/v0.9) and extract into the repository root:

| Archive | Description | Packed Core | `Core-Bench v1.0` |
| :--- | :--- | :---: | :---: |
| `littlebit-v9-0.75bpw.zip` | `v9` `0.75 BPW` (`300M` Distill QAT + `4k` SFT) + `tokenizer.json` | **`658 KB`** | **`40.8 / 100`** (`97.0%` Search F1) |
| `littlebit-v9-fp32.zip` | `v9` `32.0 BPW` FP32 (`500M` pretrain + `4k` SFT) + `tokenizer.json` | `24.3 MB` | `37.7 / 100` (`97.0%` Search F1) |
| `littlebit-v9-fp32-base-500m.zip` | Raw `500M`-token pre-SFT FP32 base (`val_ppl=21.27`) + `tokenizer.json` | `24.3 MB` | Pre-SFT base (`100/100` Rec. Health) |

---

## Quickstart

### Run the Test Suite (26 Tests)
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
- **Single-seed runs & small ablations**: `LoopCheck` (`2.43` vs `2.55` PPL) and `v9` (`0.75 BPW` vs `FP32`) are single-seed experiments; `v9-0.75BPW` also saw `+300M` extra self-distillation tokens during Stage 2 QAT compared to `v9-FP32`.
- **Absolute perplexity gap under compression**: Even after `300M` distilled QAT tokens, `0.75 BPW` (`37.55` val PPL / `117.77` benchmark-passage PPL) remains substantially behind FP32 (`21.27` / `63.96`) in raw language-modeling perplexity.
- **0% arithmetic accuracy**: Every checkpoint through `v9` (including `v9-FP32`) scored `0 / 40` on `LittleBit-Core-Bench v1.0` arithmetic and `0 / 10` on held-out addition.
- **Post-SFT recursive regression**: While `deep_sup=0.2` + `15%` prose replay kept `val_tokens` strictly monotonic during `v9` SFT and cut benchmark-passage regression `5.5×` (`17.1% → 3.1%`), post-SFT `Recursive Health` on the 12 short benchmark passages still scored `0.0 / 100` (`loop_ppls=[141.6, 131.6, 135.5, 135.7]`).
- **Open-ended fluency at `6.2M` core params**: Both `v9-0.75BPW` and `v9-FP32` still hallucinate or drift in unconstrained English chat, motivating the `v10` scale-up (`~42.5M` unique / `~170M` effective core params).

---

## Roadmap
- **Phase 1–3** *(Done)*: `LittleBitLinear` (`0.75 BPW`), `LoopCheck`, native `K=4` recursive thinking, frozen `LittleBit-Core-Bench v1.0`, live zero-key `--web-search`, and `0.75 BPW` vs `FP32` comparison.
- **v10** *(In Progress on NVIDIA L4 BF16)*: Scale core to `d_model=768, n_blocks=6, K=4` (`~170M` effective params → `~4.5 MB` packed at `0.75 BPW`) on `1.0B` tokens + 300M Self-Distillation QAT + 1.5k clean SFT.
- **Phase 4** *(Next)*: Clone `RecursiveExpertBlock` (`clone_as_expert()`) into specialized `~4.5 MB` domain experts (General Chat, Math/Logic, Grounded/Search, LittleBit Lab Copilot) behind a lightweight router.
- **Phase 5** *(Future)*: 1-bit bit-packed inference exporter (`~4.5 MB` core + INT8 vocab) for offline Android / PWA (WebAssembly/WebGPU) deployment.

---

## References & Prior Work

This project builds directly on prior sub-1-bit quantization and recurrent-depth Transformer research:
- **LittleBit**: Banseok Lee, Dongkyu Kim, Youngcheon You, Youngmin Kim (2025). *LittleBit: Ultra Low-Bit Quantization via Latent Factorization* (Samsung Research / NeurIPS 2025).
- **Universal Transformers**: Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (2018). *Universal Transformers* ([arXiv:1807.03819](https://arxiv.org/abs/1807.03819)).
- **Recurrent-Depth Latent Reasoning**: Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, Tom Goldstein (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* ([arXiv:2502.05171](https://arxiv.org/abs/2502.05171)).

**What is original to this repository**: combining sub-1-bit latent factorization (`LittleBitLinear`) natively with weight-tied recursive loops and an FP32 inter-loop stability gate (`LoopCheck`) in a single from-scratch `RecursiveExpertBlock`, the frozen zero-overlap `LittleBit-Core-Bench v1.0` suite, the empirical SFT recursive-regression diagnosis, and verified AMD DirectML workarounds.

See [PROGRESS.md](PROGRESS.md) for the complete chronological experiment log and training curves.
