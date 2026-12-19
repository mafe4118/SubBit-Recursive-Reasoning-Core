# LittleBit Recursive LLM — Progress Log

> Living documentation tracking architecture, hardware findings, training runs, held-out evaluations, and next milestones.

## 1. Project Goal & Core Architecture
Train a tiny, English-speaking, natively recursive LLM from scratch with minimal quality loss, built around an expert-ready core block (`RecursiveExpertBlock`) that can be cloned and specialized into domain experts.

- **Sub-1-Bit Linear Core** ([src/littlebit.py](src/littlebit.py)): `LittleBitLinear` stores low-rank latent factors $U, V$ binarized via zero-safe Straight-Through Estimator (`sign_ste`), paired with FP32 multi-scale compensation vectors (`s_row`, `s_lat`, `s_col`).
- **Native Recursive Thinking** ([src/block.py](src/block.py)): `RecursiveExpertBlock` runs `K=4` recurrent thinking loops over the hidden state with learned step embeddings (`step_embed`) and real-valued RoPE.
- **Inter-Loop Anti-Drift Check** ([src/loop_check.py](src/loop_check.py)): `LoopCheck` runs in FP32 between every loop iteration using `tanh` outlier clamping, learned update/anchor gates (`alpha`, `beta`), and `RMSNorm` to prevent quantization rounding errors from compounding across loops.
- **Model & Data Pipeline**: [src/model.py](src/model.py) (`LittleBitRecursiveLM`), [src/tokenizer.py](src/tokenizer.py) (4,096-vocab Byte-Level BPE), [src/data.py](src/data.py) (`TinyStories`), [src/chat_data.py](src/chat_data.py) (`SmolTalk`, `Alpaca`, synthetic arithmetic, core chat).

---

## 2. Hardware & DirectML Engineering Notes
- **Machine**: Windows 11 Pro, AMD Ryzen 5 3600 (6C/12T), 16 GB RAM, **AMD Radeon RX 6600** (RDNA 2 / `gfx1032`, 8 GB VRAM).
- **ROCm vs DirectML**: Official Windows ROCm 7.x PyTorch wheels target RDNA 3/4 and fault (`0xC0000005`) on `gfx1032`. Using `torch-directml` (`torch==2.4.1`, `torch-directml==0.2.5.dev240914`) in `.venv` runs cleanly on the RX 6600 (**2.49x speedup** over CPU on `RecursiveExpertBlock`).
- **Critical DirectML Fixes Discovered & Verified**:
  1. **Early Backend Registration**: `get_device("directml")` must be called before the first `.backward()` so `PrivateUse1` is registered before PyTorch's autograd engine initializes.
  2. **4D `torch.triu` Bug**: `torch.triu` on a 4D `(1, 1, T, T)` tensor silently returns all zeros on DirectML. Fixed by building the 2D mask on CPU and caching it per `(seq_len, device, dtype)` (verified by `test_causal_no_future_leakage`).
  3. **Weight-Untying Bug**: `model.to(device)` on DirectML unties `tok_emb.weight` and `lm_head.weight`. Fixed by keeping them explicitly untied and saving CPU `state_dict` tensors (verified by `test_checkpoint_save_reload_parity`).
  4. **Optimizer Stability**: Use `torch.optim.AdamW(..., foreach=False, fused=False)` rather than custom in-place `DirectMLAdamW` (which hit intermittent GPU NaNs past ~57 steps).
  5. **`dropout` + `label_smoothing`**: Combining `dropout=0.1` with `label_smoothing=0.05` caused a step-54 NaN on DirectML; `dropout=0.1` with `label_smoothing=0.0` is stable.
  6. **`ignore_index=-100` Cross-Entropy Bug**: DirectML's `F.cross_entropy(..., ignore_index=-100)` overflows/NaNs on large `(2560, 8192)` SFT tensors with >70% masked tokens. Fixed in [src/model.py](src/model.py) by filtering valid positions via `index_select` before `F.cross_entropy`.
  7. **Grad-Norm Finiteness Guard**: A single non-finite backward pass causes `clip_grad_norm_` to multiply weights by `NaN`. Skipping `optimizer.step()` whenever `not torch.isfinite(total_norm)` keeps long DirectML runs clean.

---

## 3. Versioned Run Log

| Run | Purpose / Config | Core Size & BPW | Val Loss (PPL) | Loop `norm_ratio` | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Phase 3 (`fp32`)** | 300 steps baseline (`d_model=256`, pre-triu fix) | `3,136.00 KB` (`32.0`) | `0.3417` (`1.41`) | `1.000–1.007` | Pre-triu fix (4D `triu` leaked future tokens) |
| **Phase 3 (`littlebit_no_check`)** | 300 steps ablation without `LoopCheck` | `70.40 KB` (`0.5005` bin) | `0.9353` (`2.55`) | `0.948–3.111` | Hidden norm ballooned 5x (`16.10 -> 80.71`) |
| **Phase 3 (`littlebit_check`)** | 300 steps ablation with `LoopCheck` | `70.40 KB` (`0.5005` bin) | `0.8868` (`2.43`) | `1.000–1.002` | `LoopCheck` kept norm rock-steady |
| **v2 Stage 1 + 2** | `d_model=256`, 2,000 TinyStories + 800 Dolly SFT | `70.40 KB` (`0.5005` bin) | S1 `2.8839` (`17.88`) / S2 `4.7395` reloaded | `1.000–1.003` | Trained before weight-untying fix |
| **v3 Stage 1 + 2** | `d_model=384`, chat-aware BPE, 2,500 S1 + 1,500 SmolTalk S2 | `139.83 KB` (`0.5009` bin) | S1 `2.8469` (`17.24`) / S2 `0.7820` (`2.19`) | `0.993–1.001` | Exact reload parity (`0.7820`); clean English chat |
| **v4 Stage 1 + 2** | Continue S1 to 5,000 steps + 2,000 SFT (20x core upsample) | `139.83 KB` (`0.5009` bin) | S1 `2.6930` (`14.78`) / S2 `0.6029` (`1.83`) | `0.995–1.001` | Fixed multi-turn `<\|eos\|>`; memorized 20x core prompts |
| **v5 Stage 2 (Anti-Mem)** | `data_v5` (8,772 train / 461 val, **0x upsample**, holdout-clean), `dropout=0.1`, 1,200 steps, best-ckpt | `139.83 KB` (`0.5009` bin) | Best step 1000: `0.9675` (`2.63`) / Reload `1.0006` (`2.72`) | `0.994–1.001` | Zero memorization; fluent English, weak unseen math |
| **v6 Stage 1 + 2 (Concept Core)** | `n_blocks=2, d_model=384, K=3`, 8,192 vocab, 14.6M SimpleWiki+FineWeb-Edu+SmolTalk (3,500 S1 + 1,600 S2) | `279.66 KB` (`0.5009` bin) | S1 `4.3392` (`76.65`) / S2 Best step 1400: `3.3152` (`27.53`) | `0.983–1.016` | **7/8 held-out concepts** (loose 1-kw); zero upsampling |
| **v7 (FP32 → Dual-SVID QAT → SFT)** | `n_blocks=2, d_model=384, K=4`, 4,096 vocab, 15.9M tokens: 6k FP32 → 2k QAT (`0.75` BPW) → 1.8k Grounded+Chat SFT | `389.93 KB` (`0.7489` bin / `0.9026` tot) | S1 FP32 `3.4480` (`31.44`) / QAT `3.7398` (`42.09`) / SFT `2.5146` (`12.36`) | `0.999–1.006` | Un-damped `LoopCheck` (`cos_sim=[0.883, 0.979]`); **6/6 grounded concepts** |
| **v8-500M (Kaggle T4 x2 Baseline)** | `n_blocks=2, d_model=512, K=4`, 8,192 vocab: 500M FP32 (`7,630` steps) → ~92M CE QAT (`1,400/1,526` steps, `0.75` BPW) → 3k Chat/Tool SFT (pre-upgrade bundle) | `657.92 KB` (`0.7499` bin / `0.8657` tot) | S1 FP32 `3.0572` (`21.27`) / QAT `3.6798` (`39.64`) / SFT `2.7421` (`15.52` @900) | `0.999–1.120` | Pre-SFT Recursive Health **`100.0/100`** (`loop_ppls=[228.34→117.77]`, `-48.4%`); SFT without `deep_sup` broke Loops 3–4 (`0.0/100`) |
| **v9-distill300M (Kaggle Commit)** | Same 500M FP32 teacher → **300M Self-Distillation QAT** (`--distill-alpha 0.5 --deep-sup 0.2`, `4,578` steps) → **4k Fixed Upgraded SFT** (`deep_sup=0.2`, `15%` prose replay, SQuAD v2, GSM8K/math, ~1k `<\|search\|>`, 600 multi-turn recall) | `657.92 KB` (`0.7499` bin / `0.8657` tot) | QAT `3.6256` (`37.55`, `loop_ppls=[46.87→32.60]`) / SFT `1.8439` (`6.32`, `prose_loop_ppls=[69.99→50.85]`) | `0.999–1.134` | **Core Score `14.8 → 40.8` (+26.0)**; **Tool F1 `97.0%`** (`49/50` search, `48/50` no-search); **Name-Swap `84%/96%`**; **Multi-Turn `2 → 22`** |
| **v9-FP32-SFT (Controlled A/B)** | Same 500M FP32 base → **skip Stage 2 QAT** → identical **4k Fixed Upgraded SFT** (isolates `32.0 BPW` vs `0.75 BPW`) | `24,320.00 KB` (`32.0` bin) | SFT `1.3271` (`3.77`, overfit ~9 epochs; `prose_loop_ppls=[51.36→34.98]`) | `0.999–1.124` | **Core Score `37.7`** (vs `v9-0.75BPW` **`40.8`**!); proved **param count (`6.2M`), not `0.75 BPW`**, was the fluency bottleneck |
| **v10 (`0.75 BPW`, Colab L4 BF16)** | `n_blocks=6, d_model=768, n_heads=12, K=4`, 16,384 vocab (`42.5M` unique / `170M` effective core): 1.0B FP32 (`15,259` steps) → 300M Distill QAT (`4,578` steps, `0.75 BPW`) → 1.5k Clean SFT1 | **`4,287.02 KB` (`4.19 MB`)** (`0.7501` bin) | S1 FP32 `2.7317` (`15.36`, `loop_ppls=[26.40→16.79]`) / QAT `3.2857` (**`26.73`**, `[39.43→28.71]`) / SFT `1.1237` (`3.08`, `[43.25→34.78]`) | `0.999–1.091` | **Core `44.9 [40.6, 49.0]`** (strict `44.7`); Name-Swap **`96%/88%`**; Memory **`31.0`**; `5/8` closed concepts; parity with `162 MB` FP32 (`p=0.941`) at **38.7× smaller core** |
| **v10 (`FP32` A/B + SFT2, Kaggle T4 x2)** | Same 1.0B FP32 base → skip QAT → `1.5k` SFT1 (and `1.5k` SFT2 ablation with inline QA + scratchpad math) | `165,888.00 KB` (`162 MB`, `32.0` bin) | SFT1 `0.7644` (`2.15`, `[26.24→18.06]`) / SFT2 `0.793` (`2.21`) | `0.993–1.094` | SFT1: **Core `44.6 [40.4, 49.0]`**, **Tool `99.0%` F1**, **Rec Health `77.4`** (`0%` reg). SFT2: `44.7 [40.7, 48.8]` (`p=0.96` tie; invented `+20%`, reasoning `20→12`, `p=0.057` default / `p=0.035` strict) |

---

## 4. Frozen Benchmark & Held-Out Evaluations

### Frozen Custom Benchmark: `LittleBit-Core-Bench v1.0` (420 Questions, 0 Training Overlap)
Full raw outputs and per-question scores are tracked in [benchmarks/results/](benchmarks/results/):

| Metric | `dummy` | `v7-local` (`390 KB`) | `v8-500M` (`658 KB`) | `v9-FP32` (`24.3 MB`) | `v9-0.75BPW` (`658 KB`) | `v10-FP32` (`162 MB`) | `v10-FP32-SFT2` (`162 MB`) | **`v10-0.75BPW` (`4.19 MB`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Score (`95% CI`)** | `0.0` | `10.2 [7.0, 13.6]` *(3p)* | `14.8 [11.5, 18.1]` | `37.7 [33.9, 41.7]` | `40.8 [36.7, 44.7]` | `44.6 [40.4, 49.0]` | `44.7 [40.7, 48.8]` | **`44.9 [40.6, 49.0]`** |
| **Strict Core** | `0.0` | `10.2` | `14.8` | `37.5` | `40.8` | `44.2` | `44.4` | **`44.7`** |
| 1. Grounded Trust (120) | `0.0` | `20.8` | `33.3` | `43.3` | `48.3` | `46.7` | **`52.5`** | **`52.5`** |
|   - Name-Swap Common / Made-Up | `0% / 0%` | `44% / 36%` | `60% / 68%` | `60% / 72%` | `84% / 96%` | `64% / 60%` | `68% / 68%` | **`96% / 88%`** |
| 2. Tool Calibration (100) | `0.0` | `N/A` | `3.5` (`0/50`) | `82.0` (`97.0%`) | `78.5` (`97.0%`) | **`86.5`** (`99.0%`) | `85.5` (**`100.0%`**) | `81.5` (`98.0%`) |
| 3. Multi-Turn Memory (100) | `0.0` | `2.0` | `2.0` | `22.0` | `22.0` | `30.0` | **`31.0`** | **`31.0`** |
| 4. Core Reasoning (100) | `0.0` | `2.0` | `8.0` | `7.0` | `15.0` | **`20.0`** | `12.0` | `16.0` |
| **2-Way Log-Prob Choice Acc** | `N/A` | `74.9%` | `77.0%` | `76.7%` | **`77.6%`** | `74.0%` | `74.6%` | `75.5%` |
| **Diagnostic — Recursive Health** | `N/A` | `77.1` | `0.0` (`reg=17.1%`) | `0.0` (`reg=11.1%`) | `0.0` (`reg=3.1%`) | **`77.4`** (`0.0%`) | `78.5` (`0.0%`) | `22.6` (`+1.4%` L4) |
| **Saved Report** | [dummy](benchmarks/results/dummy_baseline.json) | [v7](benchmarks/results/v7_local.json) | [v8](benchmarks/results/v8_500m.json) | [v9-FP32](benchmarks/results/v9_fp32_sft.json) | [v9-0.75BPW](benchmarks/results/v9_distill300m.json) | [v10-FP32](benchmarks/results/v10_fp32.json) | [v10-SFT2](benchmarks/results/v10_fp32_sft2.json) | [v10-0.75BPW](benchmarks/results/v10_768x6.json) |

### Key Verified Engineering Findings
1. **SFT Recursive Regression (`v8` → `v9`)**:
   - Pre-SFT `v8` FP32 and `v8` `0.75 BPW` QAT both scored **`100.0/100`** on Recursive Health (`-41.2%` and `-48.4%` Loop 1→4 PPL reduction, 0 regressions).
   - Running SFT with `deep_supervision_weight=0.0` and zero prose replay crashed Recursive Health to `0.0/100` (`17.1%` regression on Loops 3–4).
   - Enabling `deep_sup=0.2` + `15%` general prose replay in `v9` cut regression `5.5×` (`3.1%`) and kept `val_tokens` strictly monotonic (`[69.99 → 50.85]`).
2. **SFT Epoch Overfitting (`v9`)**:
   - `4,000` SFT steps (`~9` epochs on ~28k rows) overfit SFT (`val=1.33` in FP32) and caused Loop 4 drift past step `1,500` (~3 epochs). Capped `v10` SFT to `1,500` steps at `lr=1e-4`.
3. **Controlled `0.75 BPW` vs `32.0 BPW` Parity (`v9`)**:
   - At **37× smaller core size** (`658 KB` vs `24.3 MB`), `v9-0.75BPW` beat `v9-FP32` on the benchmark (`40.8` vs `37.7`), proving parameter count (`6.2M` core params) — not sub-1-bit compression — was the coherence bottleneck.

---

## 5. Quick-Reference Commands

**Run full test suite (49 tests):**
```bash
pytest -q tests/
```

**Re-score saved benchmark reports with 95% CIs & strict scoring:**
```bash
python scripts/rescore.py benchmarks/results/*.json --table --strict
```

**Interactive chat (with live zero-key web search & loop telemetry):**
```bash
python scripts/chat.py --checkpoint checkpoints_v9/littlebit_chat/checkpoint.pt --tokenizer checkpoints_v9/tokenizer.json --web-search --show-loops
```

**Run frozen LittleBit-Core-Bench v1.0:**
```bash
python scripts/benchmark.py --checkpoint checkpoints_v9/littlebit_chat/checkpoint.pt --tokenizer checkpoints_v9/tokenizer.json --label v9-distill300M --out benchmarks/results/v9_distill300m.json
```

**Run held-out generalization eval:**
```bash
python scripts/eval_gen.py --checkpoint checkpoints_v9/littlebit_chat/checkpoint.pt --tokenizer checkpoints_v9/tokenizer.json
```

---

## 6. Current & Upcoming Milestones
- **v10 (`768×6`, `K=4`, `16,384` vocab — Completed)**:
  - Finished 1.0B FP32 pretrain (`val_ppl=15.36`), 300M Self-Distillation QAT (`0.75 BPW`, `4.19 MB` core, `val_ppl=26.73`), and controlled `FP32` vs `0.75 BPW` SFT1 (`44.6` vs `44.9`, `p=0.941`) + SFT2 ablation (`44.7`, `p=0.96`).
  - Added statistical benchmark rescorer (`src/bench_stats.py`, `scripts/rescore.py`) and token-budgeted multi-turn chat history (`src/prompting.py`).
  - **Cloud GPU Economics Verified**: Timed `768×6` BF16 throughput across Colab L4 (`2.73 CU/hr`, `12.7k` pretrain / `5.95k` QAT = `97.7 CU`, `35.8h`), A100-40GB (`9.59 CU/hr`, `51.0k` pretrain / `18.5k` QAT = `95.5 CU`, `9.95h`), and A100-80GB ("G4", `13.10 CU/hr`, `60.0k` pretrain = `~110 CU`). **Optimal hybrid pipeline for `v11`**: A100-40GB for 1B Pretrain (`5.45h`, `52.3 CU`) + free Kaggle T4 x2 (`bs=4, grad_accum=16`) for 300M QAT & SFT (`0 CU`).
- **Phase 4 / `v11` (Next)**: Benchmark v2 ([docs/BENCHMARK_V2_PLAN.md](docs/BENCHMARK_V2_PLAN.md)), generalized `<|tool|>` calling (`<|search|>`, `<|calc|>`, MCP/UI actions) + OpenAI-compatible local server, and cloning `RecursiveExpertBlock` (`clone_as_expert()`) into specialized `~4.2 MB` domain experts behind a lightweight router.
- **Phase 5 (On-Device Phone Export)**: Adaptive Loop-2 early-exit inference + 1-bit bit-packed core (`~4.2 MB`) + INT8 embeddings for offline Android / PWA (WebAssembly/WebGPU) deployment.
