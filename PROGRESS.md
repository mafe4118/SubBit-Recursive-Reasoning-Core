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
| **v10 (`768×6`, Colab L4 BF16)** | `n_blocks=6, d_model=768, n_heads=12, K=4`, 16,384 vocab (`42.5M` unique / `170M` effective core): 1.0B FP32 (`15,259` steps, BF16) → 300M Distill QAT (`0.75 BPW`) → 1.5k Clean SFT (Dolly + SQuAD sentence QA + entity `<\|search\|>`) | `~4.5 MB` target (`0.75` bin) | *In progress*: step 400 `179.04` → 800 `76.66` → 1200 `48.74` → 1600 `39.55` (`-39.2%` loop gain) | *In progress* | Google Drive auto-save/resume every 400 steps; `12,750 tok/s` on L4 BF16 |

---

## 4. Held-Out Generalization Evaluation (`scripts/eval_gen.py`)
Evaluated on **8 unseen English chat prompts** and **10 unseen addition prompts** (`(a + b) % 5 == 0`, strictly excluded from v5 training):

| Checkpoint | Held-Out Math | Avg Distinct-2 | Loop `norm_ratio` | Report |
| :--- | :---: | :---: | :---: | :--- |
| **v4** (`checkpoints_v4/littlebit_chat`) | `1 / 10` | `1.000` | `[0.995, 1.001]` | [checkpoints_v4/littlebit_chat/eval_gen.json](checkpoints_v4/littlebit_chat/eval_gen.json) |
| **v5** (`checkpoints_v5/littlebit_chat`) | `0 / 10` | `0.993` | `[0.994, 1.001]` | [checkpoints_v5/littlebit_chat/eval_gen.json](checkpoints_v5/littlebit_chat/eval_gen.json) |
| **v6** (`checkpoints_v6/littlebit_chat`) | `1 / 10` (Concepts: **`7 / 8`** loose) | `1.000` | `[0.983, 1.016]` | [checkpoints_v6/littlebit_chat/eval_gen.json](checkpoints_v6/littlebit_chat/eval_gen.json) |
| **v7** (`checkpoints_v7/littlebit_chat`) | `0 / 10` (Closed: `1 / 8`, **Grounded: `6 / 6`** strict >=2 kw) | `0.979` | `[0.999, 1.006]` (`cos_sim=[0.883, 0.979]`) | [checkpoints_v7/littlebit_chat/eval_gen.json](checkpoints_v7/littlebit_chat/eval_gen.json) |
| **v8-500M** (`checkpoints_v8/littlebit_chat`) | `0 / 10` (Closed: **`4 / 8`**, Grounded: `0 / 6`, Tool: `0 / 5`) | `0.996` | `[0.999, 1.120]` (`cos_sim=[0.859, 0.990]`) | [checkpoints_v8/littlebit_chat/eval_gen.json](checkpoints_v8/littlebit_chat/eval_gen.json) |

### Frozen Custom Benchmark: `LittleBit-Core-Bench v1.0` (420 Questions, 0 Training Overlap)

| Metric | `dummy` | `v7-local` (`390 KB`) | `v8-500M` (`658 KB`) | `v9-distill300M` (`658 KB`) | Delta (`v9` vs `v8`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Core Score (Active Pillars)** | `0.0` | `10.2` (3 pillars) | `14.8` (4 pillars) | **`40.8`** (4 pillars) | **`+26.0`** |
| **Head-to-Head (3 Common Pillars)** | `0.0` | `10.2` | `17.6` | **`31.3`** | **`+13.7`** |
| 1. Grounded Trust (120) | `0.0` | `20.8` (`25/120`) | `33.3` (`40/120`) | **`48.3`** (`58/120`) | **`+15.0`** |
|   - Name-Swap Common / Made-Up (Toby/Dorvik) | `0% / 0%` | `44% / 36%` | `60% / 68%` | **`84% / 96%`** | `+24% / +28%` |
| 2. Tool Calibration (100) | `0.0` | `N/A` (no `<\|search\|>`) | `3.5` (`0/50` search, `7/50` ans) | **`78.5`** (`49/50` search, `48/50` no-search, `F1=97.0%`) | **`+75.0`** |
| 3. Multi-Turn Memory (100) | `0.0` | `2.0` (`2/100`) | `2.0` (`2/100`) | **`22.0`** (`22/100`) | **`+20.0`** |
| 4. Core Reasoning (100) | `0.0` | `2.0` (`2/100`) | `8.0` (`8/100`) | **`15.0`** (`15/100`) | **`+7.0`** |
| **2-Way Log-Prob Choice Acc (335)** | `N/A` | `74.9%` (`251/335`) | `77.0%` (`258/335`) | **`77.6%`** (`260/335`) | `+0.6%` |
|   - Name-Swap Common / Made-Up LP | `N/A` | `96% / 100%` | `100% / 100%` | **`100% / 100%`** | `0% / 0%` |
| **Diagnostic — Recursive Health (Post-SFT)** | `N/A` | `77.1` | `0.0` (`reg=17.1%`) | `0.0` (`reg=3.1%`, `val_tokens` strictly monotonic `[69.99→50.85]`) | Regression cut `5.5×` |

**Critical Finding (SFT Recursive Regression)**:
- `checkpoints_v8/fp32/best.pt`: Recursive Health = **`100.0/100`** (`loop_ppls=[108.71, 71.42, 65.01, 63.96]`, `-41.2%`, 0 regressions).
- `checkpoints_v8/littlebit_qat/best.pt` (658 KB, 0.75 BPW): Recursive Health = **`100.0/100`** (`loop_ppls=[228.34, 139.64, 122.97, 117.77]`, `-48.4%`, 0 regressions).
- `checkpoints_v8/littlebit_chat/checkpoint.pt` (post-SFT): Recursive Health = **`0.0/100`** (`loop_ppls=[298.41, 235.74, 258.90, 277.75]`, Loops 3 & 4 regressed).
- **Root Cause**: `run_sft()` called `model(x, targets=y)` with `deep_supervision_weight=0.0` and zero general-prose replay for 3,000 steps. Next run fix: enable `deep_supervision_weight=0.2` in `run_sft()` + mix ~15% prose replay + use the upgraded SFT dataset (SQuAD v2, GSM8K/math, 40 diverse `<|search|>` templates) + 400M Self-Distillation QAT (`--distill-alpha 0.5`).

**Key Takeaway**: Removing 20x upsampling eliminated 1-to-1 lookup memorization and kept `LoopCheck` stable, while confirming that a single **139.83 KB** (`0.5009` BPW) block needs either broader Stage 1 pretraining or **Phase 4 specialized expert blocks** (e.g., an Arithmetic/Reasoning Expert routed alongside the English Chat Expert) to solve unseen math reliably.

---

## 5. Quick-Reference Commands

**Run full test suite (26 tests):**
```bash
pytest -q tests/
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

## 6. Next Milestones (v8 Kaggle T4 x2 Pipeline Ready)
- **v8 Bug Audit & CUDA AMP/DDP Fixes Completed**:
  - Cleaned duplicated code in [src/chat_data.py](src/chat_data.py) and fixed the uncapped `smol_added` loop bug.
  - Added `torch.amp.autocast("cuda", enabled=False)` around `RMSNorm` and `LoopCheck`, FP32 scaling with FP16 Tensor Core matmuls in `LittleBitLinear`, native CUDA `F.scaled_dot_product_attention`, native `F.cross_entropy(..., ignore_index=-100)` on CUDA/CPU (keeping `index_select` strictly for DirectML), and progressive `deep_supervision_weight=0.2`.
  - Upgraded `LittleBitLinear.from_linear` with 5-step alternating least-squares (ALS) scale refinement.
  - Built [src/streaming_data.py](src/streaming_data.py) (DDP-sharded streaming `FineWeb-Edu` + `SimpleWiki` + `SmolTalk`, plus `SQuAD` reading comprehension + `<|search|>...<|/search|>` tool-readiness SFT) and [scripts/train_kaggle.py](scripts/train_kaggle.py) (`T4 x2` DDP + FP16 AMP + `GradScaler`).
  - Target v8 core (`d_model=512, n_heads=8, n_blocks=2, num_loops=4, 0.75 BPW`): **657.92 KB** packed (`0.7499` binary BPW / `0.8657` total BPW).
  - Packaged [littlebit_kaggle_bundle.zip](littlebit_kaggle_bundle.zip) (`51.7 KB`) + [kaggle/train_littlebit_t4x2.ipynb](kaggle/train_littlebit_t4x2.ipynb).
- **Phase 4 (After Kaggle v8)**: Clone the saturated v8 core into specialized domain experts behind a lightweight router.
- **Phase 5 (Future — On-Device Phone Export)**: Pack binary 1-bit `U, V` core (`658 KB`) + INT8 embeddings (`~8.4 MB`) into a `~9.6 MB` inference bundle for Android APK / PWA (WASM/WebGPU) / CoreML with live `<|search|>` support.
