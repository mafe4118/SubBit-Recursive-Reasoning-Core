# Training Diagnosis: what limited `v10`, and what to fix before `v11`

> Claude, 2026-12-19. Measured on saved checkpoints (CPU, 40 sequences of 512 tokens per cell, ±0.04–0.05 nats).
> "Unseen" = FineWeb-Edu documents from the last `sample-10BT` file, which no run has reached.
> The `v10` FP32 base was not available locally, so `v10` rows use the SFT1 checkpoints (SFT adds ~0.07 nats on prose).

## Short answer

FP32 pretraining is not broken. It lands about where published scaling laws put a model this size after 1B tokens.
Another 1B tokens on the same recipe should gain **~0.10 nats**. The `0.75 BPW` step currently loses **~0.55 nats**.
Do not buy the second 1B until the items below are tested.

## Findings

### 1. Quantization costs about 5x more than another 1B tokens would gain
| Unseen FineWeb-Edu | loss (nats) | ppl | bits/char |
| :--- | :---: | :---: | :---: |
| `v8` FP32 base (6.2M core, 500M tok) | 3.229 | 25.3 | 1.192 |
| `v10` FP32 SFT1 (42.5M core, 1B tok) | 3.224 | 25.1 | **1.083** |
| `v10` `0.75 BPW` SFT1 | 3.769 | 43.3 | 1.266 |

Compare models with **bits/char**: `v8` and `v10` have different tokenizers, so their loss and ppl are not comparable.
- The gap is **+0.545 nats** on unseen text, the same as in the training logs (`2.7317 -> 3.2857`).
- The finished `v10` `0.75 BPW` model predicts unseen text slightly worse than the much smaller `v8` FP32 base.
- [Looped scaling law](https://arxiv.org/abs/2604.21106) (r=4 fit, FineWeb-Edu): 42.5M params, 1B -> 2B tokens = `2.78 -> 2.68`.
  Sanity check: it predicts 2.79 for their 40.2M / 955M-token run, which measured 2.793.
- [Scaling Laws for Precision](https://arxiv.org/abs/2411.04330): damage from *post-training* quantization grows as the
  model sees more data, so a better FP32 model can lose more when quantized. We use QAT, so this is a warning, not proof.

**Where it is lost** (16 sequences, no retraining): cutting to the `0.75 BPW` rank alone costs `3.228 -> 3.595`.
At `1.0 BPW` rank it is `3.376`, at `1.5 BPW` `3.233` (almost free). Binarizing then takes loss to ~`6.0` at either size, and
QAT recovers it to `3.775`. So the rank limit is a real floor at 0.75, and whether QAT does better at 1.0–1.5 must be trained to know.

### 2. One tiny dataset is repeated ~79 times
10% of documents come from SmolTalk `everyday-conversations`, which has only **2,260** rows.
| Source | share of tokens | passes in 1B tokens |
| :--- | :---: | :---: |
| FineWeb-Edu | 78.0% | 0.13 |
| Simple Wikipedia (241,787 articles) | 18.8% | 1.5 |
| SmolTalk everyday | 3.2% | **~79** |

- Memorized: `v8` base (pretraining only) has ppl **3.3** on rows it trained on vs **6.5** on the unseen test split.
  `v10` FP32 SFT1: **2.0** vs **13.3** (SFT also used these rows, so this one is not pretraining alone).
- On unseen chats, `v10` FP32 gets **worse with every loop**: `8.3 -> 9.1 -> 11.3 -> 13.3`.
- [Hernandez et al.](https://arxiv.org/abs/2205.10487): repeating 0.1% of the data 100 times made an 800M model perform like
  a 400M one. Our dose is different, so the size of the harm here is unknown.

### 3. The validation number is flattered
`val_tokens.npy` is cut from the first 6,000 rows of each stream, and training starts at row 0 of the same streams.
Up to 20% of its documents are the SmolTalk rows above. That is why reported ppl (`15.4`) looks so much better than unseen prose (~25).
The FineWeb-Edu part overlaps too, but shows **no** sign of memorization (one pass; the overlapping rows are harder, not easier).

### 4. "Another 1B tokens" would replay the first 1B
Pretraining uses no `--stream-seed`, so a new run or `--init-from` starts at document 0 again. FineWeb-Edu `sample-10BT`
is only 13% used. Also, text is cut at 4,000 characters, which discards **~45%** of the Edu and Wiki text.

### 5. Loop 4 is barely used, and loops are expensive
`v10` FP32 on unseen prose, by loop: `34.8 -> 26.5 -> 25.2 -> 25.1`. Loop 4 improves ppl by 0.4% for a quarter of the core compute.
The looped scaling law says sharing weights at r=4 is worth about r^0.46 = 1.9x the parameters, not 4x.
By the same paper's fits, a non-looped 42.5M model given the same *compute* (~4B tokens) would reach ~2.68 vs 2.78.
Loops do help at equal size *and* equal tokens, and reading comprehension holds up at r=4, so this argues for testing **K=2**, not for dropping loops.

### 6. The benchmark cannot see pretraining progress
| | `v8` | `v9` 0.75 | `v10` FP32 | `v10` 0.75 |
| :--- | :---: | :---: | :---: | :---: |
| 2-way log-prob accuracy | 77.0 | 77.6 | 74.0 | 75.5 |
| Core score | 14.8 | 40.8 | 44.6 | 44.9 |

`v8 -> v9` gained 26 points from the **same 500M base** (new QAT + SFT). `v9 -> v10` gained 4 with 7x the parameters and 2x the tokens.
Judge pretraining on clean held-out bits/char, not on the Core score.

### 7. The optimizer is probably leaving gains behind (not measured here)
- We use AdamW at `lr 4e-4`, batch 65k tokens, never swept.
- [IMU-1](https://arxiv.org/abs/2602.02522) ablated a 70M model on 1.4B tokens: Muon-type optimizer **-2.9%** loss, QK-norm -0.6%, total -5.2%.
- A [study of 30–200M models](https://arxiv.org/abs/2509.24406) reports Muon reaching AdamW's loss with 48–52% of the training.

### 8. Our conversion to `0.75 BPW` starts from a poor fit (found while building the ablations)
`from_linear` takes signs of the top singular vectors. On the `v8` FP32 base this captures only about a third of each layer's energy,
and extra bits barely help. Fitting one binary factor at a time to the remaining error (`--qat-init greedy`) does much better:
| `v8` FP32 base (loss 3.234) | weight error, old -> greedy | loss before any retraining, old -> greedy |
| :--- | :---: | :---: |
| `0.75 BPW` | 0.813 -> **0.673** | 5.735 -> **5.036** |
| `1.5 BPW` | 0.772 -> **0.474** | 5.719 -> **4.211** |

QAT may close this difference by itself. Whether the head start survives training is an ablation.

## Plan: free Kaggle ablations first

**A. Data fix: done.** `--data-recipe clean` is now the default in `scripts/train_kaggle.py`: token shares 80/15/5% (FineWeb-Edu / Simple Wiki /
SmolTalk `smol-magpie-ultra`, ~410k chats), whole documents, seeded shuffling, and validation documents excluded. The old recipe stays
available as `--data-recipe v10`. Held-out scores per source and per loop: `src/clean_val.py`.

**B. Pretraining ablations** (`512x2`, 100M tokens each, AdamW `4e-4` unless stated): old vs clean data, second seed (noise), lr `8e-4` and
`1.6e-3`, Muon, `K=2` at equal tokens and at about equal compute, QK-norm. Every model is also test-converted to `0.75 BPW`.

**C. Compression ablations** (50M tokens each): old vs greedy conversion at 0.75, then greedy at 1.0 and 1.5 BPW, full-rank 1.58-bit ternary
(next to 1.5 BPW: is rank or rounding the bottleneck?), QAT lr `1e-4` / `4e-4`, and QAT from the AdamW and the Muon model
(does Muon's gain survive compression?). The ternary run and the Muon check were suggested by Gemini.

Run with `scripts/run_ablations.py` (18 runs, estimated ~21 GPU-hours = ~11 h on two T4s, resumable).

**D. Use what we already paid for:** rerun QAT on the existing `v10` FP32 base with the winner of C (~14 h of free Kaggle, 0 CU).

**E. Only then pretrain `v11`**, if B shows a combined gain of at least ~0.10 nats at equal tokens (worth about a free extra 1B).

## Limits of this diagnosis
Small eval samples, one seed per model, and `v10` pretraining was measured through its SFT checkpoint. Findings 1–4 are measured or
read directly from the code. Findings 5 (compute trade) and 7 rest on other people's models and need the ablations.
