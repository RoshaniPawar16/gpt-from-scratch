# gpt-from-scratch

Building a GPT from scratch on a MacBook with 8GB RAM. No shortcuts.

## Why
I wanted to understand how LLMs actually work. Not use one. Build one.

## Hardware
MacBook, Apple Silicon, 8GB unified memory. MPS backend for PyTorch.

---

## 1. Bigram baseline (`src/bigram.py`)

Start with the smallest possible language model: a character-level lookup table with 65 characters and 4,225 parameters.

- Val loss: `2.52` (3k steps)
- It learns common character pairs and spacing, but no real words because it only looks one character back.

```
FoasE3QUMIMjefxchaPrstRel
O u fZEie by:roursk, COI yeg agnthepr rr Mkecowor chad ge?ofeO,vrFothyLAD &Payo in mppry
way av IFooubT:$zDusickns bokthaNIl-hiNRL:

p, ?w elgne? gaise fre lbustselow!'dcus;
```

## 2. Full transformer baseline (`src/transformer.py`, `scripts/plot_attention.py`)

To look further back than one character, I added token and position embeddings, causal self-attention, feed-forward layers, pre-LayerNorm, and residual connections on `data/shakespeare.txt`.

- 12.7M parameters (`n_embd=512`, `n_head=8`, `n_layer=4`, `block_size=128`).
- Val loss: `1.54` at 5k steps (train loss `1.18`, starting to overfit a 1MB file).
- Real words, speaker names, and dialogue formatting appear:

```
Nor possess'd Richard Edward kingdom's lap!
'Tis proguised with her gentleman!' 'Tis death,
'Thurish'd thriving kiss'd
That purpulting bears his mother's lodge.

KING RICHARD III:
Then God heaven, man, to pray thee doth their citizens,
Nay, poosolate and brought under thou slander him
And in my boy?
```

![Pipeline diagram](plots/diagram.png)

### Checking what the attention heads do

Input: `"Hear me, people!"` (16 tokens, 5k-step checkpoint).

![Attention heatmap](plots/attention.png)

None of the 32 heads are uniform. Every head pins at least one token hard to a single position:
- Position 0 (`H`) gets the most attention across most heads in all four layers. Because of the causal mask, position 0 is always visible, so heads park unused mass there.
- Two heads in Layer 1 (L1H6 and L1H7) mostly attend to the immediately preceding character.
- Layer 4 has the highest self-attention (diagonal means up to `0.32`).
- Layer 3 H8 is the most spread out (diagonal mean `0.075`).

Limit hit here: a 128-character context window only covers about 25 words.

## 3. Character vs BPE tokenization (`tokenizer/download_corpus.py`, `tokenizer/train_bpe.py`, `tokenizer/compare.py`)

To fit more text into the same 128-token block, I trained an 8,000-token byte-level BPE tokenizer on a 21.4 MB mixed corpus (Gutenberg books, song lyrics, news; 22.4M chars, ~3.4 to 3.5 chars/token).

Raw `val_loss` cannot be compared across vocab sizes (96 classes vs 8,000 classes), so both models are compared in bits per character: `BPC = val_loss / (ln(2) * chars_per_token)`.

First run (`results/comparison_log.csv`, 5,000 steps each, flat 90/10 split):
- Char: raw `val_loss 1.73`, `val_bpc 2.49` (128-char context)
- BPE: raw `val_loss 4.81`, `val_bpc 2.04` (436-char context, 18% lower BPC; `tok/s` was not logged)

Two problems showed up when I audited that run:
1. Running both models for 5,000 steps meant BPE saw 3.41x more raw text than Char and had ~4.1M extra embedding and output-head parameters (`7.29M` vs `3.24M`).
2. `tokenizer/download_corpus.py` writes `<<<BOOKS>>>`, `<<<LYRICS>>>`, and `<<<NEWS>>>` in order, so a flat 90/10 split put all of validation inside news.

I updated `tokenizer/compare.py` to split each source 90/10 and match raw characters seen (`results/comparison_equal_chars.csv`, ~8.19M chars each):

| Metric | Char (2,000 steps) | BPE (573 steps) |
|---|---:|---:|
| Chars seen | 8,192,000 | 8,185,256 |
| Params | 3,238,496 | 7,293,248 |
| Val loss (raw) | 1.7535 | 5.5182 |
| Val BPC | 2.5297 | **2.2827** |
| Chars per token | 1.00 | 3.49 |
| Throughput | 52,999 tok/s (~53k chars/s) | 37,244 tok/s (~130k chars/s) |

At equal characters seen, BPE still beats Char by 9.8% on BPC in 3.5x fewer steps and 2.4x higher character throughput. The original 18% gap pointed in the right direction but was inflated by the unequal data budget.

Sample BPE output on the mixed corpus (2k steps; real words, short-range coherence):

```
Apppedin'
Ing also past people, I took 'til what I'm just ball
If you as hard, you was gone about I try, I got scrable
Tell me, I'm so right now I took
```

Limit hit here: `src/transformer.py` still used a 2019 GPT-2 block (per-head Python loop, fixed 128-token position table, 8 KV heads, no KV cache, constant LR, unbounded Q/K logits).

## 4. Modern decoder block and Muon (`src/model.py`, `src/train_modern.py`)

`src/model.py` replaces each bottleneck in one shared module: batched `F.scaled_dot_product_attention`, RMSNorm, RoPE, SwiGLU (8/3 width), GQA (8 Q / 2 KV heads), QK-Norm, weight tying, KV cache (verified against full-sequence logits to `max_diff = 2.38e-7`), warmup + cosine LR, gradient clipping, and Muon (Newton-Schulz orthogonalized momentum on 2D hidden weights, AdamW on embeddings, norms, and head).

Controlled 800-step run on `data/shakespeare.txt` (`n_embd=256`, `n_layer=4`, `block_size=128`, `batch_size=32`, MPS; full log in `results/modern_benchmark.csv` and `results/modern_summary.json`):

| Config | Params | KV Cache (fp16) | Train Loss | Val Loss | Val BPC | Train tok/s | Time | Gen tok/s (no cache -> cache) | Mean Pos-0 Attn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_gpt2` (LN, AbsPos, ReLU, MHA, AdamW) | 3,216,384 | 4,096 B/tok | 1.6154 | 1.7739 | 2.5592 | 52,189 | 72.6s | 401.6 -> 1,621.6 (4.04x) | 0.1785 |
| `modern_gqa_adamw` (RMSNorm, RoPE, SwiGLU, GQA 8:2, QK-Norm, AdamW) | 2,837,248 | 1,024 B/tok | 1.3444 | 1.5676 | 2.2615 | 32,608 | 114.5s | 783.5 -> 922.2 (1.18x) | 0.1230 |
| `modern_gqa_muon` (same modern block + Muon on 2D weights) | 2,837,248 | 1,024 B/tok | 1.2887 | **1.5208** | **2.1941** | 30,059 | 123.7s | 739.5 -> 893.7 (1.21x) | 0.1360 |

![Loss curves](plots/loss_curves.png)

What the numbers show:
- `modern_gqa_muon` (2.84M params, 800 steps, 2 minutes) reached `1.5208` val loss, beating the 12.7M Stage 2 GPT-2 model (`1.54` at 5k steps) with 4.5x fewer parameters.
- Moving from the GPT-2 block to the modern block dropped val loss by `0.2063` while cutting params by 11.8% and KV-cache memory by 4x (`4,096` to `1,024` B/tok). Switching 2D hidden weights to Muon dropped val loss another `0.0468` and hit AdamW's 800-step loss (~1.57) by step 600.
- Per-step throughput on MPS dropped (`32.6k` vs `52.2k` tok/s) because RoPE, QK-Norm, SwiGLU's third linear layer, and GQA head repeat add kernel launches at `n_embd=256`. Even with that cost, `modern_gqa_muon` reaches lower loss in less wall time (`1.7999` at step 200 vs `1.7739` at step 800 for baseline).
- KV caching sped up 200-token decode by `4.04x` on `baseline_gpt2`, but only ~1.2x on the small 256-dim modern model because per-token Python and MPS launch overhead dominates at short lengths.
- On `"Hear me, people!"`, mean attention on position 0 dropped 31% with QK-Norm and RoPE (`0.1785` to `0.1230` for AdamW, `0.1360` for Muon), with Layer 1 falling from `0.1215` to `0.0429` (AdamW) and `0.0298` (Muon).

Limit hit here: next-token pretraining only copies surface patterns. It does not optimize for exact answers.

## 5. Post-training with verifiable rewards: SFT then GRPO (`src/posttrain_grpo.py`)

To test post-training in pure PyTorch, I trained a small `ModernGPT` (592,704 params) on 2-digit addition and subtraction (`a, b in [10..99]`, 16,200 total problems split with zero overlap into 1,500 SFT train, 14,200 GRPO prompts, and 500 held-out test problems).

1. SFT masks prompt tokens (`"42+19="`) to `-100` so cross-entropy only trains on answer and EOS tokens.
2. GRPO samples 16 completions per prompt, scores each with an exact programmatic check (`1.0` exact match, `0.1` valid integer format, `0.0` malformed), normalizes rewards within each group, and penalizes KL drift from the frozen SFT model.

Greedy decode on the 500 unseen test problems (`results/posttrain_summary.json`, MPS):

| Stage | Steps | Time | Held-Out Exact Match | Valid Format | Final KL |
|---|---:|---:|---:|---:|---:|
| SFT only (prompt-masked) | 1,000 | 8.3s | 24.6% (123/500) | 99.8% | n/a |
| SFT + GRPO (`lr=1e-4`, `kl_beta=0.05`, `G=16`) | 400 | 45.9s | **43.8% (219/500)** | 100.0% | 0.1574 |

What happened:
- Verifiable rewards pushed unseen exact-match accuracy up by 19.2 percentage points (`24.6%` to `43.8%`) without showing ground-truth answer tokens during GRPO.
- Learning rate and KL weight broke training fast when set too aggressively. An earlier run at `lr=5e-4, kl_beta=0.02` spiked KL to `0.50` and knocked accuracy down from `32.8%` to `20.6%` at step 60 before recovering. Lowering LR to `1e-4` and raising `kl_beta` to `0.05` kept KL between `0.09` and `0.17` and climbed steadily (`24.6% -> 35.4% -> 38.2% -> 40.4% -> 43.8%`).

Limit hit here: FP32 weights take 4 bytes per parameter even though inference rarely needs full float precision.

## 6. INT8 weight-only quantization (`src/quantize_bench.py`)

`Int8Linear` replaces every transformer block linear layer with per-output-channel symmetric `int8` weights plus `fp16` row scales, dequantizing during forward.

Measured on 40 fixed Shakespeare validation batches (`2.84M` `ModernGPT`, 400 steps, `results/quantize_summary.json`, MPS):

| Precision | Weight Size | Compression vs FP32 | Val Loss | Val BPC | BPC Delta | Eval Throughput |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 11.349 MB | 1.00x | 1.6622 | 2.3980 | 0.0000 | 155,455 tok/s |
| `fp16` | 5.674 MB | 2.00x | 1.6627 | 2.3988 | +0.0008 | 192,039 tok/s |
| `int8_weight_only` | **2.875 MB** | **3.95x** | 1.6629 | 2.3991 | **+0.0011** | 187,841 tok/s |

Per-channel INT8 cuts weight storage by 3.95x (`11.35 MB` to `2.88 MB`) for `+0.0011` BPC. On MPS, unpacking `int8` to `fp16` in Python runs about 2% slower than pure `fp16` (`187.8k` vs `192.0k` tok/s) because PyTorch has no fused INT8 matmul kernel here.

---

## Repository layout

```
├── src/
│   ├── model.py              # ModernGPT (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm, KV cache, Muon)
│   ├── bigram.py             # Character bigram baseline
│   ├── transformer.py        # GPT-2 baseline (checkpoint-compatible with checkpoints/ckpt_005000.pt)
│   ├── train_modern.py       # GPT-2 vs modern GQA vs Muon ablation
│   ├── posttrain_grpo.py     # Prompt-masked SFT and pure-PyTorch GRPO
│   └── quantize_bench.py     # FP32 vs FP16 vs per-channel INT8 benchmark
├── tokenizer/
│   ├── download_corpus.py    # Mixed corpus builder
│   ├── train_bpe.py          # 8k byte-level BPE trainer
│   ├── compare.py            # Char vs BPE comparison
│   ├── bpe-vocab.json
│   └── bpe-merges.txt
├── scripts/
│   ├── plot_losses.py        # Builds plots/loss_curves.png
│   ├── plot_attention.py     # Builds plots/attention.png
│   ├── get_samples.py        # Generates bigram and GPT-2 samples
│   └── diagram.py            # Builds plots/diagram.png and plots/diagram.svg
├── results/                  # Verified CSV and JSON run logs
├── plots/                    # Generated figures and diagrams
├── data/                     # Training corpora (data/shakespeare.txt gitignored)
└── tests/
    └── test_model.py         # 7 CPU unit tests (runs in GitHub Actions CI)
```

## Running tests and experiments

```bash
python -m unittest discover -s tests -v
python src/train_modern.py --steps 800 --eval-interval 200 --eval-iters 50
python src/posttrain_grpo.py
python src/quantize_bench.py
python scripts/plot_losses.py
```
