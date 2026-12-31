# gpt-from-scratch

Building a GPT from scratch on a MacBook with 8GB RAM. No shortcuts.

## Why
I wanted to understand how LLMs actually work. Not use one. Build one.

## Hardware
MacBook, Apple Silicon, 8GB unified memory. MPS backend for PyTorch.

## Progress

### Stage 1 — Bigram model
- Character-level tokenizer. 65 unique chars.
- 4,225 parameters. Just an embedding table.
- Val loss: 2.52
- Output is garbage but structured garbage. It learned basic char patterns.

### Stage 3 — Full transformer (GPT-2 baseline)
- Added embeddings, self-attention, feed-forward, LayerNorm, residuals, stacked blocks.
- 12.7M parameters (`n_embd=512`, `n_head=8`, `n_layer=4`, `block_size=128`).
- Val loss: 1.54 at 5k steps (train loss 1.18 — overfitting a 1MB file).
- Generates valid dialogue structure. Not real Shakespeare but close enough to see it's learning.

![Pipeline diagram](diagram.png)

### What I learned so far
- The feed-forward layer does more than attention. Attention decides where to look, FF does the reasoning.
- Loss table per component is the best way to see what actually matters.
- 8GB is enough if you stay under 15M params.

## What the model actually generates

### Stage 1 — Bigram (3k steps, 4K params)

Random-looking but not fully random. Picks up common characters and some spacing. No real words.

```
FoasE3QUMIMjefxchaPrstRel
O u fZEie by:roursk, COI yeg agnthepr rr Mkecowor chad ge?ofeO,vrFothyLAD &Payo in mppry
way av IFooubT:$zDusickns bokthaNIl-hiNRL:

p, ?w elgne? gaise fre lbustselow!'dcus;
```

### Stage 3 — Transformer on Shakespeare (5k steps, 12.7M params)

Real words. Correct capitalization for character names. Dialogue structure. Not actual Shakespeare, but clearly imitating the format.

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

### Stage 5 — BPE on mixed corpus (2k steps)

Real words from the training corpus — books, song lyrics, news. Coherence breaks down after a few lines (clean excerpt from the mixed-corpus run; explicit lines from the raw lyrics split omitted).

```
Apppedin'
Ing also past people, I took 'til what I'm just ball
If you as hard, you was gone about I try, I got scrable
Tell me, I'm so right now I took
```

BPE generates real vocabulary words. Char model sounds smoother because it can blend styles more fluidly at the character level.

## Files
- `bigram.py` — Stage 1, bigram model
- `transformer.py` — Stage 3/4, GPT-2 baseline (updated with warmup+cosine LR, grad clipping, decoupled weight decay, and `@torch.inference_mode()` generation; keeps checkpoint compatibility with `checkpoints/ckpt_005000.pt`)
- `download_corpus.py` — Stage 5, builds mixed corpus from Gutenberg books, song lyrics, and news via HuggingFace
- `train_bpe.py` — Stage 5, trains 8,000-token ByteLevel BPE tokenizer on corpus
- `compare.py` — Stage 5, compares char and BPE models (updated with stratified per-source 90/10 split, `--budget equal_chars`, and `tok/s` logging)
- `model.py` — Stage 6, shared decoder module: batched SDPA, RMSNorm, RoPE, SwiGLU, GQA, QK-Norm, weight tying, KV-cache, and Muon optimizer
- `train_modern.py` — Stage 6, controlled ablation comparing GPT-2 baseline vs modern GQA (AdamW) vs modern GQA (Muon)
- `posttrain_grpo.py` — Stage 7, prompt-masked SFT followed by pure-PyTorch GRPO on verifiable 2-digit arithmetic
- `quantize_bench.py` — Stage 8, per-channel symmetric INT8 weight-only quantization vs FP32 and FP16
- `tests/test_model.py` — 7 CPU unit tests (causal masking, KV-cache exactness, GQA KV sizing, RoPE extrapolation, AdamW/Muon loss drop, SFT masking + GRPO advantages, INT8 round-trip; runs in GitHub Actions CI)
- `plot_losses.py` — plots Stage 4 size, Stage 5 controlled equal-chars BPC, and Stage 6 modern/Muon curves (`plots/loss_curves.png`)
- `plot_attention.py` — attention weight heatmap from Stage 3 checkpoint (`plots/attention.png`)
- `get_samples.py` — generates Stage 1 and Stage 3 sample outputs
- `diagram.py` — generates `diagram.png` / `diagram.svg`

### Stage 5 — BPE vs Char tokenizer on mixed corpus
Corpus: books (Gutenberg), song lyrics, news articles. ~21.4 MB, 22.4M chars (`6.59M` BPE tokens, `3.41` chars/token).

| Metric | Char | BPE |
|---|---|---|
| val_loss (raw) | 1.73 | 4.81 |
| val_bpc (fair comparison) | 2.49 | 2.04 |
| vocab size | 96 | 8000 |
| context (chars) | 128 | 436 |
| tok/s | not recorded in original run | not recorded in original run |

BPE won by 18% on BPC (`2.04` vs `2.49` at step 5000, computed as `val_loss / (ln(2) * chars_per_token)` — see `comparison_log.csv`).

![Loss curves](plots/loss_curves.png)

What I learned (including two flaws caught and re-tested):
- Raw `val_loss` is misleading across tokenizers. BPC is the honest metric.
- The context window advantage is real — that's what you get with BPE in practice.
- **Confound 1 (data budget):** running both models for 5,000 steps meant BPE saw `3.41x` more raw text characters than Char, and had ~4.1M extra embedding/head parameters (`7.29M` vs `3.24M` total).
- **Confound 2 (domain split):** `download_corpus.py` writes `<<<BOOKS>>>`, `<<<LYRICS>>>`, and `<<<NEWS>>>` in sequence, so a flat 90/10 slice put 100% of validation inside `NEWS`.

**Controlled re-run (`comparison_equal_chars.csv`):** stratified 90/10 split per source section (`BOOKS`, `LYRICS`, `NEWS`) and matched raw characters seen (`~8.19M` chars each; `compare.py --budget equal_chars --steps 2000 --out comparison_equal_chars.csv`):

| Metric | Char (2,000 steps) | BPE (573 steps) |
|---|---:|---:|
| chars seen | 8,192,000 | 8,185,256 |
| params | 3,238,496 | 7,293,248 |
| val_loss (raw) | 1.7535 | 5.5182 |
| val_bpc (comparable) | 2.5297 | **2.2827** |
| compression (chars/tok) | 1.00 | 3.49 |
| throughput | 52,999 tok/s (~53k chars/s) | 37,244 tok/s (~130k chars/s) |

At equal characters seen, **BPE still wins on BPC by 9.8%** (`2.2827` vs `2.5297`) in 3.5x fewer optimizer steps and at 2.4x higher character throughput — confirming the original 18% gap was real in direction but inflated by the unequal data budget.

## What the attention heads actually do

Input: `"Hear me, people!"` — 16 tokens, Stage 3 checkpoint (step 5000).

![Attention heatmap](plots/attention.png)

None of the 32 heads are uniform. Every head has at least one token pinned hard to a single position.

**Position 0 dominance.** The first token (`H`) is the most-attended-to position across most heads in all four layers. Most tokens' strongest attention points back to it. This is an artifact of the causal mask — position 0 is always reachable by every token, so the model learns to park attention there when nothing else is more useful.

**Two heads in Layer 1 look sequential.** L1H6 and L1H7 each token mostly attends to the one immediately before it. This is the only interpretable positional pattern visible in the grid.

**Layer 4 has the highest self-attention.** Diagonal means range up to 0.32 in Layer 4. Tokens attending to themselves is more common in the final layer than earlier ones.

**Layer 3 H8 is the most scattered.** Diagonal mean 0.075 — attention is spread across many positions with no obvious focus. It is the least structured head in the model on this input.

---

### Stage 6 — Fixing the GPT-2 limits (`model.py`, `train_modern.py`)

Looking back at `transformer.py`, five design choices held the model back:
1. **Per-head Python loop** (`nn.ModuleList([Head(...)])`) instead of one batched QKV projection + `F.scaled_dot_product_attention`.
2. **Absolute learned position table** hard-capped context at `block_size=128`.
3. **MHA (8 KV heads)** stored 4x more KV state per token than needed, and `generate()` recomputed the full prompt on every token without `@torch.inference_mode()` or `model.eval()`.
4. **Constant LR (`3e-4`) and plain AdamW** decayed LayerNorm/biases and had no warmup, cosine schedule, or gradient clipping.
5. **Unbounded Q/K dot products** contributed to the position-0 attention sink seen in Stage 3.

`model.py` replaces each piece cleanly: **RMSNorm**, **RoPE**, **SwiGLU** (8/3 width), **GQA (8 Q / 2 KV heads)**, **QK-Norm**, **weight tying**, **KV-cache** (verified to match full-sequence logits within `2.38e-7`), and **Muon** (Newton-Schulz orthogonalized momentum on 2D hidden block weights, AdamW on embeddings/norms/head).

Controlled ablation on `shakespeare.txt` (`n_embd=256`, `n_layer=4`, `block_size=128`, `batch_size=32`, 800 steps, warmup + cosine decay, grad clip 1.0, Apple Silicon MPS — full log in `modern_benchmark.csv` and `modern_summary.json`):

| Config | Params | KV Cache (fp16) | Train Loss | Val Loss | Val BPC | Train tok/s | Total Time | Gen tok/s (no cache -> KV cache) | Mean Pos-0 Attn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_gpt2` (LN + AbsPos + ReLU + MHA + AdamW) | 3,216,384 | 4,096 B/tok | 1.6154 | 1.7739 | 2.5592 | 52,189 | 72.6s | 401.6 -> 1,621.6 (4.04x) | 0.1785 |
| `modern_gqa_adamw` (RMSNorm + RoPE + SwiGLU + GQA 8:2 + QK-Norm + AdamW) | 2,837,248 | 1,024 B/tok | 1.3444 | 1.5676 | 2.2615 | 32,608 | 114.5s | 783.5 -> 922.2 (1.18x) | 0.1230 |
| `modern_gqa_muon` (same modern block + Muon on 2D weights) | 2,837,248 | 1,024 B/tok | 1.2887 | **1.5208** | **2.1941** | 30,059 | 123.7s | 739.5 -> 893.7 (1.21x) | 0.1360 |

What the numbers actually show:
- **Better loss with 4.5x fewer parameters than Stage 3.** `modern_gqa_muon` (2.84M params, 800 steps, 2 minutes on MPS) reached **1.5208 val loss**, beating the Stage 3 GPT-2 model (12.7M params, 5,000 steps, 1.54 val loss).
- **Architecture vs optimizer gain.** Switching from GPT-2 to the modern block dropped val loss by **0.2063** (`1.7739 -> 1.5676`) while cutting parameters by 11.8% and KV-cache memory by **4x** (`4,096 -> 1,024 B/tok`). Switching 2D hidden weights from AdamW to Muon dropped val loss another **0.0468** (`1.5676 -> 1.5208`) and reached AdamW's 800-step loss (~1.57) by step 600.
- **Real throughput tradeoff.** On MPS at `n_embd=256`, the modern block is slower per step (`32.6k` vs `52.2k tok/s`) because RoPE, QK-Norm, SwiGLU's third projection, and GQA `repeat_interleave` add kernel launches. Even with that overhead, `modern_gqa_muon` reaches lower loss in less wall-clock time (`1.7999` at step 200 vs `1.7739` at step 800 for baseline).
- **KV-cache speedup depends on kernel overhead vs sequence compute.** For `baseline_gpt2`, caching cut 200-token decode time by **4.04x** (`401.6 -> 1,621.6 tok/s`). For the tiny 256-dim modern block at 200 tokens, per-step Python/MPS launch overhead in RoPE + QK-Norm limits the gain to ~1.2x; KV-cache savings scale with sequence length and model width.
- **Attention sink check.** On `"Hear me, people!"`, mean attention mass on position 0 dropped 31% with QK-Norm + RoPE (`0.1785 -> 0.1230` for AdamW, `0.1360` for Muon), with Layer 1 dropping from `0.1215` to `0.0298–0.0429`.

Reproduce Stage 6:
```bash
python train_modern.py --steps 800 --eval-interval 200 --eval-iters 50
```

---

### Stage 7 — Verifiable post-training: SFT -> GRPO (`posttrain_grpo.py`)

Pretraining only teaches next-token imitation. To see how post-training works without external RL libraries, I trained a small `ModernGPT` (`592,704` params) on 2-digit addition and subtraction (`a, b in [10..99]`, `16,200` total problems split strictly into `1,500` SFT train, `14,200` GRPO prompts, and `500` unseen test problems).

1. **SFT with prompt loss masking:** prompt tokens (`"42+19="`) are masked to `-100` in targets so cross-entropy trains only on answer + EOS tokens.
2. **GRPO (Group Relative Policy Optimization):** for each prompt, sample `G=16` rollouts, score each with an exact programmatic verifier (`1.0` exact match, `0.1` valid integer format, `0.0` malformed), normalize rewards within the group, and update with a per-token KL penalty against the frozen SFT model.

Verified results on the 500 unseen test problems (`posttrain_summary.json`, Apple Silicon MPS, greedy decode):

| Stage | Steps | Wall Time | Held-Out Exact Match | Valid Format | Final KL |
|---|---:|---:|---:|---:|---:|
| SFT only (prompt-masked) | 1,000 | 8.3s | 24.6% (123/500) | 99.8% | — |
| SFT + GRPO (`lr=1e-4`, `kl_beta=0.05`, `G=16`) | 400 | 45.9s | **43.8% (219/500)** | 100.0% | 0.1574 |

What I learned:
- **GRPO amplifies what SFT already partially knows.** On unseen pairs, verifiable reward lifted exact-match accuracy by **+19.2 percentage points** (`24.6% -> 43.8%`) without ever showing ground-truth answer tokens during GRPO.
- **KL control matters immediately.** An earlier run at `lr=5e-4, kl_beta=0.02` spiked KL to `0.50` and dropped accuracy from `32.8%` down to `20.6%` at step 60 before recovering. Lowering LR to `1e-4` and raising `kl_beta` to `0.05` kept KL between `0.09` and `0.17` and climbed steadily (`24.6% -> 35.4% -> 38.2% -> 40.4% -> 43.8%`).

---

### Stage 8 — INT8 weight-only quantization (`quantize_bench.py`)

To test deployment memory vs accuracy tradeoffs directly, `Int8Linear` replaces every transformer block `nn.Linear` with per-output-channel symmetric INT8 weights (`int8` tensor + `fp16` row scales) and dequantizes on the fly during forward.

Measured on 40 fixed Shakespeare validation batches (`2.84M`-param `ModernGPT`, 400 training steps, `quantize_summary.json`, Apple Silicon MPS):

| Precision | Weight Footprint | Compression vs FP32 | Val Loss | Val BPC | BPC Delta | Eval Throughput |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 11.349 MB | 1.00x | 1.6622 | 2.3980 | 0.0000 | 155,455 tok/s |
| `fp16` | 5.674 MB | 2.00x | 1.6627 | 2.3988 | +0.0008 | 192,039 tok/s |
| `int8_weight_only` | **2.875 MB** | **3.95x** | 1.6629 | 2.3991 | **+0.0011** | 187,841 tok/s |

What I learned:
- **Nearly free 4x weight compression.** Per-channel INT8 cut weight storage from `11.35 MB` to `2.88 MB` (`3.95x`) with `+0.0011` BPC loss.
- **No free latency win without fused kernels.** On MPS, naive PyTorch dequantize-to-FP16 runs ~2% slower than pure `fp16` (`187.8k` vs `192.0k tok/s`) because every linear call unpacks `int8 -> fp16` before `F.linear`. Real latency speedups need fused quantized matmul kernels (or memory-bandwidth-bound batch-1 decode on larger models).

Run all unit tests and Stage 7–8 scripts:
```bash
python -m unittest discover -s tests -v
python posttrain_grpo.py
python quantize_bench.py
```
