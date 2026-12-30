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

### Stage 3 — Full transformer
- Added embeddings, self-attention, feed-forward, LayerNorm, residuals, stacked blocks.
- 12.7M parameters.
- Val loss: 1.54 at 5k steps.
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
- `transformer.py` — Stage 3, full GPT
- `download_corpus.py` — Stage 5, builds mixed corpus from Gutenberg books, song lyrics, and news via HuggingFace
- `train_bpe.py` — Stage 5, trains 8,000-token ByteLevel BPE tokenizer on corpus
- `compare.py` — Stage 5, trains char and BPE models and logs BPC comparison to `comparison_log.csv`
- `plot_losses.py` — plots BPC and Stage 4 model-size validation curves (`plots/loss_curves.png`)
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
| tok/s | not recorded | not recorded |

BPE wins by 18% on BPC (`2.04` vs `2.49` at step 5000, computed as `val_loss / (ln(2) * chars_per_token)` — see `comparison_log.csv`). Consistent from step 500 onward, not a fluke.

![Loss curves](plots/loss_curves.png)

What I learned:
- Raw val_loss is misleading across tokenizers. BPC is the honest metric.
- The context window advantage is real and intentional — that's what you
  actually get with BPE in practice.
- Char output sounds more fluent at surface level. BPE generates real words
  but loses coherence over longer spans.
- We trained BPE fresh on this corpus. A pre-trained modern tokenizer
  on historical text would fragment rare words worse.

## What the attention heads actually do

Input: `"Hear me, people!"` — 16 tokens, Stage 3 checkpoint (step 5000).

![Attention heatmap](plots/attention.png)

None of the 32 heads are uniform. Every head has at least one token pinned hard to a single position.

**Position 0 dominance.** The first token (`H`) is the most-attended-to position across most heads in all four layers. Most tokens' strongest attention points back to it. This is an artifact of the causal mask — position 0 is always reachable by every token, so the model learns to park attention there when nothing else is more useful.

**Two heads in Layer 1 look sequential.** L1H6 and L1H7 each token mostly attends to the one immediately before it. This is the only interpretable positional pattern visible in the grid.

**Layer 4 has the highest self-attention.** Diagonal means range up to 0.32 in Layer 4. Tokens attending to themselves is more common in the final layer than earlier ones.

**Layer 3 H8 is the most scattered.** Diagonal mean 0.075 — attention is spread across many positions with no obvious focus. It is the least structured head in the model on this input.
