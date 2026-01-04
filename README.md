# Transformer from Scratch: A Hands-On Guide

Learn how transformers work by building and training one yourself — small enough to run on a laptop in seconds, detailed enough to understand every matrix multiplication.

## Overview

This project contains two Jupyter notebooks that take you from zero to a working language model:

| Notebook | What you'll do |
|----------|----------------|
| `transformer_training.ipynb` | Build and train a tiny GPT-style transformer |
| `transformer_deep_dive.ipynb` | Explore the trained model layer by layer |

The model is intentionally tiny (~7,000 parameters vs GPT-2's 124 million) so you can:
- Train it in seconds on CPU
- Inspect every weight matrix
- Visualize attention patterns
- Watch it learn to predict "the cat sat on the **mat**"

## Quick Start

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create a virtual environment and install dependencies
uv venv
source .venv/bin/activate  # or `.venv\Scripts\activate` on Windows
uv pip install torch matplotlib numpy jupyter

# Train the model (creates tiny_gpt.pt)
jupyter notebook transformer_training.ipynb

# Explore what it learned
jupyter notebook transformer_deep_dive.ipynb
```

Or run directly without activating:

```bash
uv run --with torch --with matplotlib --with numpy --with jupyter jupyter notebook
```

## What You'll Learn

### Part 1: Training (`transformer_training.ipynb`)

1. **Data Preparation**
   - Tokenization (word-level for simplicity)
   - Creating input-target pairs for next-token prediction
   - Building a vocabulary from a small corpus

2. **Model Architecture**
   - Token and positional embeddings (both learned!)
   - Multi-head causal self-attention
   - Feed-forward networks with GELU activation
   - Residual connections and layer normalization
   - The LM head for vocabulary prediction

3. **Training Loop**
   - Cross-entropy loss for language modeling
   - AdamW optimizer with gradient clipping
   - Watching loss decrease and accuracy improve

4. **Generation**
   - Autoregressive sampling
   - Temperature control (sharp vs. creative)

### Part 2: Deep Dive (`transformer_deep_dive.ipynb`)

Using the trained model, you'll trace through:

1. **Embeddings** — See how the model learned that "cat" and "dog" are similar
2. **Positional Encoding** — Why "the cat sat" ≠ "sat cat the"
3. **Q/K/V Projections** — The three roles each token plays in attention
4. **Scaled Dot-Product Attention** — Why we divide by √d_k
5. **Causal Masking** — No peeking at future tokens during training
6. **Multi-Head Attention** — Different heads learn different patterns
7. **Residuals** — The model learns what to *add*, not what output should be
8. **Feed-Forward Network** — Expand → GELU → Compress
9. **LM Head** — Template matching to predict the next word

Every section includes visualizations of the actual learned weights.

## Model Architecture

```
Input: "the cat sat"
        ↓
┌─────────────────────────────────────┐
│  Token Embedding    (vocab → 32d)   │
│  + Position Embed   (pos → 32d)     │
└─────────────────────────────────────┘
        ↓
┌─────────────────────────────────────┐
│  Transformer Block ×2               │
│  ├─ LayerNorm                       │
│  ├─ Multi-Head Attention (4 heads)  │
│  ├─ + Residual                      │
│  ├─ LayerNorm                       │
│  ├─ FFN (32 → 64 → 32)              │
│  └─ + Residual                      │
└─────────────────────────────────────┘
        ↓
┌─────────────────────────────────────┐
│  LayerNorm → LM Head (32d → vocab)  │
└─────────────────────────────────────┘
        ↓
Output: "on" (72%), "the" (15%), ...
```

**Configuration:**
- `d_model`: 32 (embedding dimension)
- `n_heads`: 4 (attention heads)
- `n_layers`: 2 (transformer blocks)
- `d_ff`: 64 (feed-forward hidden dimension)
- `vocab_size`: ~15 words
- `context_length`: 8 tokens

## Key Insights

Things that often confuse people, clarified:

| Question | Answer |
|----------|--------|
| Why scale by √d_k? | Without it, dot products grow large → softmax becomes one-hot → gradients vanish |
| Can V values be negative? | Yes! V vectors are learned representations, not probabilities. Only attention *weights* are probabilities. |
| Why causal mask during generation? | Technically redundant (future tokens don't exist), but we apply it for consistency with training. |
| What do residuals do? | Let the model learn "what to add" rather than "what output should be" — much easier! |
| How does LM head work? | Template matching: each vocab word has a learned template, we pick the best match via dot product. |

## Training Corpus

The model learns from simple sentences with clear patterns:

```
the cat sat on the mat .
the dog ran in the park .
a big cat sat on a small mat .
...
```

After training, it learns:
- "the" → often followed by "cat", "dog", "big", "small"
- "sat" → often followed by "on" or "."
- "ran" → often followed by "in" or "."

## Sample Output

Before training (random):
```
'the cat' → the cat small mats a parks big sat . cats
```

After training:
```
'the cat' → the cat sat on the mat .
'a big' → a big dog ran in the park .
```

## Extending This Project

Ideas for going further:

1. **More data** — Try training on TinyShakespeare or TinyStories
2. **Better tokenizer** — Implement BPE (Byte Pair Encoding)
3. **Larger model** — Scale up dimensions and layers
4. **Validation set** — Track overfitting properly
5. **Beam search** — Better decoding than greedy sampling
6. **Visualization** — Add interactive attention explorer

## Requirements

- Python 3.8+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- PyTorch 2.0+
- NumPy
- Matplotlib
- Jupyter

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original transformer paper
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar's visual guide
- [minGPT](https://github.com/karpathy/minGPT) — Karpathy's minimal GPT implementation
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Even simpler, for training on your own data

## License

MIT — use it however you like!
