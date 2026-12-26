# Transformers Deep Dive

Train a GPT-style language model from scratch in PyTorch, then trace a single prediction through its **18,240 parameters**. Two Jupyter notebooks take you from a 17-token vocabulary to the attention weights, hidden states and next-token probabilities of your own model. A CPU is enough.

![Four attention maps for “the cat sat on the mat”. In the row for “sat”, head 0 gives the most weight to “sat” and head 2 to “cat”.](assets/attention-heads.png)

**Read a row across all four heads.** In this training run, the third token, *sat*, attends most strongly to itself in head 0 and to *cat* in head 2. Darker cells mean higher attention weights. The causal mask keeps every future position at zero.

## Run the notebooks

| Step | Notebook | Google Colab |
| --- | --- | --- |
| 1. Train | [Build the model and save its weights](tiny-py/transformer_training.ipynb) | [Train in Colab](https://colab.research.google.com/github/wojciech-bigosinski/transformers-deep-dive/blob/main/tiny-py/transformer_training.ipynb) |
| 2. Inspect | [Follow a prediction layer by layer](tiny-py/transformer_deep_dive.ipynb) | [Inspect in Colab](https://colab.research.google.com/github/wojciech-bigosinski/transformers-deep-dive/blob/main/tiny-py/transformer_deep_dive.ipynb) |

**In Colab**, run all cells in the training notebook. Download `tiny_gpt.pt` from the Files panel before closing the session. Open the second notebook and upload your checkpoint to its working directory (normally `/content`) using the Files panel. Then run all cells. To explore the saved plots without training, open the second notebook on GitHub.

**Locally**, the [project environment](pyproject.toml) requires Python 3.14 or newer. From a terminal with [uv](https://docs.astral.sh/uv/) installed, run the commands below.

```bash
git clone https://github.com/wojciech-bigosinski/transformers-deep-dive.git
cd transformers-deep-dive
uv run --python 3.14 --locked --with jupyterlab jupyter lab tiny-py
```

Open `transformer_training.ipynb` first and run all cells. It saves `tiny_gpt.pt` in the kernel’s working directory. Run `transformer_deep_dive.ipynb` from the same directory so it can load the checkpoint. Both notebooks live in `tiny-py/`.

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

1. **Embeddings** — Compare the learned vectors for "cat" and "dog"
2. **Positional Encoding** — Why "the cat sat" ≠ "sat cat the"
3. **Q/K/V Projections** — The three roles each token plays in attention
4. **Scaled Dot-Product Attention** — Why we divide by √d_k
5. **Causal Masking** — No peeking at future tokens during training
6. **Multi-Head Attention** — Different heads learn different patterns
7. **Residuals** — The model learns what to *add*, not what output should be
8. **Feed-Forward Network** — Expand → GELU → Compress
9. **LM Head** — Template matching to predict the next word

## Model architecture

| Component | Configuration | Parameters |
| --- | --- | ---: |
| Token and positional embeddings | 17 tokens, 8 positions, 32 dimensions | 800 |
| Two transformer blocks | 4 attention heads per block, 32 → 64 → 32 feed-forward network, two layer norms per block | 16,832 |
| Final layer normalization | 32 scales and 32 biases | 64 |
| Output projection | 32 → 17, independent of the token embeddings | 544 |
| **Total** | | **18,240** |

## What the model learns

The corpus contains 24 short sentences, including these two.

```text
the cat sat on the mat .
the dog ran in the park .
```

The notebook splits the text on whitespace. Each eight-token window predicts the token that follows it, giving 156 training examples from 164 tokens. The first example crosses a sentence boundary.

| Input | Target |
| --- | --- |
| `the cat sat on the mat . the` | `dog` |

The accuracy plot measures how well the model fits the training windows. A short prompt such as `the cat` can still produce surprising continuations, even at 100% training accuracy. Try changing the prompt or the sampling temperature, then inspect the final logits in the second notebook.

## Key Insights

| Question | Answer |
|----------|--------|
| Why scale by √d_k? | Scaling keeps the dot products from growing with the head dimension and pushing softmax into saturation. |
| Can V values be negative? | Yes. The value vectors contain signed features. The attention weights determine how to mix those features. |
| Why causal mask during generation? | Each position in a multi-token prompt should see only its own prefix, just as it did during training. |
| What do residuals do? | They carry the existing representation forward and let each sublayer add a correction. |
| How does the LM head work? | A dot product with each vocabulary vector produces logits. Softmax converts them to probabilities. |

## Extending This Project

Ideas for going further:

1. **More data** — Try training on TinyShakespeare or TinyStories
2. **Better tokenizer** — Implement BPE (Byte Pair Encoding)
3. **Larger model** — Scale up dimensions and layers
4. **Validation set** — Track overfitting properly
5. **Beam search** — Compare beam search with greedy decoding
6. **Visualization** — Add an interactive attention explorer

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original transformer paper
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar's visual guide
- [minGPT](https://github.com/karpathy/minGPT) — Karpathy's minimal GPT implementation
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Even simpler, for training on your own data

## License

[Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENCE.md)
