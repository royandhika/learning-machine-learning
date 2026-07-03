# Chapter 11 — Vision Transformers (ViTs)

Understand how Transformers were adapted to computer vision. Implement
self-attention and patch embedding from scratch.

## Sections

### 1. Self-Attention from Scratch
- `Q,K,V = X·W`; `Attention = softmax(Q·Kᵀ/√d_k)·V`. The `1/√d_k` prevents
  softmax saturation. FILL: `scaled_dot_product_attention` (scores, mask, softmax,
  weighted sum). Visualizes the attention matrix (`attention_weights.png`).
  THINK: why `√d_k`?

### 2. Multi-Head Self-Attention
- Splits `D` into `H` heads of `d_k = D/H`; each head attends independently, then
  concat. FILL: the QKV projection/reshape, per-head attention, head
  concatenation. Combined `W_qkv` for efficiency.

### 3. Transformer Encoder Block
- Pre-norm residuals: `x = x + MHA(LN(x))`; `x = x + MLP(LN(x))`. FILL: the
  LayerNorms, MHA, and the MLP (GELU is preferred over ReLU in transformers).

### 4. Full Vision Transformer (ViT)
- `PatchEmbedding` uses a stride-`P` Conv2d to split+project patches in one step.
  Learnable `[CLS]` token + learnable position embeddings. FILL: the
  `nn.ModuleList` of transformer blocks. CLS token output → classification head.

### 5. Train ViT on MNIST
- 10 epochs with AdamW + cosine annealing. NOTE: ViTs need lots of data
  (ImageNet-21k); small ViTs work on MNIST but CNNs are more sample-efficient —
  hence DeiT distillation in practice.

### 6. Position Embedding Visualization
- Computes patch-position embedding similarity — nearby patches should be more
  similar (`position_embed_similarity.png`).

## Key takeaways
- ViTs need position embeddings because, unlike CNNs, attention has no built-in
  spatial locality.
- The `[CLS]` token aggregates global info via attention and is used for
  classification (vs. mean-pooling, which is a weaker default).
- Self-attention is `O(N²·D)` in the number of tokens — expensive for
  high-resolution images (Swin fixes this with windowed attention).
- A CNN's inductive biases (translation equivariance, locality) are absent in
  ViTs, which is why ViTs need more data to compensate.

## Outputs
- `attention_weights.png` — 8×8 attention matrix on random inputs
- `position_embed_similarity.png` — patch position embedding similarity