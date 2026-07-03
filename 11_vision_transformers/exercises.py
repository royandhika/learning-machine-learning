"""
=============================================================================
CHAPTER 11: VISION TRANSFORMERS (ViTs)
=============================================================================
GOAL: Understand how Transformers (from NLP) were adapted to Computer Vision.
      Implement self-attention and patch embedding from scratch.

THE PARADIGM SHIFT: From ~2012 to 2020, CNNs dominated CV.
                    In 2020, Vision Transformers (Dosovitskiy et al.) showed
                    that a pure Transformer can match/beat CNNs on ImageNet
                    when trained on enough data.
                    As of 2024, ViTs are the dominant architecture.

CORE IDEA: Treat an image as a "sequence of patches" (like words in text).
           Apply standard Transformer encoder to this sequence.

ARCHITECTURE:
    1. Patch Embedding: Split image into N patches, flatten each, project to D dims.
    2. Position Embedding: Add learnable position encodings.
    3. CLS Token: Prepend a learnable [CLS] token (like BERT).
    4. Transformer Encoder: Stack of [Multi-Head Self-Attention + MLP] blocks.
    5. Classification Head: MLP on the [CLS] token output.

RUN: python 11_vision_transformers/exercises.py
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import math

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# SECTION 1: SELF-ATTENTION — THE CORE OF TRANSFORMERS
# ============================================================================
print("=" * 60)
print("SECTION 1: Self-Attention from Scratch")
print("=" * 60)
# Self-attention allows each element in a sequence to "look at" every other
# element and decide how much to "pay attention" to each.
#
# For an input sequence X of shape (batch, N_tokens, D):
#   Q = X * W_Q     (queries — "what am I looking for?")
#   K = X * W_K     (keys    — "what do I contain?")
#   V = X * W_V     (values  — "what info do I provide?")
#
#   Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
#
# The division by sqrt(d_k) prevents the dot products from growing too large,
# which would make the softmax gradient vanish.

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Args:
        Q: Queries, shape (..., N, D_k)
        K: Keys, shape (..., M, D_k)
        V: Values, shape (..., M, D_v)
        mask: Optional mask of shape (N, M) — True positions are masked (ignored)

    Returns:
        output: shape (..., N, D_v)
        attention_weights: shape (..., N, M)
    """
    d_k = Q.size(-1)

    # ---> FILL: Compute attention scores and weights ---
    # YOUR CODE HERE:

    # Q @ K^T: (N, M) matrix of pairwise similarity scores
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    # Apply mask (set masked positions to -inf before softmax)
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    # Softmax along the last dimension (each query attends over all keys)
    attn_weights = F.softmax(scores, dim=-1)

    # Weighted sum of values
    output = attn_weights @ V

    return output, attn_weights


# Visualize attention weights on a dummy sequence
B, N, D = 1, 8, 64
Q = torch.randn(B, N, D)
K = torch.randn(B, N, D)
V = torch.randn(B, N, D)

output, attn_weights = scaled_dot_product_attention(Q, K, V)
print(f"Attention: Q {Q.shape} -> output {output.shape}")
print(f"Attention weights shape: {attn_weights.shape}")
print(f"  (Each of {N} tokens attends to all {N} tokens)")

# Visualize attention matrix
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(attn_weights[0].detach().numpy(), cmap="Blues")
ax.set_xlabel("Key position"); ax.set_ylabel("Query position")
ax.set_title("Self-Attention Weights (random Q, K, V)")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("11_vision_transformers/attention_weights.png", dpi=100)
print("[Saved] attention_weights.png")
plt.close()


# ### THINK 01: Why sqrt(d_k)? ###
# The dot product Q @ K^T sums d_k terms, so its variance is ~d_k.
# Large d_k => large values => softmax saturates (gradients vanish).
# Dividing by sqrt(d_k) keeps the variance ~1, preventing this.


# ============================================================================
# SECTION 2: MULTI-HEAD ATTENTION
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Multi-Head Self-Attention")
print("=" * 60)
# Multi-head attention runs several attention operations in PARALLEL.
# Each "head" can learn different types of relationships:
#   - Head 1: local texture patterns
#   - Head 2: long-range shape context
#   - Head 3: color relationships
#   etc.

class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention.

    Input:  (B, N, D)
    Output: (B, N, D)

    Splits D into H heads, each of dimension d_k = D // H.
    Each head independently attends, then outputs are concatenated.
    """
    def __init__(self, D, num_heads, dropout=0.0):
        super().__init__()
        assert D % num_heads == 0, "D must be divisible by num_heads"

        self.D = D
        self.num_heads = num_heads
        self.d_k = D // num_heads
        self.scale = math.sqrt(self.d_k)

        # Linear projections for Q, K, V (combined for efficiency)
        self.W_qkv = nn.Linear(D, 3 * D)  # projects to [Q, K, V] concatenated
        self.W_out = nn.Linear(D, D)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, D = x.shape

        # ---> FILL: Implement multi-head attention ---
        # YOUR CODE HERE:

        # Project to Q, K, V and reshape to (B, N, H, d_k)
        qkv = self.W_qkv(x).reshape(B, N, 3, self.num_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # each: (B, H, N, d_k)

        # Scaled dot-product attention per head
        scores = Q @ K.transpose(-2, -1) / self.scale  # (B, H, N, N)

        if mask is not None:
            scores = scores.masked_fill(mask[:, None, :, :], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = attn @ V  # (B, H, N, d_k)

        # Concatenate heads: (B, H, N, d_k) -> (B, N, D)
        out = out.transpose(1, 2).contiguous().reshape(B, N, D)

        output = self.W_out(out)
        return output


# Test multi-head attention
mha = MultiHeadAttention(D=256, num_heads=8)
x_test = torch.randn(2, 16, 256)  # batch=2, 16 tokens, D=256
out_mha = mha(x_test)
print(f"Multi-head attention: input {x_test.shape} -> output {out_mha.shape}")


# ============================================================================
# SECTION 3: TRANSFORMER BLOCK
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Transformer Encoder Block")
print("=" * 60)

class TransformerBlock(nn.Module):
    """
    Standard Transformer encoder block:
        x = x + MHA(LayerNorm(x))       (self-attention + residual)
        x = x + MLP(LayerNorm(x))       (FFN + residual)

    The residual connections allow deep (>100 layer) training.
    LayerNorm stabilizes training (like BatchNorm but per-sample).
    """
    def __init__(self, D, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()

        # ---> FILL: Build the transformer block ---
        # YOUR CODE HERE:
        self.norm1 = nn.LayerNorm(D)
        self.attn = MultiHeadAttention(D, num_heads, dropout)

        self.norm2 = nn.LayerNorm(D)
        self.mlp = nn.Sequential(
            nn.Linear(D, int(D * mlp_ratio)),
            nn.GELU(),   # GELU is preferred over ReLU in transformers
            nn.Dropout(dropout),
            nn.Linear(int(D * mlp_ratio), D),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Self-attention with residual
        x = x + self.attn(self.norm1(x))
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x


# Test transformer block
tb = TransformerBlock(D=256, num_heads=8)
x_test = torch.randn(2, 16, 256)
out_tb = tb(x_test)
print(f"Transformer block: input {x_test.shape} -> output {out_tb.shape} (same shape!)")


# ============================================================================
# SECTION 4: FULL VISION TRANSFORMER (ViT)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Vision Transformer (ViT)")
print("=" * 60)

class PatchEmbedding(nn.Module):
    """
    Split an image into patches and project each to a D-dimensional vector.

    For a 28x28 image with patch_size=7:
        - 16 patches (4x4 grid)
        - Each patch: 7*7*1 = 49 values (for MNIST, 1 channel)
        - Projected to D dims
    """
    def __init__(self, img_size=28, patch_size=7, in_channels=1, D=256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Use a Conv2d to efficiently split and project patches in one step!
        # stride=patch_size means non-overlapping patches.
        # kernel_size=patch_size means each kernel covers exactly one patch.
        self.proj = nn.Conv2d(in_channels, D, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)                      # (B, D, H/P, W/P)
        x = x.flatten(2)                      # (B, D, num_patches)
        x = x.transpose(1, 2)                 # (B, num_patches, D)   — "sequence" of patches!
        return x


class VisionTransformer(nn.Module):
    """
    A minimal Vision Transformer for MNIST.

    Parameters:
        img_size:     input image size (square)
        patch_size:   size of each square patch
        in_channels:  number of input channels (1 for grayscale, 3 for RGB)
        num_classes:  number of output classes
        D:            embedding dimension
        depth:        number of Transformer blocks
        num_heads:    number of attention heads
        mlp_ratio:    hidden dim / embedding dim for MLP
        dropout:      dropout rate
    """
    def __init__(self, img_size=28, patch_size=7, in_channels=1,
                 num_classes=10, D=128, depth=4, num_heads=4,
                 mlp_ratio=2.0, dropout=0.1):
        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, D)
        num_patches = self.patch_embed.num_patches

        # Learnable [CLS] token (like BERT's)
        # This token aggregates global information through attention
        # and is used for the final classification.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))

        # Learnable position embeddings
        # ViTs have NO built-in sense of position — we must ADD it.
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, D))

        self.pos_drop = nn.Dropout(dropout)

        # ---> FILL: Build the Transformer encoder ---
        # YOUR CODE HERE:
        self.blocks = nn.ModuleList([
            TransformerBlock(D, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(D)

        # Classification head
        self.head = nn.Linear(D, num_classes)

        # Initialize parameters
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, D)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, num_patches+1, D)

        # Add position embed
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Layer norm
        x = self.norm(x)

        # Use CLS token for classification
        cls_out = x[:, 0]  # (B, D) — takes ONLY the first token
        return self.head(cls_out)


# Test ViT
vit = VisionTransformer(img_size=28, patch_size=7, in_channels=1,
                        num_classes=10, D=128, depth=4, num_heads=4)
test_img = torch.randn(2, 1, 28, 28)
out_vit = vit(test_img)
print(f"\nViT: input {test_img.shape} -> output {out_vit.shape}")
print(f"ViT parameters: {sum(p.numel() for p in vit.parameters()):,}")
print(f"Number of patches: {vit.patch_embed.num_patches} (28/7)^2 = 16")


# ============================================================================
# SECTION 5: TRAIN ViT ON MNIST
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Training ViT on MNIST")
print("=" * 60)
# NOTE: ViTs typically need LOTS of data (ImageNet-21k). Small ViTs CAN work
# on MNIST, but CNNs are more sample-efficient for small datasets.
# This is why ViTs use knowledge distillation (DeiT) or pre-training.

mnist_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=mnist_transform)
mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=mnist_transform)
train_loader = DataLoader(mnist_train, batch_size=128, shuffle=True)
test_loader = DataLoader(mnist_test, batch_size=1000, shuffle=False)

vit_model = VisionTransformer(
    img_size=28, patch_size=7, in_channels=1,
    num_classes=10, D=128, depth=4, num_heads=4,
    mlp_ratio=2.0, dropout=0.1,
).to(device)

optimizer_vit = optim.AdamW(vit_model.parameters(), lr=0.001, weight_decay=0.05)
criterion_vit = nn.CrossEntropyLoss()
scheduler_vit = optim.lr_scheduler.CosineAnnealingLR(optimizer_vit, T_max=10)

print("Training ViT on MNIST (10 epochs)...")
for epoch in range(10):
    vit_model.train()
    train_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer_vit.zero_grad()
        outputs = vit_model(images)
        loss = criterion_vit(outputs, labels)
        loss.backward()
        optimizer_vit.step()

        train_loss += loss.item()
        correct += outputs.argmax(dim=1).eq(labels).sum().item()
        total += len(labels)

    scheduler_vit.step()

    # Evaluate
    vit_model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = vit_model(images)
            test_correct += outputs.argmax(dim=1).eq(labels).sum().item()
            test_total += len(labels)

    print(f"  Epoch {epoch+1:2d}: train_loss={train_loss/len(train_loader):.4f}, "
          f"train_acc={correct/total:.4f}, test_acc={test_correct/test_total:.4f}")

print(f"\nFinal ViT test accuracy: {test_correct/test_total:.4f}")


# ============================================================================
# SECTION 6: POSITION EMBEDDING VISUALIZATION
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Visualizing Learned Position Embeddings")
print("=" * 60)
# Position embeddings encode where each patch is in the image.
# The model learns similarity relationships between positions.

pos_emb = vit_model.pos_embed.detach().cpu().numpy()[0]  # (num_patches+1, D)
# Remove CLS token
patch_pos = pos_emb[1:]  # (16, D)

# Compute similarity matrix between position embeddings
sim_matrix = patch_pos @ patch_pos.T  # (16, 16)

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(sim_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_title("Position Embedding Similarity\n(Learned)")
ax.set_xlabel("Patch index"); ax.set_ylabel("Patch index")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("11_vision_transformers/position_embed_similarity.png", dpi=100)
print("[Saved] position_embed_similarity.png")
plt.close()
print("Observe: nearby patches have more similar position embeddings.")


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why do ViTs need position embeddings but CNNs don't?
#    (Hint: CNNs have spatial locality built into the convolution operation)
# 2. What does the [CLS] token do? Why not just average all patch tokens?
# 3. What is the computational complexity of self-attention?
#    O(N^2 * D) where N is the number of tokens.
#    Why is this a problem for high-resolution images?
# 4. What is the inductive bias of a CNN that a ViT lacks?
#    (Translation equivariance, locality) => ViTs need more data
# 5. How do SWIN Transformers address the O(N^2) complexity?
#    (Windowed attention + shifted windows)

print("\n" + "=" * 60)
print("CHAPTER 11 COMPLETE — You understand Vision Transformers.")
print("=" * 60)
