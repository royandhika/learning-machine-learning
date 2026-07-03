"""
=============================================================================
CHAPTER 12: SELF-SUPERVISED LEARNING & CONTRASTIVE METHODS
=============================================================================
GOAL: Understand self-supervised learning, the dominant paradigm for
      representation learning in CV as of 2020+.

THE PROBLEM: Labeled data is expensive. Unlabeled images are abundant.
THE SOLUTION: Design a "pretext task" that creates labels from the DATA itself,
              learn good representations, then fine-tune on small labeled data.

THREE ERAS OF SELF-SUPERVISED LEARNING IN CV:
    1. HANDCRAFTED PRETEXT TASKS (2015-2019):
       - Rotation prediction (predict if image is rotated 0/90/180/270)
       - Jigsaw puzzle solving (predict the permutation of shuffled patches)
       - Colorization (predict color from grayscale)
       - Inpainting (predict missing pixels)

    2. CONTRASTIVE LEARNING (2019-2022):
       - SimCLR: Two augmentations of the SAME image => attract in latent space.
                 Two DIFFERENT images => repel.
       - MoCo: Momentum contrast with a dynamic queue.
       - BYOL: Bootstrap Your Own Latent — no negative samples needed!

    3. MASKED IMAGE MODELING (2022+):
       - MAE (Masked Autoencoders): Mask 75% of image patches, reconstruct them.
       - SimMIM, BEiT, etc.
       - Inspired by BERT in NLP.

STRUCTURE:
    A. Pretext task: Rotation prediction (simplest SSL task)
    B. Contrastive learning: SimCLR-style pairwise contrastive loss
    C. Conceptual overview of SSL evaluation

RUN: python 12_self_supervised_learning/exercises.py
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# SECTION 1: PRETEXT TASK — ROTATION PREDICTION
# ============================================================================
print("=" * 60)
print("SECTION 1: Rotation Prediction (Pretext Task)")
print("=" * 60)
# This is one of the simplest SSL tasks.
# 1. Take an unlabeled image
# 2. Randomly rotate it by 0, 90, 180, or 270 degrees
# 3. Train a CNN to predict WHICH rotation was applied
#
# The network learns to recognize object ORIENTATION, which requires
# understanding of object structure — useful features for downstream tasks!
#
# Reference: Gidaris et al., "Unsupervised Representation Learning by
#            Predicting Image Rotations" (ICLR 2018)

class RotationPredictor(nn.Module):
    """A simple CNN that predicts rotation angle (4-class classification)."""

    def __init__(self):
        super().__init__()
        # ---> FILL: Build a small CNN feature extractor ---
        # YOUR CODE HERE:
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4),  # 4 rotation classes: 0, 90, 180, 270
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Test rotation predictor
rot_model = RotationPredictor()
test_img = torch.randn(4, 1, 28, 28)
out_rot = rot_model(test_img)
print(f"Rotation predictor: input {test_img.shape} -> output {out_rot.shape}")
print(f"  (4 classes: 0=0deg, 1=90deg, 2=180deg, 3=270deg)")


# ---------------------------------------------------------------------------
# 1.1 Generate rotation-prediction training data
# ---------------------------------------------------------------------------
print("\n--- 1.1 Rotation Data Generator ---")

def generate_rotation_data(images, num_rotations=4):
    """
    Apply random rotations to images and create labels.

    Args:
        images: tensor of shape (N, C, H, W)
        num_rotations: number of rotation classes (typically 4)

    Returns:
        rotated_images, rotation_labels
    """
    N = images.shape[0]
    rotated_batch = []
    labels = []

    for i in range(N):
        # Pick a random rotation: 0, 1, 2, or 3 => 0, 90, 180, 270 degrees
        k = torch.randint(0, num_rotations, (1,)).item()

        # ---> FILL: Apply rotation ---
        # YOUR CODE HERE: torch.rot90(img, k, dims=[-2, -1])
        rotated = torch.rot90(images[i], k, dims=[-2, -1])
        rotated_batch.append(rotated)
        labels.append(k)

    return torch.stack(rotated_batch), torch.tensor(labels)


# Demonstrate rotation data
demo_img = torch.zeros(1, 28, 28)
demo_img[0, 10:18, 13:15] = 1.0  # vertical bar

fig, axes = plt.subplots(1, 4, figsize=(10, 3))
for k, ax in enumerate(axes):
    rotated = torch.rot90(demo_img, k, dims=[-2, -1])
    ax.imshow(rotated[0], cmap="gray")
    ax.set_title(f"k={k} -> {k*90}deg")
    ax.axis("off")
plt.suptitle("Rotation Prediction Pretext Task")
plt.tight_layout()
plt.savefig("12_self_supervised_learning/rotation_task.png", dpi=100)
print("[Saved] rotation_task.png")
plt.close()


# ---------------------------------------------------------------------------
# 1.2 Train rotation predictor on MNIST (ignoring the labels!)
# ---------------------------------------------------------------------------
print("\n--- 1.2 Training Rotation Predictor on Unlabeled MNIST ---")
from torchvision import datasets, transforms

mnist_transform = transforms.ToTensor()
mnist_all = datasets.MNIST(root="./data", train=True, download=True, transform=mnist_transform)

# Create rotation data from unlabeled images (IGNORING digit labels!)
rot_model = RotationPredictor().to(device)
optimizer_rot = optim.Adam(rot_model.parameters(), lr=0.001)
criterion_rot = nn.CrossEntropyLoss()

# We'll train on a subset for speed
subset_indices = torch.randperm(len(mnist_all))[:2000]
subset_images = torch.stack([mnist_all[i][0] for i in subset_indices])

print("Training rotation predictor (self-supervised — no labels!)...")
for epoch in range(10):
    # Generate batch of rotation data
    rot_images, rot_labels = generate_rotation_data(subset_images)
    rot_images, rot_labels = rot_images.to(device), rot_labels.to(device)

    optimizer_rot.zero_grad()
    preds = rot_model(rot_images)
    loss = criterion_rot(preds, rot_labels)
    loss.backward()
    optimizer_rot.step()

    acc = (preds.argmax(dim=1) == rot_labels).float().mean()
    if epoch % 3 == 0:
        print(f"  Epoch {epoch+1:2d}: loss={loss.item():.4f}, acc={acc.item():.4f}")

print(f"Final rotation prediction accuracy: {acc.item():.4f}")


# ============================================================================
# SECTION 2: CONTRASTIVE LEARNING — SimCLR CONCEPTS
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Contrastive Learning (SimCLR)")
print("=" * 60)
# SimCLR (Chen et al., 2020) showed that a simple contrastive framework
# can match supervised pre-training.
#
# Idea:
#   1. Take an image, apply TWO random augmentations => x_i and x_j
#      (these are a "positive pair" — two views of the SAME image)
#   2. All other images in the batch are "negative samples"
#   3. Train an encoder f such that:
#        - f(x_i) and f(x_j) are CLOSE in the embedding space
#        - f(x_i) and f(x_k) for k != i are FAR apart
#
# NT-Xent Loss (Normalized Temperature-scaled Cross Entropy):
#   For a positive pair (i, j) in a batch of 2N augmented images:
#   L(i,j) = -log( exp(sim(zi, zj) / tau) / sum_{k != i} exp(sim(zi, zk) / tau) )
#
#   where sim(a, b) = cosine similarity = a^T b / (||a|| * ||b||)
#         zi = f(x_i) / ||f(x_i)||  (L2-normalized embedding)
#         tau = temperature (controls sharpness of distribution)

# ---> FILL: Implement the NT-Xent contrastive loss ---
# YOUR CODE HERE:

def nt_xent_loss(z1, z2, temperature=0.5):
    """
    NT-Xent contrastive loss for a batch of positive pairs.

    Args:
        z1: L2-normalized embeddings, shape (N, D)
        z2: L2-normalized embeddings, shape (N, D)
        temperature: temperature scaling parameter

    Returns:
        loss: scalar
    """
    N = z1.shape[0]

    # Concatenate both views: (2N, D)
    z = torch.cat([z1, z2], dim=0)

    # Compute pairwise cosine similarity matrix: (2N, 2N)
    sim = z @ z.T        # cosine similarity (since z is normalized)
    sim = sim / temperature

    # For each sample, mask out self-similarity
    # We create labels: for sample i, its positive is at (i+N)%(2N)
    # Sample 0 matches sample N, sample 1 matches sample N+1, etc.
    labels = torch.cat([torch.arange(N, 2*N), torch.arange(N)], dim=0).to(z.device)

    # Mask to remove self
    mask = torch.eye(2*N, device=z.device).bool()
    sim = sim.masked_fill(mask, float("-inf"))

    # Cross-entropy loss
    loss = F.cross_entropy(sim, labels)

    return loss


# Test contrastive loss
z1_test = F.normalize(torch.randn(8, 128), dim=1)
z2_test = F.normalize(torch.randn(8, 128), dim=1)
ntxent = nt_xent_loss(z1_test, z2_test)
print(f"NT-Xent loss (random): {ntxent.item():.4f}")
print(f"  Expected: ~log(2N) = log(16) = {np.log(16):.4f} (random chance for N=8)")

# Test with z1 == z2 (perfect alignment) => loss should be ~0
z1_perfect = F.normalize(torch.ones(8, 128), dim=1)
ntxent_perfect = nt_xent_loss(z1_perfect, z1_perfect)
print(f"NT-Xent loss (identical): {ntxent_perfect.item():.6f}")


# ============================================================================
# SECTION 3: SIMPLE CONTRASTIVE ENCODER
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: A Minimal SimCLR Pipeline")
print("=" * 60)

class ContrastiveEncoder(nn.Module):
    """
    A small encoder for contrastive learning experiments.
    f: image -> embedding vector.
    """
    def __init__(self, input_dim=784, hidden_dim=256, output_dim=64):
        super().__init__()
        # ---> FILL: Simple MLP encoder ---
        # YOUR CODE HERE:
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten
        h = self.encoder(x)
        return F.normalize(h, dim=1)  # L2 normalize for cosine similarity


class SimCLRProjector(nn.Module):
    """
    SimCLR uses a projection head g during contrastive training.
    Only the encoder f is used for downstream tasks.

    f: image -> representation h
    g(h): h -> projection z (used for contrastive loss, then DISCARDED)

    The projection head improves representation quality (Chen et al. 2020).
    """
    def __init__(self, encoder, input_dim=64, proj_dim=32):
        super().__init__()
        self.encoder = encoder
        self.projector = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return F.normalize(z, dim=1), h  # projected AND representation


# Test contrastive encoder
enc = ContrastiveEncoder()
simclr_model = SimCLRProjector(enc)
test_imgs = torch.randn(8, 1, 28, 28)
z, h = simclr_model(test_imgs)
print(f"\nSimCLR: input {test_imgs.shape} -> z {z.shape}, h {h.shape}")


# ============================================================================
# SECTION 4: BUILDING POSITIVE PAIRS (DATA AUGMENTATION)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Creating Positive Pairs via Augmentation")
print("=" * 60)
# In SimCLR, a "positive pair" is created by applying two DIFFERENT random
# augmentations to the SAME image.
#
# Key augmentations for contrastive learning:
#   - Random cropping (the most important one!)
#   - Random horizontal flip
#   - Color jittering (brightness, contrast, saturation, hue)
#   - Random grayscale
#   - Gaussian blur


# ### EXERCISE 01: Design a contrastive augmentation pipeline ###
# ---> FILL: Create appropriate augmentations for contrastive learning ---
# YOUR CODE HERE:

def contrastive_augmentation(img_tensor, img_size=28):
    """
    Apply a random augmentation to an image tensor.
    img_tensor: (1, H, W) tensor with values in [0, 1].
    Returns a differently augmented version.
    """
    # Random crop then resize back
    # For simplicity with MNIST, we'll use random affine transforms
    if torch.rand(1) > 0.5:
        # Random horizontal flip (safe for MNIST digits except 6/9)
        img_tensor = torch.flip(img_tensor, dims=[-1])

    # Add small random noise
    if torch.rand(1) > 0.5:
        noise = torch.randn_like(img_tensor) * 0.05
        img_tensor = torch.clamp(img_tensor + noise, 0, 1)

    return img_tensor


# Visualize positive pairs
from torchvision import datasets, transforms
mnist_vis = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(8):
    img, _ = mnist_vis[i]
    axes[0, i].imshow(img.squeeze(), cmap="gray")
    axes[0, i].set_title("Original"); axes[0, i].axis("off")

    aug = contrastive_augmentation(img.clone())
    axes[1, i].imshow(aug.squeeze(), cmap="gray")
    axes[1, i].set_title("Augmented"); axes[1, i].axis("off")
axes[0, 0].set_ylabel("View 1")
axes[1, 0].set_ylabel("View 2 (Pos. Pair)")
plt.suptitle("Contrastive Learning: Positive Pairs via Augmentation")
plt.tight_layout()
plt.savefig("12_self_supervised_learning/positive_pairs.png", dpi=100)
print("[Saved] positive_pairs.png")
plt.close()


# ============================================================================
# SECTION 5: TRAIN A MINIMAL CONTRASTIVE MODEL
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Train Minimal Contrastive Model on MNIST")
print("=" * 60)

# Prepare data (unlabeled — we ignore labels!)
mnist_ssl = datasets.MNIST(root="./data", train=True, download=True,
                           transform=transforms.Compose([transforms.ToTensor()]))
# Use a subset for fast training
ssl_indices = torch.randperm(len(mnist_ssl))[:1000]
ssl_images = torch.stack([mnist_ssl[i][0] for i in ssl_indices])

encoder = ContrastiveEncoder(input_dim=784, hidden_dim=256, output_dim=64)
model_ssl = SimCLRProjector(encoder, input_dim=64, proj_dim=32).to(device)
optimizer_ssl = optim.Adam(model_ssl.parameters(), lr=0.001)

print("Contrastive pre-training (self-supervised — no labels!)...")
for epoch in range(20):
    model_ssl.train()

    # Create two augmented views of each image
    v1_list, v2_list = [], []
    for img in ssl_images:
        v1_list.append(contrastive_augmentation(img.clone()))
        v2_list.append(contrastive_augmentation(img.clone()))

    v1 = torch.stack(v1_list).to(device)
    v2 = torch.stack(v2_list).to(device)

    optimizer_ssl.zero_grad()
    z1, _ = model_ssl(v1)
    z2, _ = model_ssl(v2)
    loss = nt_xent_loss(z1, z2)
    loss.backward()
    optimizer_ssl.step()

    if epoch % 5 == 0:
        print(f"  Epoch {epoch+1:2d}: contrastive_loss={loss.item():.4f}")


# ============================================================================
# SECTION 6: EVALUATING SSL REPRESENTATIONS (LINEAR EVALUATION)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Linear Evaluation Protocol")
print("=" * 60)
# The STANDARD protocol to evaluate SSL representations:
#   1. Freeze the pre-trained encoder f
#   2. Train a LINEAR classifier on TOP of the frozen representations
#   3. Measure accuracy on a downstream task
#
# If the linear classifier performs well, the encoder has learned USEFUL
# features (linearly separable in the representation space).

# Prepare evaluation data (small labeled subset — simulating semi-supervised)
eval_transform = transforms.Compose([transforms.ToTensor()])
mnist_eval = datasets.MNIST(root="./data", train=False, download=True, transform=eval_transform)
eval_loader = DataLoader(mnist_eval, batch_size=256, shuffle=False)

# Use 100 labeled examples for training the linear classifier
label_indices = torch.randperm(len(mnist_eval))[:100]
labeled_imgs = torch.stack([mnist_eval[i][0] for i in label_indices])
labeled_lbls = torch.tensor([mnist_eval[i][1] for i in label_indices])

# Freeze encoder
encoder.eval()
for param in encoder.parameters():
    param.requires_grad = False

# Train a linear classifier on frozen features
linear_classifier = nn.Linear(64, 10).to(device)
optimizer_lc = optim.Adam(linear_classifier.parameters(), lr=0.01)
criterion_lc = nn.CrossEntropyLoss()

print("\nLinear evaluation: training a linear classifier on frozen features...")
for epoch in range(50):
    linear_classifier.train()
    optimizer_lc.zero_grad()

    with torch.no_grad():
        features = encoder(labeled_imgs.to(device))
    logits = linear_classifier(features)
    loss = criterion_lc(logits, labeled_lbls.to(device))
    loss.backward()
    optimizer_lc.step()

    if epoch % 10 == 0:
        acc = (logits.argmax(dim=1) == labeled_lbls.to(device)).float().mean()
        print(f"  Epoch {epoch+1:2d}: loss={loss.item():.4f}, train_acc={acc.item():.4f}")


# Test on full test set
linear_classifier.eval()
correct = 0
total = 0
with torch.no_grad():
    for imgs, lbls in eval_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        features = encoder(imgs)
        logits = linear_classifier(features)
        correct += logits.argmax(dim=1).eq(lbls).sum().item()
        total += len(lbls)

print(f"\nLinear evaluation accuracy (100 labeled samples): {correct/total:.4f}")
print(f"Random guessing baseline:                                 {1/10:.4f}")


# ============================================================================
# SECTION 7: SSL LANDSCAPE OVERVIEW
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 7: Modern SSL Landscape")
print("=" * 60)
# Major SSL families and their properties:

# CONTRASTIVE METHODS (require negative pairs):
#   - SimCLR (2020): Large batch, strong augmentations, projector head
#   - MoCo v2 (2020): Momentum encoder + dynamic queue => smaller batches
#
# NON-CONTRASTIVE METHODS (no negatives needed):
#   - BYOL (2020): Predictor network + stop-gradients, avoids collapse
#   - SimSiam (2021): Even simpler — just stop-gradient, no momentum
#   - DINO (2021): Self-distillation with ViTs, discovers object segments!
#
# MASKED IMAGE MODELING (MIM):
#   - MAE (2022): Mask 75% of patches, reconstruct missing ones
#   - BEiT (2021): Predict visual tokens (like BERT for images)
#   - I-JEPA (2023, Meta): Predict in latent space — state-of-the-art

print("Modern SSL Methods (2020-2024):")
print("  Contrastive:  SimCLR, MoCo v2/v3")
print("  Non-contrastive: BYOL, SimSiam, DINO, DINOv2")
print("  Masked Image Modeling: MAE, BEiT, SimMIM, I-JEPA")
print()
print("Which to use? DINOv2 for ViTs, MAE for ViT pre-training,")
print("SimCLR-style for understanding fundamentals.")
print()

# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. What makes contrastive learning SELF-supervised? Where do "labels" come from?
# 2. Why does SimCLR need large batch sizes (4096+) while MoCo doesn't?
#    (Hint: more negatives means better contrastive signal)
# 3. What is the "collapse" problem in SSL and how do BYOL/SimSiam prevent it?
# 4. Why do we DISCARD the projection head after contrastive training?
# 5. How does MAE (Masked Autoencoder) differ from BERT?
#    (BERT masks text tokens, MAE masks image patches)

print("\n" + "=" * 60)
print("CHAPTER 12 COMPLETE — You understand self-supervised learning.")
print("=" * 60)
print("\n" + "=" * 60)
print("CONGRATULATIONS! You've completed the entire curriculum.")
print("You are now ready for a Master's programme in Computer Vision DL.")
print("=" * 60)
