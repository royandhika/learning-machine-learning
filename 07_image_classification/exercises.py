"""
=============================================================================
CHAPTER 07: IMAGE CLASSIFICATION — TRANSFER LEARNING & BEYOND
=============================================================================
GOAL: Go beyond MNIST to real-world images (CIFAR-10, ImageNet).
      Master transfer learning, data augmentation, fine-tuning strategies.

KEY INSIGHT: Training a CNN from scratch on a small dataset is HARD and often
             fails. TRANSFER LEARNING — using a model pre-trained on ImageNet
             (1.2M images, 1000 classes) — is the practical solution.
             The early layers learn universal features (edges, textures);
             only the later layers need dataset-specific retraining.

RUN: python 07_image_classification/exercises.py
=============================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
import time

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# SECTION 1: PREPARING CIFAR-10
# ============================================================================
print("=" * 60)
print("SECTION 1: CIFAR-10 — Real-World Image Classification")
print("=" * 60)
# CIFAR-10: 50k training images, 10k test images
# 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
# Each image: 32x32 RGB (3 channels)

# ---> FILL: Create appropriate transforms for training and testing ---
# TRAIN transforms: random horizontal flip, random crop, color jitter, normalize
# TEST transforms: only normalize (no augmentation!)
# YOUR CODE HERE:

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])


cifar_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
cifar_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=test_transform)

train_loader = DataLoader(cifar_train, batch_size=128, shuffle=True, num_workers=0)
test_loader = DataLoader(cifar_test, batch_size=128, shuffle=False, num_workers=0)

print(f"Training samples: {len(cifar_train)}, Test samples: {len(cifar_test)}")
print(f"Classes: {cifar_train.classes}")

# Visualize some augmented samples
fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for i, ax in enumerate(axes.flat):
    img, label = cifar_train[i]
    # Denormalize for display
    img_disp = img.numpy().transpose(1, 2, 0)
    img_disp = img_disp * np.array(CIFAR_STD) + np.array(CIFAR_MEAN)
    img_disp = np.clip(img_disp, 0, 1)
    ax.imshow(img_disp)
    ax.set_title(cifar_train.classes[label], fontsize=8)
    ax.axis("off")
plt.suptitle("CIFAR-10 Augmented Training Samples")
plt.tight_layout()
plt.savefig("07_image_classification/cifar_samples.png", dpi=100)
print("[Saved] cifar_samples.png")
plt.close()


# ============================================================================
# SECTION 2: TRAINING FROM SCRATCH (BASELINE)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Training a Small CNN from Scratch (Baseline)")
print("=" * 60)

class CIFAR10_CNN(nn.Module):
    """A modest CNN designed for 32x32 CIFAR images."""

    def __init__(self, num_classes=10):
        super().__init__()
        # Use a series of blocks: [Conv -> BN -> ReLU] repeated
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # output: (256, 1, 1) — adaptive!
        )

        # ---> FILL: The classifier head ---
        # Input is 256 (channels) * 1 * 1 = 256
        # YOUR CODE HERE:
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Quick test
m = CIFAR10_CNN()
print(f"CIFAR10_CNN params: {sum(p.numel() for p in m.parameters()):,}")
print(f"Output shape test: {m(torch.randn(2, 3, 32, 32)).shape}")


# ============================================================================
# SECTION 3: TRANSFER LEARNING WITH RESNET
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Transfer Learning with ResNet-18")
print("=" * 60)
# ResNet (Residual Network) introduced SKIP CONNECTIONS:
#   output = F(x) + x   (the input is added to the output)
# This allows gradients to flow directly through deep networks, solving the
# vanishing gradient problem and enabling networks with 100+ layers.

# TWO strategies for using pre-trained models:
#
# Strategy A: "Feature Extractor" (frozen backbone)
#   - Load pre-trained weights
#   - Freeze all layers except the final classifier
#   - Train only the classifier head
#   - Used when: your dataset is SMALL and/or similar to ImageNet
#
# Strategy B: "Fine-tuning" (unfreeze some or all layers)
#   - Load pre-trained weights
#   - Train the classifier + optionally fine-tune later layers
#   - Used when: your dataset is LARGE enough to not overfit

# ---> FILL: Implement transfer learning with ResNet-18 ---
# YOUR CODE HERE:

def build_resnet18_transfer(num_classes=10, freeze_backbone=True):
    """
    Build a ResNet-18 for transfer learning on CIFAR-10.

    Key modifications for CIFAR-10 (32x32 images):
      1. Replace the first conv (7x7, stride=2) with 3x3, stride=1 (no pool)
         because 32x32 images don't need aggressive downsampling.
      2. Replace the final FC layer with one for CIFAR classes.
      3. Optionally freeze the backbone.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Modify first layer for CIFAR-10 (32x32 instead of 224x224)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # remove the initial max pool

    # Replace the final fully-connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    # Freeze backbone if requested
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "fc" not in name:  # don't freeze the new classifier
                param.requires_grad = False

    return model


resnet_model = build_resnet18_transfer(num_classes=10, freeze_backbone=True)
total_params = sum(p.numel() for p in resnet_model.parameters())
trainable_params = sum(p.numel() for p in resnet_model.parameters() if p.requires_grad)
print(f"ResNet-18: {total_params:,} total params, {trainable_params:,} trainable")
print(f"Fraction trainable: {trainable_params / total_params * 100:.1f}%")


# ============================================================================
# SECTION 4: TRAINING UTILITIES
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Training Pipeline")
print("=" * 60)

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0; self.avg = 0; self.sum = 0; self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ---> FILL: Complete the training and evaluation functions ---
# YOUR CODE HERE:

def train_epoch(model, loader, criterion, optimizer, device, scheduler=None):
    model.train()
    losses = AverageMeter()
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        losses.update(loss.item(), inputs.size(0))
        correct += outputs.argmax(dim=1).eq(targets).sum().item()
        total += targets.size(0)

        if scheduler is not None:
            scheduler.step()

    return losses.avg, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    losses = AverageMeter()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            losses.update(loss.item(), inputs.size(0))
            correct += outputs.argmax(dim=1).eq(targets).sum().item()
            total += targets.size(0)

    return losses.avg, correct / total


# ============================================================================
# SECTION 5: TRAINING COMPARISON — SCRATCH vs TRANSFER
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Scratch vs Transfer Learning")
print("=" * 60)
# We'll train both for a few epochs to show the difference.

def train_model(model, train_loader, test_loader, epochs, lr, device, name):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0

    for epoch in range(epochs):
        t0 = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scheduler)
        test_loss, test_acc = validate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc

        print(f"[{name}] Epoch {epoch+1:2d}/{epochs} | "
              f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
              f"test_loss: {test_loss:.4f} | test_acc: {test_acc:.4f} | "
              f"time: {time.time() - t0:.1f}s")

    print(f"[{name}] Best test accuracy: {best_acc:.4f}\n")
    return history


# Train from scratch (quick — only 5 epochs for demonstration)
scratch_model = CIFAR10_CNN().to(device)
print(f"Training CIFAR10_CNN from scratch ({sum(p.numel() for p in scratch_model.parameters()):,} params)...")
hist_scratch = train_model(scratch_model, train_loader, test_loader, epochs=5, lr=0.001,
                           device=device, name="Scratch CNN")

# Train transfer ResNet (frozen backbone — only classifier trains)
resnet_model = build_resnet18_transfer(num_classes=10, freeze_backbone=True).to(device)
print(f"Training ResNet-18 transfer (trainable params: {sum(p.numel() for p in resnet_model.parameters() if p.requires_grad):,})...")
hist_transfer = train_model(resnet_model, train_loader, test_loader, epochs=5, lr=0.001,
                            device=device, name="Transfer ResNet")

# Plot comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(hist_scratch["test_acc"], marker="o", label="From Scratch")
ax1.plot(hist_transfer["test_acc"], marker="s", label="Transfer ResNet")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Test Accuracy")
ax1.set_title("From Scratch vs Transfer Learning")
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(hist_scratch["train_loss"], marker="o", label="Scratch (Train)")
ax2.plot(hist_transfer["train_loss"], marker="s", label="Transfer (Train)")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
ax2.set_title("Training Loss")
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("07_image_classification/scratch_vs_transfer.png", dpi=100)
print("[Saved] scratch_vs_transfer.png")
plt.close()


# ============================================================================
# SECTION 6: FINE-TUNING STRATEGIES
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Fine-Tuning Strategies")
print("=" * 60)
# After initial training of the classifier head, you can "unfreeze" the
# backbone and fine-tune it at a LOW learning rate.
#
# Strategy: "Discriminative Fine-Tuning"
#   - Different learning rates for different layers
#   - Early layers: very low LR (features are general, don't want to destroy them)
#   - Later layers: medium LR
#   - Classifier head: highest LR

# ### EXERCISE 01: Implement discriminative learning rates ###
# YOUR CODE HERE: Build a model with different LR for backbone vs head.

# For simplicity, we'll implement just two LR groups: backbone and head
def get_discriminative_params(model, backbone_lr=1e-5, head_lr=1e-3):
    """
    Separate model parameters into backbone (low LR) and head (high LR).
    """
    head_params = []
    backbone_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # ---> FILL: Identify head parameters (usually named 'fc' or 'classifier') ---
        # YOUR CODE HERE:
        if 'fc' in name or 'classifier' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr},
    ]


# Demonstrate
resnet_ft = build_resnet18_transfer(num_classes=10, freeze_backbone=False).to(device)
param_groups = get_discriminative_params(resnet_ft, backbone_lr=1e-5, head_lr=1e-3)
print(f"Backbone params group: {len(param_groups[0]['params'])} tensors")
print(f"Head params group:     {len(param_groups[1]['params'])} tensors")


# ============================================================================
# SECTION 7: DATA AUGMENTATION DEEP DIVE
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 7: Data Augmentation Deep Dive")
print("=" * 60)
# Data augmentation is ESSENTIAL.  It's the cheapest way to increase your
# effective dataset size and prevent overfitting.
#
# Key augmentations for image classification:
#   - RandomHorizontalFlip  (always for natural images)
#   - RandomCrop (+ padding)
#   - ColorJitter (brightness, contrast, saturation, hue)
#   - RandomRotation
#   - RandomErasing (Cutout) — masks out a random rectangle
#
# ADVANCED: MixUp, CutMix — mixing two images and their labels

# ### EXERCISE 02: Implement CutMix augmentation ###
# CutMix: replaces a rectangular region of image A with image B,
#         and mixes labels proportionally to the area ratio.

# ---> FILL: Implement the CutMix function ---
# YOUR CODE HERE:

def cutmix(data, targets, alpha=1.0):
    """
    Apply CutMix augmentation to a batch.

    Args:
        data: tensor of shape (B, C, H, W)
        targets: tensor of shape (B,)
        alpha: parameter for Beta distribution (controls mix ratio)

    Returns:
        mixed_data, mixed_targets, lam
    """
    batch_size = data.size(0)

    # Sample mixing ratio from Beta distribution
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)  # ensure lam >= 0.5 (avoid too-small patches)

    # Random permutation of batch
    rand_idx = torch.randperm(batch_size)

    # ---> FILL: Compute the bounding box for CutMix ---
    # YOUR CODE HERE:
    H, W = data.shape[2], data.shape[3]
    cut_h = int(H * np.sqrt(1 - lam))
    cut_w = int(W * np.sqrt(1 - lam))

    # Random position for the cutout
    cx = np.random.randint(0, W)
    cy = np.random.randint(0, H)

    # Bounding box coordinates (clamped to image bounds)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(W, cx + cut_w // 2)
    y2 = min(H, cy + cut_h // 2)

    # Replace the region
    mixed_data = data.clone()
    mixed_data[:, :, y1:y2, x1:x2] = data[rand_idx, :, y1:y2, x1:x2]

    # Adjust lambda to the actual area ratio
    actual_lam = 1 - ((x2 - x1) * (y2 - y1)) / (H * W)

    # Mix labels (one-hot style for CrossEntropyLoss)
    return mixed_data, targets, targets[rand_idx], actual_lam


# Test CutMix
test_batch = torch.randn(4, 3, 32, 32)
test_labels = torch.arange(4)
mixed_data, ya, yb, lam_val = cutmix(test_batch, test_labels)
print(f"\nCutMix test: lam={lam_val:.3f}, ya={ya}, yb={yb}")

# CutMix loss: lam * CrossEntropy(mixed_output, ya) + (1-lam) * CrossEntropy(mixed_output, yb)
# This is left as an exercise to integrate into the training loop!


# ============================================================================
# SECTION 8: MODEL SAVING BEST PRACTICES
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 8: Checkpointing")
print("=" * 60)

def save_checkpoint(model, optimizer, epoch, best_acc, filename):
    """
    Save a training checkpoint (for resuming).
    This saves model state, optimizer state, and metadata.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_acc": best_acc,
    }
    torch.save(checkpoint, filename)
    print(f"Checkpoint saved to {filename}")


# Save the best ResNet model
save_checkpoint(resnet_model, optim.Adam(resnet_model.parameters()),
                epoch=5, best_acc=max(hist_transfer["test_acc"]),
                filename="07_image_classification/best_model.pth")


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why normalize images to mean=0, std=1? What happens if you don't?
# 2. Why does transfer learning work even when the pre-training task (ImageNet)
#    is different from your target task (CIFAR-10)?
# 3. When should you freeze the backbone vs fine-tune the entire network?
# 4. What is the difference between RandomCrop and CenterCrop?
#    Why use RandomCrop during training but CenterCrop during testing?
# 5. Why does AdaptiveAvgPool2d(1) replace the need for a fixed-size FC layer?

print("\n" + "=" * 60)
print("CHAPTER 07 COMPLETE — You can handle any image classification task.")
print("=" * 60)
