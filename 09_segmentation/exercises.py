"""
=============================================================================
CHAPTER 09: IMAGE SEGMENTATION — PIXEL-LEVEL UNDERSTANDING
=============================================================================
GOAL: Master semantic segmentation. Build UNet from scratch. Understand the
      encoder-decoder architecture, skip connections, and pixel-wise loss.

WHAT IS SEGMENTATION?
    Classification:  "This image contains a cat"          (image -> label)
    Detection:       "There's a cat at (x,y,w,h)"          (image -> boxes)
    Segmentation:    "EVERY PIXEL at (i,j) is 'cat'"       (image -> pixel map)

TYPES:
    Semantic segmentation:  Classify each pixel into a class (all cats = same)
    Instance segmentation:  Identify each INSTANCE separately (cat #1 vs cat #2)
    Panoptic segmentation:  Semantic + Instance combined

THE UNET ARCHITECTURE (2015, Ronneberger et al.):
    Encoder (contracting path):  Series of convolutions + max-pooling.
                                  Captures "what" (semantic info).
    Decoder (expanding path):    Series of up-convolutions + concatenations.
                                  Recovers "where" (spatial info).
    Skip connections:            Concatenate encoder features with decoder
                                  at the same spatial resolution.  This
                                  preserves fine details that would otherwise
                                  be lost in the bottleneck.

RUN: python 09_segmentation/exercises.py
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# SECTION 1: DOUBLE CONVOLUTION — THE UNET BUILDING BLOCK
# ============================================================================
print("=" * 60)
print("SECTION 1: The DoubleConv Block")
print("=" * 60)

class DoubleConv(nn.Module):
    """
    (Conv2d -> BN -> ReLU) x 2
    This is the basic building block repeated throughout UNet.

    Why two convolutions?  A single 3x3 conv has a 3x3 receptive field.
    Two stacked 3x3 convs have a 5x5 receptive field (same as one 5x5)
    but with fewer parameters AND more non-linearity.
    """
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        # ---> FILL: Implement DoubleConv ---
        # YOUR CODE HERE:
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


# Test
dc = DoubleConv(3, 64)
test_out = dc(torch.randn(2, 3, 128, 128))
print(f"DoubleConv: input (2,3,128,128) -> output {test_out.shape}")  # (2,64,128,128)


# ============================================================================
# SECTION 2: THE COMPLETE UNET
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: UNet Implementation")
print("=" * 60)

class Down(nn.Module):
    """Downsampling: MaxPool then DoubleConv.  Halves spatial size, doubles channels."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upsampling: transposed convolution (or bilinear up + conv).
    Then concatenate with the skip connection from the encoder.
    Then DoubleConv.
    """
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        if bilinear:
            # Bilinear upsampling + regular conv (lower memory, faster)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # Transposed convolution (learnable upsampling)
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        Args:
            x1: features from the decoder (lower resolution, being upsampled)
            x2: features from the encoder skip connection (higher resolution)
        """
        # ---> FILL: Upsample x1 and concatenate with x2 ---
        # YOUR CODE HERE:
        x1 = self.up(x1)

        # Handle shape mismatch (if input dimensions are odd)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                         diffY // 2, diffY - diffY // 2])

        # Concatenate along the channel dimension
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet for semantic segmentation.

    Architecture:
        Encoder:  Down -> Down -> Down -> Down
        Bottleneck: DoubleConv
        Decoder:  Up -> Up -> Up -> Up  (each with skip connections)
        Output:  Conv2d(num_classes) + softmax (optional)

    Typical input:  (B, 3, H, W)  RGB image
    Typical output: (B, num_classes, H, W)  logits per pixel
    """
    def __init__(self, n_channels=3, n_classes=1, bilinear=True):
        """
        Args:
            n_channels: input channels (3 for RGB, 1 for grayscale)
            n_classes: output channels / number of classes
            bilinear: use bilinear upsampling instead of transposed conv
        """
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # Encoder
        self.inc = DoubleConv(n_channels, 64)          # (B, 64, H, W)
        self.down1 = Down(64, 128)                     # (B, 128, H/2, W/2)
        self.down2 = Down(128, 256)                    # (B, 256, H/4, W/4)
        self.down3 = Down(256, 512)                    # (B, 512, H/8, W/8)

        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)         # (B, 1024//factor, H/16, W/16)

        # ---> FILL: Define decoder (Up) layers ---
        # YOUR CODE HERE:
        self.up1 = Up(1024, 512 // factor, bilinear)   # + skip from down3
        self.up2 = Up(512, 256 // factor, bilinear)    # + skip from down2
        self.up3 = Up(256, 128 // factor, bilinear)    # + skip from down1
        self.up4 = Up(128, 64, bilinear)              # + skip from inc

        # Output layer
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder (contracting path) — save intermediate outputs for skip connections
        x1 = self.inc(x)         # (B, 64, H, W)
        x2 = self.down1(x1)      # (B, 128, H/2, W/2)
        x3 = self.down2(x2)      # (B, 256, H/4, W/4)
        x4 = self.down3(x3)      # (B, 512, H/8, W/8)
        x5 = self.down4(x4)      # (B, 1024//factor, H/16, W/16)

        # Decoder (expanding path) — use skip connections
        x = self.up1(x5, x4)     # -> (B, 512//factor, H/8, W/8)
        x = self.up2(x, x3)      # -> (B, 256//factor, H/4, W/4)
        x = self.up3(x, x2)      # -> (B, 128//factor, H/2, W/2)
        x = self.up4(x, x1)      # -> (B, 64, H, W)

        return self.outc(x)


# Test UNet
unet = UNet(n_channels=3, n_classes=3, bilinear=True)
test_img = torch.randn(2, 3, 256, 256)
out = unet(test_img)
print(f"\nUNet: input {test_img.shape} -> output {out.shape}")
print(f"UNet parameters: {sum(p.numel() for p in unet.parameters()):,}")


# ============================================================================
# SECTION 3: SEGMENTATION LOSS FUNCTIONS
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Loss Functions for Segmentation")
print("=" * 60)

# Binary Cross-Entropy (pixel-wise):
#   L_BCE = -(1/N) * sum(y * log(p) + (1-y) * log(1-p))
#   Simple but biased toward the background class (class imbalance).

# Dice Loss (based on Dice coefficient / F1 score):
#   Dice = 2 * |A ∩ B| / (|A| + |B|) = 2*TP / (2*TP + FP + FN)
#   L_Dice = 1 - Dice
#   Handles class imbalance much better than BCE.

# Combined BCE + Dice is common in practice.

# ---> FILL: Implement Dice Loss ---
# YOUR CODE HERE:

class DiceLoss(nn.Module):
    """
    Dice loss for segmentation.
    Works well for imbalanced datasets (few foreground pixels, many background).
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        """
        Args:
            preds:  (N, 1, H, W) after sigmoid — probabilities
            targets: (N, 1, H, W) binary ground truth masks (0 or 1)
        """
        # Flatten
        preds = preds.view(-1)
        targets = targets.view(-1)

        intersection = (preds * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (preds.sum() + targets.sum() + self.smooth)

        return 1 - dice


# Combined BCE + Dice loss
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, preds, targets):
        return self.bce_weight * self.bce(preds, targets) + (1 - self.bce_weight) * self.dice(preds, targets)


# Test losses
pred = torch.sigmoid(torch.randn(4, 1, 64, 64))
# Create a target with ~20% foreground (class imbalance!)
target = (torch.rand(4, 1, 64, 64) > 0.8).float()

dice_loss = DiceLoss()
combined_loss = BCEDiceLoss()

print(f"Dice Loss:        {dice_loss(pred, target).item():.4f}")
print(f"BCE Loss:         {nn.BCELoss()(pred, target).item():.4f}")
print(f"BCE + Dice Loss:  {combined_loss(pred, target).item():.4f}")


# ============================================================================
# SECTION 4: IoU METRIC — THE SEGMENTATION SCORE
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: IoU / Jaccard Index for Segmentation")
print("=" * 60)

# ---> FILL: Implement per-class IoU ---
# YOUR CODE HERE:

def compute_iou_per_class(pred_mask, true_mask, num_classes):
    """
    Compute IoU for each class.

    Args:
        pred_mask:  (H, W) integer predicted labels
        true_mask:  (H, W) integer ground truth labels
        num_classes: total number of classes

    Returns:
        ious: list of IoU per class
        mean_iou: mean over all classes
    """
    ious = []
    for cls in range(num_classes):
        pred_cls = (pred_mask == cls)
        true_cls = (true_mask == cls)
        intersection = (pred_cls & true_cls).sum().float()
        union = (pred_cls | true_cls).sum().float()
        if union == 0:
            iou = float("nan")
        else:
            iou = (intersection / union).item()
        ious.append(iou)

    valid_ious = [i for i in ious if not np.isnan(i)]
    mean_iou = np.mean(valid_ious) if valid_ious else 0.0

    return ious, mean_iou


# Test with random masks
np.random.seed(1)
pred_mask = np.random.randint(0, 3, (64, 64))
true_mask = np.random.randint(0, 3, (64, 64))
ious, miou = compute_iou_per_class(pred_mask, true_mask, 3)
print(f"Random masks: IoUs = {[f'{i:.3f}' if not np.isnan(i) else 'nan' for i in ious]}, mIoU = {miou:.3f}")


# ============================================================================
# SECTION 5: SYNTHETIC SEGMENTATION DATASET
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Synthetic Segmentation Data")
print("=" * 60)
# For learning, we'll generate simple shapes (circles, rectangles) on a
# canvas and create masks.  This lets us train UNet without downloading
# large datasets.

class ShapeDataset(Dataset):
    """
    Synthetic segmentation dataset.
    Each image contains 0-3 random shapes (circles or rectangles).
    The mask contains integer class labels per pixel.
    Classes: 0=background, 1=circle, 2=rectangle
    """
    def __init__(self, num_samples=500, size=128, num_classes=3):
        self.num_samples = num_samples
        self.size = size
        self.num_classes = num_classes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Create blank canvas
        image = np.zeros((self.size, self.size, 3), dtype=np.float32)
        mask = np.zeros((self.size, self.size), dtype=np.int64)

        num_shapes = np.random.randint(1, 4)
        for _ in range(num_shapes):
            cls = np.random.randint(1, self.num_classes)  # skip background
            color = np.random.rand(3) * 0.8 + 0.2
            center_x = np.random.randint(20, self.size - 20)
            center_y = np.random.randint(20, self.size - 20)

            if cls == 1:  # circle
                radius = np.random.randint(10, 30)
                Y, X = np.ogrid[:self.size, :self.size]
                dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
                shape_mask = dist <= radius
            elif cls == 2:  # rectangle
                w = np.random.randint(10, 40)
                h = np.random.randint(10, 40)
                x1 = max(0, center_x - w // 2)
                x2 = min(self.size, center_x + w // 2)
                y1 = max(0, center_y - h // 2)
                y2 = min(self.size, center_y + h // 2)
                shape_mask = np.zeros((self.size, self.size), dtype=bool)
                shape_mask[y1:y2, x1:x2] = True
            else:
                continue

            # Draw on image and mask (class overlays previous)
            image[shape_mask] = color
            mask[shape_mask] = cls

        # Convert to tensors
        image_t = torch.from_numpy(image.transpose(2, 0, 1))  # (C, H, W)
        mask_t = torch.from_numpy(mask).long()                  # (H, W)
        return image_t, mask_t


# Generate and visualize samples
ds = ShapeDataset(num_samples=5, size=128)
fig, axes = plt.subplots(2, 5, figsize=(14, 5))
for i in range(5):
    img, msk = ds[i]
    axes[0, i].imshow(img.numpy().transpose(1, 2, 0))
    axes[0, i].set_title(f"Sample {i}"); axes[0, i].axis("off")
    axes[1, i].imshow(msk.numpy(), cmap="viridis", vmin=0, vmax=2)
    axes[1, i].axis("off")
axes[1, 0].set_ylabel("Mask")
plt.suptitle("Synthetic Segmentation Data\n(black=bg, teal=circle, yellow=rect)")
plt.tight_layout()
plt.savefig("09_segmentation/synth_data.png", dpi=100)
print("[Saved] synth_data.png")
plt.close()


# ============================================================================
# SECTION 6: TRAIN UNET ON SYNTHETIC DATA
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Training UNet")
print("=" * 60)

# Create dataset and dataloader
train_ds = ShapeDataset(num_samples=1000, size=128)
test_ds = ShapeDataset(num_samples=200, size=128)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

# Model, loss, optimizer
unet_model = UNet(n_channels=3, n_classes=3, bilinear=True).to(device)
criterion_ce = nn.CrossEntropyLoss()
optimizer = optim.Adam(unet_model.parameters(), lr=0.001)

print("Training UNet on synthetic shapes (5 epochs)...")
for epoch in range(5):
    unet_model.train()
    epoch_loss = 0.0
    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = unet_model(images)  # (B, 3, 128, 128)
        loss = criterion_ce(outputs, masks)  # CrossEntropyLoss expects (B,C,H,W) & (B,H,W)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    # Evaluate
    unet_model.eval()
    test_loss = 0.0
    all_ious = []
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = unet_model(images)
            test_loss += criterion_ce(outputs, masks).item()
            preds = outputs.argmax(dim=1).cpu().numpy()
            for b in range(len(images)):
                _, miou = compute_iou_per_class(preds[b], masks.cpu().numpy()[b], 3)
                all_ious.append(miou)

    print(f"Epoch {epoch+1}: train_loss={epoch_loss/len(train_loader):.4f}, "
          f"test_loss={test_loss/len(test_loader):.4f}, mIoU={np.mean(all_ious):.4f}")

# Visualize some predictions
unet_model.eval()
vis_loader = DataLoader(test_ds, batch_size=3, shuffle=True)
images, masks = next(iter(vis_loader))
images = images.to(device)
with torch.no_grad():
    outputs = unet_model(images)
    preds = outputs.argmax(dim=1).cpu().numpy()

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for i in range(3):
    axes[0, i].imshow(images[i].cpu().numpy().transpose(1, 2, 0))
    axes[0, i].set_title("Input"); axes[0, i].axis("off")
    axes[1, i].imshow(masks[i].numpy(), cmap="viridis", vmin=0, vmax=2)
    axes[1, i].set_title("Ground Truth"); axes[1, i].axis("off")
    axes[2, i].imshow(preds[i], cmap="viridis", vmin=0, vmax=2)
    axes[2, i].set_title("Prediction"); axes[2, i].axis("off")
plt.suptitle("UNet Segmentation Results")
plt.tight_layout()
plt.savefig("09_segmentation/unet_results.png", dpi=100)
print("[Saved] unet_results.png")
plt.close()


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why are skip connections crucial in UNet?
#    (Hint: What information is lost during max-pooling?)
# 2. Why does BCE loss struggle with imbalanced segmentation masks?
# 3. What does a 1x1 convolution at the output layer do?
# 4. Why use bilinear upsampling instead of transposed convolution sometimes?
# 5. What is the difference between semantic segmentation and instance
#    segmentation? Which one does UNet solve?

print("\n" + "=" * 60)
print("CHAPTER 09 COMPLETE — You understand image segmentation.")
print("=" * 60)
