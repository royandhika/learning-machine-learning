"""
=============================================================================
CHAPTER 06: CONVOLUTIONAL NEURAL NETWORKS (CNNs)
=============================================================================
GOAL: Master the convolution operation. Implement 2D convolution from scratch.
      Build modern CNN architectures. Visualize learned features.

WHY CNNs WORK: Three powerful inductive biases:
    1. TRANSLATION EQUIVARIANCE: A feature detected at position (x,y) can
       appear at (x',y') and still be detected. The same filter is applied
       everywhere (weight sharing).
    2. LOCALITY: A pixel is most related to its neighbors, not distant pixels.
    3. HIERARCHY: Early layers detect edges/textures, middle layers detect
       parts, late layers detect objects.

RUN: python 06_cnn/exercises.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# PART A: CONVOLUTION FROM SCRATCH (NumPy)
# ============================================================================
print("=" * 60)
print("PART A: 2D Convolution from Scratch")
print("=" * 60)

def conv2d_numpy(image, kernel, stride=1, padding=0):
    """
    Perform 2D convolution on a single-channel image.

    The convolution operation slides a kernel (filter) over the image.
    At each position, it computes the ELEMENT-WISE product and sums.

    Visual:  For a 3x3 kernel at position (i,j):
        output[i,j] = sum_{u=0}^{2} sum_{v=0}^{2} image[i+u, j+v] * kernel[u,v]

    Args:
        image:  2D NumPy array (H, W)
        kernel: 2D NumPy array (kh, kw)
        stride: step size between kernel positions
        padding: zeros added around border

    Returns:
        feature_map: 2D NumPy array
    """
    H, W = image.shape
    kh, kw = kernel.shape

    # Add zero padding
    if padding > 0:
        image = np.pad(image, padding, mode="constant", constant_values=0)
        H, W = image.shape

    # Output dimensions — these formulas are everywhere in CNN papers
    out_h = (H - kh) // stride + 1
    out_w = (W - kw) // stride + 1
    output = np.zeros((out_h, out_w))

    # ---> FILL: Implement the convolution loops ---
    # YOUR CODE HERE:
    for i in range(0, out_h):
        for j in range(0, out_w):
            region = image[i*stride : i*stride+kh, j*stride : j*stride+kw]
            output[i, j] = np.sum(region * kernel)

    return output


# Test: Apply a Sobel edge detector (horizontal edges)
# Create a small test image with a clear edge
test_img = np.zeros((8, 8))
test_img[3:5, :] = 1.0  # horizontal bar of 1s (an "edge" at row 3 and row 5)
print("Test image:\n", test_img)

# Sobel horizontal kernel — detects horizontal edges:
# Dark-to-light transition (top-to-bottom) => positive response
sobel_h = np.array([[-1, -2, -1],
                     [ 0,  0,  0],
                     [ 1,  2,  1]], dtype=np.float32)

edges = conv2d_numpy(test_img, sobel_h, padding=1)
print("\nConvolution output (horizontal edges):\n", edges)
# Notice: strong responses at the edges of our horizontal bar!

# ### THINK 01: Why does the kernel detect edges? ###
# The Sobel_H kernel computes approx: (-top_row) + (bottom_row).
# Where the image transitions from dark to light vertically, this gives a
# large positive value.  This is EXACTLY what a CNN filter learns!


# ---------------------------------------------------------------------------
# 1.1 Stride and padding visualizer
# ---------------------------------------------------------------------------
print("\n--- 1.1 Understanding Stride & Padding ---")

def compute_output_shape(H_in, W_in, kernel_size, stride, padding, dilation=1):
    """
    Compute the output spatial dimensions of a convolution.
    Standard formula:  H_out = floor((H_in + 2*P - D*(K-1) - 1) / S) + 1
    """
    H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    return H_out, W_out


test_cases = [
    # (H_in, W_in, K, stride, padding, description)
    (32, 32, 3, 1, 0, "No padding, stride=1 (shrinks)"),
    (32, 32, 3, 1, 1, "Padding=1, stride=1 (preserves size!)"),
    (32, 32, 3, 2, 1, "Stride=2, padding=1 (halves size)"),
    (32, 32, 5, 2, 2, "K=5, stride=2, pad=2"),
]

for H, W, K, S, P, desc in test_cases:
    H_out, W_out = compute_output_shape(H, W, K, S, P)
    print(f"  {desc}: ({H},{W}) @ {K}x{K}, s={S}, p={P} -> ({H_out},{W_out})")


# ### EXERCISE 01: Transposed Convolution Output Shape ###
# Transposed convolution (stride > 1, padding > 0) "upsamples".
# Formula: H_out = (H_in - 1) * S - 2*P + K
# ---> FILL: Write the function for transposed convolution output shape
# YOUR CODE HERE:
def compute_transposed_output_shape(H_in, W_in, kernel_size, stride, padding):
    H_out = (H_in - 1) * stride - 2 * padding + kernel_size
    W_out = (W_in - 1) * stride - 2 * padding + kernel_size
    return H_out, W_out

# Verify: H_in=7, K=4, stride=2, padding=1
H_t, W_t = compute_transposed_output_shape(7, 7, 4, 2, 1)
print(f"\nTransposed conv: (7,7) k=4 s=2 p=1 -> ({H_t},{W_t})")


# ============================================================================
# PART B: BUILDING CNN ARCHITECTURES IN PYTORCH
# ============================================================================
print("\n" + "=" * 60)
print("PART B: CNN Architectures in PyTorch")
print("=" * 60)

class SimpleCNN(nn.Module):
    """
    A basic CNN for MNIST-style digit classification (28x28 grayscale).

    Architecture pattern (repeated throughout CV):
      [Conv -> ReLU -> Pool] x N  ->  [Flatten -> FC -> ReLU] x M  ->  Output
    """
    def __init__(self, num_classes=10):
        super().__init__()

        # Feature extractor: Conv blocks
        # Input: (batch, 1, 28, 28)
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 1ch -> 32ch, 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                                # 32ch, 14x14
        )
        # After pool: (batch, 32, 14, 14)

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 32ch -> 64ch, 14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                                # 64ch, 7x7
        )
        # After pool: (batch, 64, 7, 7)

        # ---> FILL: Compute the flattened size ---
        # HINT: After two 2x2 pools, 28x28 becomes 7x7.  64 channels => 64*7*7
        # YOUR CODE HERE:
        self.flatten_size = 64 * 7 * 7

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = x.view(x.size(0), -1)  # flatten: (N, C, H, W) -> (N, C*H*W)
        x = self.classifier(x)
        return x


# Test: forward pass with random input
model_cnn = SimpleCNN(num_classes=10)
test_input = torch.randn(4, 1, 28, 28)  # batch of 4, 1 channel, 28x28
output = model_cnn(test_input)
print(f"Input shape:  {test_input.shape}")
print(f"Output shape: {output.shape}")  # should be (4, 10)
print(f"Total parameters: {sum(p.numel() for p in model_cnn.parameters()):,}")


# ============================================================================
# PART C: TRAIN A CNN ON MNIST
# ============================================================================
print("\n" + "=" * 60)
print("PART C: Training on MNIST")
print("=" * 60)

# MNIST: 28x28 grayscale digits, 10 classes.  The "hello world" of CV.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
])

# Download MNIST
mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(mnist_train, batch_size=64, shuffle=True)
test_loader = DataLoader(mnist_test, batch_size=1000, shuffle=False)

# ---> FILL: Complete the training function ---
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        # YOUR CODE HERE (standard 5-step PyTorch loop):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += output.argmax(dim=1).eq(target).sum().item()
        total += len(target)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            correct += output.argmax(dim=1).eq(target).sum().item()
            total += len(target)

    return total_loss / len(loader), correct / total


model = SimpleCNN(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Training CNN on MNIST (5 epochs)...")
for epoch in range(5):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
          f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")

print(f"\nFinal test accuracy: {test_acc:.4f}")


# ============================================================================
# PART D: VISUALIZING CNN FILTERS
# ============================================================================
print("\n" + "=" * 60)
print("PART D: Visualizing Conv1 Kernels")
print("=" * 60)

# Get the first conv layer's kernels
conv1_weights = model.conv_block1[0].weight.data.cpu().numpy()  # shape: (32, 1, 3, 3)

fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    kernel = conv1_weights[i, 0]  # first input channel
    ax.imshow(kernel, cmap="gray", vmin=-1, vmax=1)
    ax.axis("off")
fig.suptitle("Conv1 Kernels (32 filters, each 3x3) — Learned Edge/Blob Detectors")
plt.tight_layout()
plt.savefig("06_cnn/conv1_kernels.png", dpi=100)
print("[Saved] conv1_kernels.png")
plt.close()


# ---------------------------------------------------------------------------
# 4.1 Feature Map Visualization
# ---------------------------------------------------------------------------
print("\n--- Feature Map Visualization ---")

# Get one test image
sample_img, sample_label = mnist_test[0]
sample_tensor = sample_img.unsqueeze(0).to(device)  # add batch dim

# Get intermediate feature maps
model.eval()
with torch.no_grad():
    # Forward through conv_block1 only
    fm1 = model.conv_block1[0](sample_tensor)  # Conv2d
    fm1_relu = model.conv_block1[1](fm1)        # ReLU

fm1_np = fm1_relu.cpu().squeeze(0).numpy()  # shape: (32, 28, 28)

fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    if i < fm1_np.shape[0]:
        ax.imshow(fm1_np[i], cmap="viridis")
    ax.axis("off")
fig.suptitle("Feature Maps after Conv1 + ReLU")
plt.tight_layout()
plt.savefig("06_cnn/feature_maps.png", dpi=100)
print("[Saved] feature_maps.png")
plt.close()


# ============================================================================
# PART E: RECEPTIVE FIELDS — WHAT DOES EACH NEURON SEE?
# ============================================================================
print("\n" + "=" * 60)
print("PART E: Understanding Receptive Fields")
print("=" * 60)
# The RECEPTIVE FIELD of a neuron is the region of the input image that
# influences its activation.
#
# For layer L: RF_L = RF_{L-1} + (kernel_size - 1) * product_of_strides
# (this is the cumulative effect)
#
# This is why DEEP networks can see the whole image even though each layer
# has a small kernel.  The receptive field grows with depth.

def compute_receptive_field(layers):
    """
    Compute the receptive field at each layer and at the output.

    Args:
        layers: list of (kernel_size, stride) tuples, from input to output.

    Returns:
        rf: list of receptive field sizes at each layer.
    """
    rf = 1
    jump = 1  # distance between two adjacent features in the input

    print(f"{'Layer':<10} | {'RF':>6} | {'Jump':>6}")
    print("-" * 28)
    for i, (k, s) in enumerate(layers):
        rf = rf + (k - 1) * jump
        jump = jump * s
        print(f"  {i:4d}     | {rf:>6} | {jump:>6}")

    return rf


# Example: Typical VGG-like CNN
# Each line is (kernel_size, stride)
vgg_like = [
    (3, 1),   # Conv1: 3x3, stride 1
    (2, 2),   # Pool1: 2x2, stride 2
    (3, 1),   # Conv2: 3x3, stride 1
    (3, 1),   # Conv3: 3x3, stride 1
    (2, 2),   # Pool2: 2x2, stride 2
    (3, 1),   # Conv4: 3x3, stride 1
    (3, 1),   # Conv5: 3x3, stride 1
    (3, 1),   # Conv6: 3x3, stride 1
    (2, 2),   # Pool3: 2x2, stride 2
]

print("VGG-like network receptive field growth:")
rf_final = compute_receptive_field(vgg_like)
print(f"\nFinal receptive field: {rf_final} pixels")
print(f"=> A neuron at the final conv layer 'sees' {rf_final}x{rf_final} pixels in the input image")


# ============================================================================
# PART F: CNN ARCHITECTURE REFERENCE — LENET
# ============================================================================
print("\n" + "=" * 60)
print("PART F: LeNet-5 (1998) — The Original CNN")
print("=" * 60)

class LeNet5(nn.Module):
    """
    LeNet-5 architecture (slightly modernized: ReLU instead of tanh).
    Input: 1x32x32 grayscale image.
    Architecture: Conv->Pool->Conv->Pool->FC->FC->Output

    This is the ancestor of ALL modern CNNs.  Understanding it is
    essential to understanding ResNet, VGG, etc.
    """
    def __init__(self, num_classes=10):
        super().__init__()
        # ---> FILL: Complete LeNet-5 architecture ---
        # YOUR CODE HERE:
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)      # 32x32 -> 28x28
        self.pool1 = nn.AvgPool2d(2, stride=2)            # 28x28 -> 14x14
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)      # 14x14 -> 10x10
        self.pool2 = nn.AvgPool2d(2, stride=2)            # 10x10 -> 5x5

        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


le_lenet = LeNet5(num_classes=10)
test_in = torch.randn(2, 1, 32, 32)
test_out = le_lenet(test_in)
print(f"\nLeNet-5: input {test_in.shape} -> output {test_out.shape}")
print(f"Parameters: {sum(p.numel() for p in le_lenet.parameters()):,}")


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. How many multiply-add operations in a conv layer with:
#      input: (C_in, H, W), kernel: (C_out, C_in, K, K), stride=1, padding=K//2?
#    HINT: C_out * C_in * K * K * H * W
# 2. Why does a 1x1 convolution work as a "channel mixer"?
# 3. What is the difference between Average Pooling and Max Pooling?
#    When would you use each?
# 4. Why do CNNs use small filters (3x3) instead of large ones?
#    (Hint: 2 stacked 3x3 convs have the same receptive field as one 5x5,
#     but with fewer parameters AND more non-linearity)
# 5. How does dilation affect the receptive field?

print("\n" + "=" * 60)
print("CHAPTER 06 COMPLETE — You understand CNNs.")
print("=" * 60)
