"""
=============================================================================
CHAPTER 04: PYTORCH FOUNDATIONS
=============================================================================
GOAL: Transition from NumPy to PyTorch. Learn tensors, autograd, nn.Module,
      DataLoader, and build your first PyTorch training loop.

WHY PYTORCH? It provides:
    1. GPU acceleration (`.to('cuda')`)
    2. Automatic differentiation (autograd)
    3. A rich library of layers, losses, optimizers (torch.nn)
    4. Data loading utilities (DataLoader)

MENTAL MODEL: Everything in Chapter 03 that you did manually (forward, backward,
            update) is now handled by PyTorch's API. Your job becomes DESCRIBING
            the computation graph and letting PyTorch execute it.

RUN: python 04_pytorch_foundations/exercises.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)

# ============================================================================
# SECTION 1: TENSORS — PYTORCH'S NDARRAY
# ============================================================================
print("=" * 60)
print("SECTION 1: PyTorch Tensors")
print("=" * 60)

# Tensors are like NumPy arrays but with GPU support AND autograd hooks.
# You can convert between them easily:

np_arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

# NumPy -> torch
t = torch.from_numpy(np_arr)      # shares memory (be careful!)
t2 = torch.tensor(np_arr)         # copies data

# torch -> NumPy
back_to_np = t.numpy()            # shares memory

print(f"Tensor shape: {t.shape}, dtype: {t.dtype}, device: {t.device}")

# Creation functions (mirror NumPy):
print(f"zeros:      {torch.zeros(2, 3)}")
print(f"ones:       {torch.ones(2, 3)}")
print(f"randn:      {torch.randn(2, 3)}")
print(f"arange:     {torch.arange(0, 10, 2)}")
print(f"linspace:   {torch.linspace(0, 1, 5)}")

# ### EXERCISE 01: Tensor operations ###
# Create a 4x4 tensor of ones, then set its diagonal to 0.
# YOUR CODE HERE:
m = torch.ones(4, 4)
m[range(4), range(4)] = 0
print(f"Exercise 01:\n{m}")


# ---------------------------------------------------------------------------
# 1.1 Broadcasting — same rules as NumPy
# ---------------------------------------------------------------------------
print("\n--- 1.1 Broadcasting ---")
a = torch.ones(3, 1)
b = torch.arange(4).float()
result = a + b
print(f"(3,1) + (4,) = shape {result.shape}:\n{result}")


# ---------------------------------------------------------------------------
# 1.2 GPU Transfer
# ---------------------------------------------------------------------------
print("\n--- 1.2 GPU Check ---")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    t_gpu = t.to(device)
    print(f"Tensor on GPU: {t_gpu.device}")
    t_cpu = t_gpu.cpu()
    print(f"Back to CPU: {t_cpu.device}")


# ============================================================================
# SECTION 2: AUTOGRAD — AUTOMATIC DIFFERENTIATION
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Autograd — The Magic")
print("=" * 60)
# When you set requires_grad=True on a tensor, PyTorch builds a computation
# graph as you perform operations.  Calling .backward() on a scalar walks
# the graph in reverse and computes all gradients.

# Simple example: y = x^2, dy/dx = 2x
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()                    # computes dy/dx
print(f"y = x^2 at x=3.0 => dy/dx = {x.grad}")  # should be 2 * 3 = 6

# ### EXERCISE 02: Compute a complex gradient ###
# Compute the gradient of f(a, b) = a^3 + 2 * a * b + b^2 at (a=2, b=3).
# Verify: df/da = 3a^2 + 2b, df/db = 2a + 2b
# YOUR CODE HERE:
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
f = a ** 3 + 2 * a * b + b ** 2
f.backward()
print(f"\nExercise 02:")
print(f"  df/da = {a.grad:.1f} (expected: {3*2**2 + 2*3})")
print(f"  df/db = {b.grad:.1f} (expected: {2*2 + 2*3})")


# ---------------------------------------------------------------------------
# 2.1 Autograd through a small neural layer
# ---------------------------------------------------------------------------
print("\n--- 2.1 Autograd through a layer ---")
# Contrast this with Chapter 03: we don't write backward() manually!

n_input, n_output = 3, 2
X = torch.randn(5, n_input, requires_grad=False)
W = torch.randn(n_input, n_output, requires_grad=True)
b = torch.zeros(n_output, requires_grad=True)

# Forward
Z = X @ W + b
A = torch.relu(Z)
loss = A.sum()       # fake loss = sum of outputs (just to test gradients)

# Backward — one line!
loss.backward()

print(f"W.grad shape: {W.grad.shape}")
print(f"b.grad: {b.grad}")


# ---------------------------------------------------------------------------
# 2.2 Important Autograd Patterns
# ---------------------------------------------------------------------------
print("\n--- 2.2 Common Autograd Patterns ---")

# Pattern 1: Zero gradients before each backward pass
#   If you call .backward() multiple times without zeroing, gradients ACCUMULATE!
#   This is intentional (for RNNs etc.) but catches beginners.
w = torch.tensor([2.0], requires_grad=True)
for _ in range(3):
    y = w ** 2
    y.backward()
print(f"Accumulated grad without zeroing: {w.grad}")  # 4 + 4 + 4 = 12

# Correct pattern:
w = torch.tensor([2.0], requires_grad=True)
for _ in range(3):
    if w.grad is not None:
        w.grad.zero_()          # <--- MUST zero gradients!
    y = w ** 2
    y.backward()
print(f"Correct grad (zeroed each time): {w.grad}")  # 4

# Pattern 2: no_grad() for inference (saves memory, speeds up)
with torch.no_grad():
    X_tmp = torch.randn(100, 10)
    out = X_tmp.mean()   # no computation graph built


# ============================================================================
# SECTION 3: nn.Module — THE BUILDING BLOCK
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: nn.Module")
print("=" * 60)
# nn.Module is the base class for all neural network components in PyTorch.
# You MUST override:
#   __init__()  — define layers
#   forward()   — define the forward pass
# You do NOT write backward() — autograd handles it.

class MyFirstMLP(nn.Module):
    """
    A simple MLP for binary classification.
    Replicates our Chapter 03 network, but in PyTorch.
    """
    def __init__(self, input_dim, hidden_dims, output_dim=1):
        super().__init__()

        # nn.Sequential chains layers together
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Sigmoid())     # binary classification output

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---> FILL: Create an MLP with 2 hidden layers of sizes 16 and 8 ---
# YOUR CODE HERE:
model = MyFirstMLP(input_dim=2, hidden_dims=[16, 8], output_dim=1)
print(model)
print(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")


# ---------------------------------------------------------------------------
# 3.1 Loss Functions & Optimizers
# ---------------------------------------------------------------------------
print("\n--- 3.1 Loss Functions & Optimizers ---")

# PyTorch provides common loss functions:
#   nn.MSELoss          — regression
#   nn.BCELoss          — binary cross-entropy (expects probabilities)
#   nn.BCEWithLogitsLoss — BCE with built-in sigmoid (numerically stable!)
#   nn.CrossEntropyLoss  — multi-class (expects raw logits, NOT softmax!)
criterion_bce = nn.BCELoss()
criterion_ce = nn.CrossEntropyLoss()
criterion_mse = nn.MSELoss()

# Optimizers implement update rules:
#   optim.SGD        — vanilla SGD
#   optim.Adam       — adaptive learning rates (default choice for most tasks)
#   optim.RMSprop    — good for RNNs
optimizer = optim.Adam(model.parameters(), lr=0.01)


# ============================================================================
# SECTION 4: DATALOADER — FEEDING DATA EFFICIENTLY
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Dataset & DataLoader")
print("=" * 60)
# DataLoader handles:
#   - Batching
#   - Shuffling
#   - Parallel loading (num_workers)
#   - Collating samples into tensors

class MyDataset(Dataset):
    """A custom dataset wrapping NumPy arrays."""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# --- OR, use the built-in TensorDataset (what you'll do 99% of the time) ---
# dataset = TensorDataset(torch.tensor(X), torch.tensor(y))


# ============================================================================
# SECTION 5: THE COMPLETE TRAINING LOOP
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: The Complete PyTorch Training Loop")
print("=" * 60)
# This template is what you'll use for EVERY PyTorch project.
# Memorize the 5 steps:
#   1. Zero gradients
#   2. Forward pass
#   3. Compute loss
#   4. Backward pass
#   5. Update parameters

# Generate the moons dataset (non-linear, binary classification)
X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)
y_train = y_train.astype(np.float32)
y_test = y_test.astype(np.float32)

# Create DataLoaders
train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test).unsqueeze(1))
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

# Model, loss, optimizer
model = MyFirstMLP(input_dim=2, hidden_dims=[16, 8], output_dim=1).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
n_epochs = 200
train_losses = []
test_accs = []

for epoch in range(n_epochs):
    # ---- TRAINING ----
    model.train()  # enables dropout, batch norm (not used here but good practice)
    epoch_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        # ---> FILL: Complete the 5 training steps ---
        # YOUR CODE HERE:
        optimizer.zero_grad()           # 1. Zero gradients
        preds = model(batch_X)          # 2. Forward pass
        loss = criterion(preds, batch_y) # 3. Compute loss
        loss.backward()                 # 4. Backward pass
        optimizer.step()                # 5. Update parameters

        epoch_loss += loss.item() * len(batch_X)

    train_losses.append(epoch_loss / len(train_ds))

    # ---- EVALUATION ----
    model.eval()  # disables dropout / batch norm
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            preds = model(batch_X)
            predicted_labels = (preds >= 0.5).float()
            correct += (predicted_labels == batch_y).sum().item()
            total += len(batch_y)

    acc = correct / total
    test_accs.append(acc)

    if epoch % 40 == 0:
        print(f"Epoch {epoch:3d}: loss={train_losses[-1]:.4f}, test_acc={acc:.4f}")

print(f"\nFinal test accuracy: {test_accs[-1]:.4f}")

# Plot learning curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses)
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Training Loss")
ax2.plot(test_accs)
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Test Accuracy")
plt.tight_layout()
plt.savefig("04_pytorch_foundations/training_curves.png", dpi=100)
plt.close()


# ============================================================================
# SECTION 6: ADVANCED MODULE PATTERNS
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Advanced nn.Module Patterns")
print("=" * 60)

# Pattern 1: Sequential with OrderedDict (named layers)
model_named = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)
print(f"\nNamed sequential: {[name for name, _ in model_named.named_children()]}")

# Pattern 2: Custom forward with intermediate outputs (for multi-task or debugging)
class DebugMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x, return_intermediate=False):
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        out = torch.sigmoid(self.fc3(h2))
        if return_intermediate:
            return out, h1, h2
        return out


# ### EXERCISE 03: Multi-Class MLP in PyTorch ###
# Build and train an MLP for 3-class classification using CrossEntropyLoss.
# Remember: CrossEntropyLoss expects RAW logits (no final activation).

class MultiClassMLP(nn.Module):
    def __init__(self, input_dim=2, num_classes=3):
        super().__init__()
        # ---> FILL: Define the layers ---
        # YOUR CODE HERE:
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),  # raw logits — NO softmax!
        )

    def forward(self, x):
        return self.net(x)


# Generate and train a multi-class dataset
X_blobs, y_blobs = make_blobs(n_samples=600, centers=3, n_features=2,
                               random_state=42, cluster_std=2.5)
Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_blobs, y_blobs, test_size=0.2, random_state=42
)

scaler_blobs = StandardScaler()
Xb_train = torch.tensor(scaler_blobs.fit_transform(Xb_train), dtype=torch.float32)
Xb_test = torch.tensor(scaler_blobs.transform(Xb_test), dtype=torch.float32)
yb_train = torch.tensor(yb_train, dtype=torch.long)  # CrossEntropyLoss needs Long
yb_test = torch.tensor(yb_test, dtype=torch.long)

train_blobs = TensorDataset(Xb_train, yb_train)
test_blobs = TensorDataset(Xb_test, yb_test)
blob_train_loader = DataLoader(train_blobs, batch_size=32, shuffle=True)
blob_test_loader = DataLoader(test_blobs, batch_size=32, shuffle=False)

multi_model = MultiClassMLP(input_dim=2, num_classes=3).to(device)
ce_criterion = nn.CrossEntropyLoss()
ce_optimizer = optim.Adam(multi_model.parameters(), lr=0.01)

for epoch in range(200):
    multi_model.train()
    for batch_X, batch_y in blob_train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        ce_optimizer.zero_grad()
        logits = multi_model(batch_X)
        loss = ce_criterion(logits, batch_y)
        loss.backward()
        ce_optimizer.step()

multi_model.eval()
with torch.no_grad():
    logits = multi_model(Xb_test.to(device))
    preds = torch.argmax(logits, dim=1)
    acc = (preds == yb_test.to(device)).float().mean()
print(f"Multi-class test accuracy: {acc.item():.4f}")


# ============================================================================
# SECTION 7: SAVING & LOADING MODELS
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 7: Saving & Loading Models")
print("=" * 60)

# Save state_dict (RECOMMENDED — only parameters, no code)
torch.save(model.state_dict(), "04_pytorch_foundations/model_weights.pth")

# Load state_dict
loaded_model = MyFirstMLP(input_dim=2, hidden_dims=[16, 8], output_dim=1)
loaded_model.load_state_dict(torch.load("04_pytorch_foundations/model_weights.pth"))
loaded_model.eval()

# Verify they produce the same output
with torch.no_grad():
    test_input = torch.randn(3, 2)
    out1 = model(test_input)
    out2 = loaded_model(test_input)
    print(f"Original output:    {out1.squeeze()}")
    print(f"Loaded model output: {out2.squeeze()}")


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why do we call optimizer.zero_grad() at the START of each batch?
# 2. What is the difference between BCELoss and BCEWithLogitsLoss? Which is safer?
# 3. Why does CrossEntropyLoss expect raw logits, not softmax probabilities?
# 4. What does model.train() and model.eval() actually do?
# 5. What happens if you forget to call .backward() before .step()?

print("\n" + "=" * 60)
print("CHAPTER 04 COMPLETE — You know PyTorch fundamentals.")
print("=" * 60)
