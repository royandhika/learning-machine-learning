"""
=============================================================================
CHAPTER 05: TRAINING DEEP NETWORKS — THE CRAFT
=============================================================================
GOAL: Master the techniques that make deep networks actually converge.
      Weight initialization, normalization, regularization, and LR scheduling.

WHY THIS MATTERS: The architecture is only half the story. The training recipe
                  (init, norm, regularization, optimizer, LR schedule) is what
                  separates a 60% model from a 99% model.

STRUCTURE:
    A. Weight Initialization — why zero init fails, what He/Xavier do
    B. Batch Normalization — the single biggest training innovation since ReLU
    C. Dropout — cheap ensemble / overfitting prevention
    D. Learning Rate Scheduling — from constant to cosine annealing
    E. Put It All Together — train a deep network on CIFAR-like data

RUN: python 05_training_deep_networks/exercises.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# PART A: WEIGHT INITIALIZATION
# ============================================================================
print("=" * 60)
print("PART A: WEIGHT INITIALIZATION")
print("=" * 60)

# Problem: If weights are too large, activations explode (saturate).
#          If weights are too small, gradients vanish.
#          If all weights are equal (e.g., zero), all neurons learn the same thing.
#
# Solution: Scale initial weights so variance is preserved through the network.
#
# Xavier/Glorot:  std = sqrt(2 / (fan_in + fan_out))   — best for sigmoid/tanh
# He (Kaiming):   std = sqrt(2 / fan_in)                — best for ReLU
#   (The factor 2 compensates for ReLU killing half the activations)

# Let's compare: what happens with different initializations?
def activation_stats(init_fn, n_layers=5, n_neurons=100, batch_size=1000):
    """
    Pass random data through n_layers linear layers each with a given init
    and ReLU activations.  Plot the distribution of activations at each layer.
    """
    x = torch.randn(batch_size, n_neurons)
    stats = [x.std().item()]

    for layer_idx in range(n_layers):
        W = torch.randn(n_neurons, n_neurons)
        init_fn(W)   # apply initialization strategy
        x = x @ W
        x = torch.relu(x)
        stats.append(x.std().item())

    return stats


def init_normal(W): W.normal_(0, 1)   # std=1 — too large!
def init_small(W):  W.normal_(0, 0.01) # too small
def init_xavier(W): nn.init.xavier_normal_(W)
def init_he(W):     nn.init.kaiming_normal_(W)

# Plot the activation std per layer for different initializations
fig, ax = plt.subplots(figsize=(8, 5))
for name, init_fn in [("Normal(0,1)", init_normal),
                       ("Small(0,0.01)", init_small),
                       ("Xavier", init_xavier),
                       ("He (Kaiming)", init_he)]:
    stats = activation_stats(init_fn)
    ax.plot(stats, marker="o", label=name)

ax.set_xlabel("Layer (0 = input)")
ax.set_ylabel("Activation Std Dev")
ax.set_title("Impact of Weight Initialization on Activation Scale")
ax.legend()
ax.set_yscale("log")
plt.tight_layout()
plt.savefig("05_training_deep_networks/init_comparison.png", dpi=100)
print("[Saved] init_comparison.png")
plt.close()

# ### THINK 01: Why does normal(0,1) explode? ###
# With ReLU, each layer is ~ matrix multiply by W @ x.
# If W entries are N(0,1), then (W @ x)_i ~ N(0, n_neurons).
# The std grows like sqrt(n_neurons) per layer!  Explosion.
# He init divides by sqrt(2/n_neurons) to exactly preserve variance through ReLU.


# ============================================================================
# PART B: BATCH NORMALIZATION
# ============================================================================
print("\n" + "=" * 60)
print("PART B: BATCH NORMALIZATION")
print("=" * 60)
# BatchNorm normalizes each feature to mean=0, std=1 across the batch,
# then applies a learnable scale (gamma) and shift (beta).
#
# Benefits:
#   1. Allows MUCH higher learning rates (less sensitive to init)
#   2. Acts as a regularizer (adds noise)
#   3. Reduces internal covariate shift (distribution of inputs to each layer
#      is stabilized across training)
#
# During training:  uses batch statistics
# During eval:      uses running averages (stored in module)

class BNMLP(nn.Module):
    """MLP with BatchNorm after each linear layer (before activation)."""
    def __init__(self, input_dim, hidden_dims, output_dim=1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))       # <-- BATCHNORM before ReLU
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PlainMLP(nn.Module):
    """Same architecture WITHOUT BatchNorm."""
    def __init__(self, input_dim, hidden_dims, output_dim=1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# Compare training with and without BatchNorm
X, y = make_classification(n_samples=2000, n_features=20, n_informative=15,
                            n_redundant=3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)
y_train = y_train.astype(np.float32).reshape(-1, 1)
y_test = y_test.astype(np.float32).reshape(-1, 1)

train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

def train_one_model(ModelClass, lr=0.01, epochs=200):
    model = ModelClass(input_dim=20, hidden_dims=[64, 32], output_dim=1).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)  # SGD is more sensitive to init
    losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        losses.append(epoch_loss / len(train_loader))

    return losses

print("\nTraining with high LR (0.1) — BN should converge, plain might not...")
losses_plain = train_one_model(PlainMLP, lr=0.1)
losses_bn = train_one_model(BNMLP, lr=0.1)

fig, ax = plt.subplots()
ax.plot(losses_plain, label="Without BatchNorm")
ax.plot(losses_bn, label="With BatchNorm")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
ax.set_title("BatchNorm enables higher learning rates")
ax.legend()
plt.tight_layout()
plt.savefig("05_training_deep_networks/batchnorm_comparison.png", dpi=100)
print("[Saved] batchnorm_comparison.png")
plt.close()


# ### THINK 02: Why BN before ReLU? ###
# Convention: BN -> ReLU (or BN -> ReLU -> Dropout).
# Some papers argue ReLU -> BN.  The debated effect is small.
# What matters: pick ONE order and be consistent.


# ============================================================================
# PART C: DROPOUT
# ============================================================================
print("\n" + "=" * 60)
print("PART C: DROPOUT")
print("=" * 60)
# Dropout randomly zeros out a fraction `p` of neurons during training.
# This forces the network to not rely on any single neuron.
# At test time: ALL neurons are active (no dropout), but their outputs
#               are scaled by (1-p) automatically by PyTorch.
# Intuition: Dropout trains an exponential number of sub-networks and
#            averages them at test time — it's like a free ensemble!

class DropoutMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim=1, dropout=0.5):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))    # <-- drops 50% of neurons
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ### EXERCISE 01: Overfitting comparison ###
# Train a LARGE model on SMALL data with and without dropout.
# You should see: no_dropout overfits (train loss << test loss),
#                  dropout prevents overfitting.

# Generate small training set (50 samples)
X_small, y_small = make_classification(
    n_samples=200, n_features=10, n_informative=5, random_state=42
)
X_small = StandardScaler().fit_transform(X_small).astype(np.float32)
y_small = y_small.astype(np.float32).reshape(-1, 1)
X_s_train, X_s_test, y_s_train, y_s_test = train_test_split(
    X_small, y_small, test_size=0.3, random_state=42, train_size=50
)

small_train_ds = TensorDataset(torch.from_numpy(X_s_train), torch.from_numpy(y_s_train))
small_train_loader = DataLoader(small_train_ds, batch_size=16, shuffle=True)

def train_and_eval(model, train_loader, X_test_t, y_test_t, epochs=500, lr=0.01):
    model = model.to(device)
    X_test_t = X_test_t.to(device)
    y_test_t = y_test_t.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, test_losses = [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))

        model.eval()
        with torch.no_grad():
            test_loss = criterion(model(X_test_t), y_test_t).item()
        test_losses.append(test_loss)

    return train_losses, test_losses


# ---> FILL: Create models with and without dropout ---
model_no_drop = DropoutMLP(input_dim=10, hidden_dims=[128, 64, 32], output_dim=1, dropout=0.0)
model_drop = DropoutMLP(input_dim=10, hidden_dims=[128, 64, 32], output_dim=1, dropout=0.5)

X_s_test_t = torch.from_numpy(X_s_test)
y_s_test_t = torch.from_numpy(y_s_test)

print("\nTraining model WITHOUT dropout (expect overfitting)...")
tl_no, ts_no = train_and_eval(model_no_drop, small_train_loader, X_s_test_t, y_s_test_t)

print("Training model WITH dropout...")
tl_drop, ts_drop = train_and_eval(model_drop, small_train_loader, X_s_test_t, y_s_test_t)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(tl_no, label="Train", color="blue"); ax1.plot(ts_no, label="Test", color="red")
ax1.set_title("No Dropout (Overfitting)")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend()
ax2.plot(tl_drop, label="Train", color="blue"); ax2.plot(ts_drop, label="Test", color="red")
ax2.set_title("With Dropout (Regularized)")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss"); ax2.legend()
plt.tight_layout()
plt.savefig("05_training_deep_networks/dropout_comparison.png", dpi=100)
print("[Saved] dropout_comparison.png")
plt.close()


# ============================================================================
# PART D: LEARNING RATE SCHEDULING
# ============================================================================
print("\n" + "=" * 60)
print("PART D: LEARNING RATE SCHEDULING")
print("=" * 60)
# Problem: A constant LR is either too large (oscillates) or too small (slow).
# Solution: Start high (explore fast) and decay (fine-tune).
#
# Common schedules:
#   - Step decay:    lr = lr0 * gamma^(epoch / step_size)
#   - Cosine annealing: lr = lr_min + 0.5*(lr0 - lr_min)*(1 + cos(pi * t/T))
#   - Reduce on plateau: reduce LR when validation loss stops improving
#   - OneCycleLR:     triangular schedule (fast.ai style)

# Visualize different LR schedules
epochs = 200
lr0 = 0.1

# Step decay
def step_lr(epoch, step_size=50, gamma=0.5):
    return lr0 * (gamma ** (epoch // step_size))

# Cosine annealing
def cosine_lr(epoch, T_max=200, lr_min=1e-5):
    return lr_min + 0.5 * (lr0 - lr_min) * (1 + np.cos(np.pi * epoch / T_max))

# Exponential decay
def exp_lr(epoch, gamma=0.98):
    return lr0 * (gamma ** epoch)

fig, ax = plt.subplots(figsize=(8, 4))
epochs_range = np.arange(epochs)
ax.plot(epochs_range, [step_lr(e) for e in epochs_range], label="Step (gamma=0.5)")
ax.plot(epochs_range, [cosine_lr(e) for e in epochs_range], label="Cosine Annealing")
ax.plot(epochs_range, [exp_lr(e) for e in epochs_range], label="Exponential (gamma=0.98)")
ax.set_xlabel("Epoch"); ax.set_ylabel("Learning Rate")
ax.set_title("Learning Rate Schedules")
ax.legend()
plt.tight_layout()
plt.savefig("05_training_deep_networks/lr_schedules.png", dpi=100)
print("[Saved] lr_schedules.png")
plt.close()


# ### EXERCISE 02: Implement ReduceLROnPlateau ###
# Use torch.optim.lr_scheduler.ReduceLROnPlateau to reduce LR when
# the validation loss plateaus. This requires tracking validation loss.

# Generate data for this exercise
X_lr, y_lr = make_classification(n_samples=1000, n_features=5, random_state=42)
X_lr = StandardScaler().fit_transform(X_lr).astype(np.float32)
y_lr = y_lr.astype(np.float32).reshape(-1, 1)
Xlr_train, Xlr_val, ylr_train, ylr_val = train_test_split(X_lr, y_lr, test_size=0.2, random_state=42)

lr_train_ds = TensorDataset(torch.from_numpy(Xlr_train), torch.from_numpy(ylr_train))
lr_train_loader = DataLoader(lr_train_ds, batch_size=32, shuffle=True)

# ---> FILL: Use ReduceLROnPlateau ---
# YOUR CODE HERE:
model_lr = PlainMLP(input_dim=5, hidden_dims=[32, 16], output_dim=1).to(device)
criterion_lr = nn.BCELoss()
optimizer_lr = optim.Adam(model_lr.parameters(), lr=0.01)
scheduler_lr = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer_lr, mode='min', factor=0.5, patience=10
)

Xlr_val_t = torch.from_numpy(Xlr_val).to(device)
ylr_val_t = torch.from_numpy(ylr_val).to(device)

lrs = []
for epoch in range(200):
    model_lr.train()
    for bx, by in lr_train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer_lr.zero_grad()
        loss = criterion_lr(model_lr(bx), by)
        loss.backward()
        optimizer_lr.step()

    model_lr.eval()
    with torch.no_grad():
        val_loss = criterion_lr(model_lr(Xlr_val_t), ylr_val_t).item()

    # ---> FILL: Step the scheduler with val_loss ---
    scheduler_lr.step(val_loss)
    lrs.append(optimizer_lr.param_groups[0]['lr'])

print(f"Final LR: {lrs[-1]:.6f}, Initial LR: 0.01")
print(f"Validation loss: {val_loss:.4f}")


# ============================================================================
# PART E: WARM-UP & GRADIENT CLIPPING
# ============================================================================
print("\n" + "=" * 60)
print("PART E: Warm-up & Gradient Clipping")
print("=" * 60)
# LR WARM-UP: Start with a very small LR and linearly increase over a few
#             epochs.  Critical for transformers / large batches.
# GRADIENT CLIPPING: Cap the gradient norm to prevent exploding gradients.
#                    Common in RNNs and transformers.

# ### EXERCISE 03: Implement a simple linear warm-up ###
# YOUR CODE HERE: write a function that returns the LR for a given step
def warmup_lr(step, warmup_steps=100, target_lr=0.01):
    """
    Linear warmup: LR grows from 0 to target_lr over warmup_steps.
    After warmup, stays at target_lr.
    """
    if step < warmup_steps:
        return target_lr * (step / warmup_steps)
    else:
        return target_lr


# Verify
steps = list(range(0, 200, 20))
for s in steps:
    print(f"  Step {s:3d}: lr = {warmup_lr(s):.4f}")


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why does He initialization use sqrt(2/fan_in) and Xavier use sqrt(1/fan_in)?
#    (Hint: what does ReLU do to half the activations?)
# 2. Why is BatchNorm a regularizer? Why is dropout a regularizer?
#    (Hint: both add noise to the training signal)
# 3. Why does CosineAnnealingLR typically work better than StepLR for
#    state-of-the-art models?
# 4. What is "internal covariate shift" and how does BatchNorm address it?
# 5. When would you NOT use BatchNorm? (Hint: small batch sizes, RNNs)

print("\n" + "=" * 60)
print("CHAPTER 05 COMPLETE")
print("=" * 60)
