# Chapter 04 — PyTorch Foundations

Transition from NumPy to PyTorch. Learn tensors, autograd, `nn.Module`,
DataLoader, and build your first complete PyTorch training loop.

## Sections

### 1. Tensors — PyTorch's ndarray
- NumPy ↔ torch conversion (shared memory warning), creation routines,
  broadcasting. Exercise: a 4×4 ones tensor with zero diagonal. **1.2** GPU
  transfer via `.to(device)`.

### 2. Autograd — The Magic
- `requires_grad=True` builds a computation graph; `.backward()` walks it.
  Example: `y = x²`. Exercise: gradient of `a³ + 2ab + b²` at (2,3) — verify
  against `3a²+2b`, `2a+2b`. **2.1** autograd through a manual layer. **2.2**
  common patterns: `zero_grad()` before each backward (gradients accumulate!),
  `no_grad()` for inference.

### 3. nn.Module — The Building Block
- Override `__init__` + `forward`; never write `backward`. `MyFirstMLP` via
  `nn.Sequential`. FILL: build an MLP with two hidden layers (16, 8). **3.1**
  Loss functions (MSE/BCE/BCEWithLogits/CrossEntropy) and optimizers
  (SGD/Adam/RMSprop).

### 4. DataLoader — Feeding Data Efficiently
- Custom `Dataset` vs built-in `TensorDataset`. Batching, shuffling,
  `num_workers`, collating.

### 5. The Complete Training Loop
- The 5-step template (zero_grad → forward → loss → backward → step). Trained on
  **moons** with BCELoss. FILL: complete the per-batch steps. Plots
  `training_curves.png` (loss + accuracy).

### 6. Advanced nn.Module Patterns
- `nn.Sequential` introspection; a `DebugMLP` that optionally returns
  intermediate activations. Exercise: multi-class MLP with `CrossEntropyLoss`
  on blobs (raw logits, no final softmax).

### 7. Saving & Loading Models
- `state_dict` save/load (recommended). Verify original and loaded models
  produce identical outputs.

## Key takeaways
- Calling `.backward()` multiple times without `zero_grad()` accumulates
  gradients — this is intentional for RNNs but catches beginners.
- `BCEWithLogitsLoss` is numerically safer than `BCELoss` (sigmoid built in).
- `CrossEntropyLoss` expects raw logits — it applies log-softmax internally.
- `model.train()` / `model.eval()` toggle dropout/batchnorm behavior.

## Outputs
- `training_curves.png` — training loss + test accuracy
- `model_weights.pth` — saved state_dict