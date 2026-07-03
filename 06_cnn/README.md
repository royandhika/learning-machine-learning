# Chapter 06 — Convolutional Neural Networks (CNNs)

Master the convolution operation, implement 2D conv from scratch, build modern
CNN architectures, and visualize learned features.

## Sections

### Part A: 2D Convolution from Scratch (NumPy)
- `conv2d_numpy(image, kernel, stride, padding)` — the sliding-window element-wise
  product + sum. FILL: implement the loops. Tested with a Sobel horizontal edge
  detector on a synthetic bar image. THINK: why does the kernel detect edges?
- **1.1 Stride & padding** — `compute_output_shape` (standard floor formula).
  Exercise: `compute_transposed_output_shape` `(H−1)·S − 2P + K`.

### Part B: CNN Architectures in PyTorch
- `SimpleCNN` for 28×28 MNIST: `[Conv→ReLU→Pool]×2 → Flatten → FC`. FILL:
  compute the flattened size `64·7·7`.

### Part C: Train a CNN on MNIST
- Standard MNIST pipeline (download, normalize, DataLoader). FILL: the 5-step
  `train_epoch` loop and `evaluate`. 5 epochs of training.

### Part D: Visualizing CNN Filters
- Plots Conv1's 32 learned 3×3 kernels (`conv1_kernels.png`) and the feature
  maps after Conv1+ReLU for a sample image (`feature_maps.png`).

### Part E: Receptive Fields
- `compute_receptive_field` iterates `RF += (k−1)·jump; jump *= stride` over a
  VGG-like layer list — shows how RF grows with depth (final RF over 40 pixels).

### Part F: LeNet-5 (1998) — The Original CNN
- `Conv→Pool→Conv→Pool→FC→FC→Output` for 32×32 input. FILL: complete the
  architecture (conv1, pool1, conv2, pool2, three FCs).

## Key takeaways
- Three inductive biases: translation equivariance (weight sharing), locality,
  hierarchy.
- Output size: `⌊(H + 2P − D(K−1) − 1)/S + 1⌋`.
- Two stacked 3×3 convs equal one 5×5 receptive field but with fewer
  parameters and more non-linearity — hence small filters win.
- Receptive field grows with depth, letting deep nets see the whole image.

## Outputs
- `conv1_kernels.png` — 32 learned 3×3 filters
- `feature_maps.png` — feature maps after Conv1 + ReLU