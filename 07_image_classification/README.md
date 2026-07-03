# Chapter 07 — Image Classification: Transfer Learning & Beyond

Go beyond MNIST to real-world images (CIFAR-10). Master transfer learning, data
augmentation, and fine-tuning strategies.

## Sections

### 1. Preparing CIFAR-10
- FILL: train transforms (RandomFlip, RandomCrop+padding, ColorJitter, normalize)
  vs test transforms (normalize only). Visualizes augmented samples
  (`cifar_samples.png`).

### 2. Training From Scratch (Baseline)
- `CIFAR10_CNN`: `[Conv→BN→ReLU]×2 → MaxPool` blocks ×3 → AdaptiveAvgPool → FC.
  FILL: the classifier head.

### 3. Transfer Learning with ResNet-18
- ResNet's skip connections (`F(x)+x`) solve vanishing gradients. FILL:
  `build_resnet18_transfer` — replace conv1 (3×3, stride 1) and maxpool
  (Identity) for 32×32 images, swap the FC head, optionally freeze the backbone.

### 4. Training Utilities
- `AverageMeter`, `train_epoch`, `validate`.

### 5. Scratch vs Transfer Learning
- Trains both for 5 epochs and compares — plots test accuracy + train loss
  (`scratch_vs_transfer.png`).

### 6. Fine-Tuning Strategies
- Discriminative LR (early layers low LR, head high LR). Exercise:
  `get_discriminative_params` splits backbone vs head param groups.

### 7. Data Augmentation Deep Dive
- Lists the key augmentations and advanced ones (MixUp, CutMix). Exercise:
  implement `cutmix` — Beta-sampled λ, random box cutout, mixed labels.

### 8. Checkpointing
- `save_checkpoint` with model/optimizer state + metadata.

## Key takeaways
- Transfer learning works because early layers learn universal features (edges,
  textures); only later layers need retraining.
- Freeze the backbone for small/similar datasets; fine-tune for large ones.
- Use RandomCrop during training but CenterCrop during testing.
- `AdaptiveAvgPool2d(1)` removes the dependence on a fixed input size for the
  FC head.

## Outputs
- `cifar_samples.png` — augmented training samples
- `scratch_vs_transfer.png` — accuracy/loss comparison
- `best_model.pth` — checkpoint