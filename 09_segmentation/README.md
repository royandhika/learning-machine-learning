# Chapter 09 — Image Segmentation: Pixel-Level Understanding

Master semantic segmentation. Build UNet from scratch and understand the
encoder-decoder architecture, skip connections, and pixel-wise losses.

## Sections

### 1. The DoubleConv Block
- `(Conv→BN→ReLU)×2` — the UNet building block. Two stacked 3×3 convs give a 5×5
  receptive field with fewer params and more non-linearity than one 5×5. FILL:
  the `nn.Sequential`.

### 2. The Complete UNet
- `Down` (MaxPool→DoubleConv: halve spatial, double channels), `Up`
  (bilinear/transposed upsample, pad for shape mismatch, concat skip, DoubleConv).
  FILL: `Up.forward` (upsample, pad, cat) and the decoder `Up` layers. Channel
  math verified by a 256×256 forward pass.

### 3. Segmentation Loss Functions
- BCE struggles with class imbalance; Dice loss (1 − 2·|A∩B|/(|A|+|B|)) handles
  it better. FILL: `DiceLoss`. Combined `BCEDiceLoss`.

### 4. IoU / Jaccard Index
- Per-class IoU and mean IoU. FILL: `compute_iou_per_class` (for each class,
  intersection/union, NaN when a class is absent).

### 5. Synthetic Segmentation Dataset
- `ShapeDataset` draws random circles/rectangles with class-label masks (0=bg,
  1=circle, 2=rect). Visualizes samples (`synth_data.png`).

### 6. Train UNet on Synthetic Data
- 5 epochs with CrossEntropyLoss, reports mIoU each epoch. Visualizes input vs
  GT vs prediction (`unet_results.png`).

## Key takeaways
- Segmentation classifies every pixel; UNet solves **semantic** segmentation
  (not instance).
- Skip connections recover fine spatial detail that max-pooling discards.
- A 1×1 conv at the output layer is a per-pixel classifier over channels.
- Bilinear upsampling is cheaper than transposed conv; sometimes preferred to
  avoid checkerboard artifacts.

## Outputs
- `synth_data.png` — synthetic images + masks
- `unet_results.png` — input / ground truth / prediction triples