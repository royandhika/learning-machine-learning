# Chapter 12 — Self-Supervised Learning & Contrastive Methods

Understand self-supervised learning — the dominant paradigm for representation
learning in CV. Learn that labels can come from the data itself.

## Sections

### 1. Pretext Task — Rotation Prediction
- Rotate an unlabeled image by 0/90/180/270 and train a CNN to predict the
  angle; this forces learning of object structure. FILL: the `RotationPredictor`
  CNN. `generate_rotation_data` applies `torch.rot90`
  (`rotation_task.png`). Trained on MNIST **ignoring digit labels**.

### 2. Contrastive Learning (SimCLR)
- Two augmentations of the SAME image attract in latent space; different images
  repel. NT-Xent loss = `−log(e^{sim(zᵢ,zⱼ)/τ} / Σ_{k≠i} e^{sim(zᵢ,zₖ)/τ})`
  with cosine similarity. FILL: `nt_xent_loss` — concat views, pairwise sim / τ,
  mask the diagonal, cross-entropy against the positive-pair labels.

### 3. A Minimal SimCLR Pipeline
- `ContrastiveEncoder` (MLP → L2-normalized embedding) + `SimCLRProjector`
  (projection head `g` used only for the loss, discarded afterward). FILL: the
  encoder and projector.

### 4. Creating Positive Pairs via Augmentation
- Exercise: `contrastive_augmentation` (flip + noise). Visualizes positive pairs
  (`positive_pairs.png`).

### 5. Train a Minimal Contrastive Model
- 20 epochs of self-supervised pre-training on 1000 unlabeled MNIST images.

### 6. Linear Evaluation Protocol
- Freeze the encoder; train only a linear classifier on 100 labeled examples;
  measure accuracy on the full test set. The standard SSL evaluation.

### 7. Modern SSL Landscape
- Contrastive (SimCLR, MoCo), non-contrastive (BYOL, SimSiam, DINO, DINOv2),
  masked image modeling (MAE, BEiT, SimMIM, I-JEPA).

## Key takeaways
- "Self-supervised" = labels are derived from the data (e.g., the rotation we
  applied), not human-annotated.
- SimCLR needs large batches (more negatives); MoCo uses a momentum encoder +
  queue to avoid this.
- "Collapse" = the encoder maps everything to the same point; BYOL/SimSiam
  prevent it via stop-gradients / predictors.
- The projection head is discarded after training — only the encoder transfers.
- MAE masks patches (like BERT masks tokens) but at a high 75% mask ratio.

## Outputs
- `rotation_task.png` — rotated bar at k = 0,1,2,3
- `positive_pairs.png` — original vs augmented view pairs