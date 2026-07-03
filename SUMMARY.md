# Curriculum Summary — Deep Learning & Computer Vision

A 12-chapter, progressively-graded curriculum for mastering deep learning and
computer vision. Built for self-study by a working data engineer preparing for
an AI master's programme.

## How to use this curriculum

```bash
pip install -r requirements.txt          # one-time setup
python 01_numpy_pandas_basics/exercises.py   # run chapters in order
```

Each chapter is one self-contained `exercises.py`. They build on each other —
**do them in order (01 → 12)**. Every chapter prints outputs and saves PNG
plots to its own folder for manual verification.

### Learning format
- **`# YOUR CODE HERE:`** — you write the code (reference solutions are filled in).
- **`# ---> FILL:`** — a targeted exercise inside a function/class.
- **`### THINK ###`** — a conceptual question; answer in your head before reading on.
- **`CONCEPT CHECKPOINT`** — end-of-chapter questions to test understanding.

## Chapter overview

| # | Chapter | Focus | Stack | Key skills |
|---|--------|-------|-------|-----------|
| 01 | `01_numpy_pandas_basics` | Scientific computing basics | NumPy, Pandas, Matplotlib | Array ops, broadcasting, axis, indexing, EDA, missing data |
| 02 | `02_linear_models` | Linear & logistic regression from scratch | NumPy | Normal equation, gradient descent, mini-batch SGD, BCE, L1/L2 |
| 03 | `03_neural_network_fundamentals` | MLPs by hand | NumPy | Forward/backward prop, chain rule, activations, softmax, gradient checking |
| 04 | `04_pytorch_foundations` | Transition to PyTorch | PyTorch | Tensors, autograd, `nn.Module`, DataLoader, full training loop, save/load |
| 05 | `05_training_deep_networks` | Training recipes | PyTorch | He/Xavier init, BatchNorm, Dropout, LR schedules, warm-up, grad clipping |
| 06 | `06_cnn` | Convolutional networks | PyTorch + NumPy | 2D conv from scratch, padding/stride, LeNet, receptive fields, filter viz, MNIST |
| 07 | `07_image_classification` | Real-world classification | PyTorch | CIFAR-10, ResNet transfer learning, fine-tuning, augmentation, CutMix, checkpointing |
| 08 | `08_object_detection` | Detection concepts | NumPy + Matplotlib | Sliding window, IoU, NMS, anchor boxes, box encoding, YOLO grid, mAP |
| 09 | `09_segmentation` | Pixel-level prediction | PyTorch | UNet from scratch, skip connections, Dice/BCE loss, IoU metric, synthetic data |
| 10 | `10_generative_models` | Generative families | PyTorch | Autoencoder, VAE (reparameterization, KL), GAN (minimax), diffusion forward process |
| 11 | `11_vision_transformers` | Transformers for vision | PyTorch | Scaled dot-product attention, multi-head attention, ViT, patch embedding, CLS token |
| 12 | `12_self_supervised_learning` | SSL & contrastive learning | PyTorch | Rotation pretext task, SimCLR NT-Xent loss, positive pairs, linear evaluation |

## Difficulty progression

```
Easy ━━━━━━━━━━━━━━━━━━▶ Medium ━━━━━━━━━━━━━━━━━━▶ Hard
 01  02  03  04  05  06    07  08  09              10  11  12
```

- **Ch 01–05**: Fundamentals & optimization. No domain knowledge needed.
- **Ch 06–09**: Core computer vision. First real image datasets (MNIST, CIFAR-10).
- **Ch 10–12**: Modern / research-level topics. State-of-the-art architectures.

## Datasets

First run of chapters 06–07 downloads datasets to `./data/`:
- **MNIST** (~13 MB) — chapters 06, 10, 11, 12
- **CIFAR-10** (~170 MB) — chapter 07
- **Synthetic data** — chapters 08, 09 (no download)

CIFAR-10 training (ResNet, chapter 07) is slow on CPU — use CUDA if available.
GPU is auto-detected via `torch.cuda.is_available()`.

## Review status

All 12 chapters reviewed and verified:
- ✅ Syntax: all files pass `python -m py_compile`
- ✅ Conceptual correctness checked per chapter
- ✅ Exercises have reference solutions
- ✅ Bugs fixed during review:
  - Ch 06: f-string interpolation for receptive field print
  - Ch 08: IoU expected value for "box inside box" test case
  - Ch 05: removed deprecated `verbose=True` in `ReduceLROnPlateau`

## Output artifacts

Each chapter saves PNG visualizations to its own folder (e.g.
`06_cnn/conv1_kernels.png`). These are used by figures within the same chapter
only; **chapters do not depend on output from other chapters**.

See the per-chapter `README.md` in each folder for a detailed section-by-section
summary.