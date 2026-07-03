# AGENTS.md — Machine Learning / Deep Learning / CV Curriculum

## Overview
Python 3.10, uv-managed venv at `.venv/`. This is a self-study curriculum for mastering deep learning and computer vision, structured as 12 progressive chapters from NumPy fundamentals through self-supervised learning.

## Setup
```bash
uv pip install -r requirements.txt
# or: pip install -r requirements.txt
```

## Commands
- Run a chapter: `python XX_chapter_name/exercises.py`
- Each chapter is self-contained and creates its own output plots in its folder.
- Chapters should be worked through in order (01 -> 12). Each builds on the previous.

## Architecture
- 12 numbered chapter folders, each with one `exercises.py` file.
- Chapters 01-03: NumPy-only (from scratch implementations).
- Chapters 04+: PyTorch.
- `data/` directory is auto-created by torchvision when downloading datasets (MNIST, CIFAR-10).
- No test framework — each chapter prints outputs and saves plots for manual verification.
- `# TODO:` and `# FILL:` markers indicate exercises. `# YOUR CODE HERE:` precedes code the learner must write (answers are already filled in as reference solutions).

## Dataset Downloads
First run of chapters 06-07 downloads MNIST (~13MB) and CIFAR-10 (~170MB) to `./data/`. CIFAR-10 training (chapter 07 with ResNet) is slow on CPU — use CUDA if available.

## Notes
- GPU is auto-detected via `torch.cuda.is_available()`.
- Some chapters intentionally use small epochs/datasets to stay runnable.
- Images saved as PNGs are used by figures in later sections of the same chapter, but chapters do not depend on output from other chapters.
