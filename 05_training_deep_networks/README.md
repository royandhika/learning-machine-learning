# Chapter 05 — Training Deep Networks: The Craft

Master the techniques that make deep networks actually converge. The training
recipe (init, norm, regularization, optimizer, LR schedule) is what separates a
60% model from a 99% model.

## Sections

### Part A: Weight Initialization
- Why zero init fails (symmetry), why large/small init explodes/vanishes.
  Compares Normal(0,1), Small(0,0.01), Xavier, He across 5 layers — plots
  activation std per layer (`init_comparison.png`). THINK: why does normal(0,1)
  explode under ReLU?

### Part B: Batch Normalization
- `BNMLP` (BN→ReLU) vs `PlainMLP`. BN uses batch stats in training, running
  averages in eval; acts as a regularizer and enables higher LRs. Trains both at
  a high LR (0.1) with SGD — BN should converge, plain may not
  (`batchnorm_comparison.png`). THINK: BN before ReLU?

### Part C: Dropout
- Random zeros `p` of neurons in training; `(1-p)` scaling at test time (built
  into PyTorch). Large model on small data (50 samples). Exercise: train
  `DropoutMLP` with `dropout=0` and `dropout=0.5` — overfit vs regularized
  (`dropout_comparison.png`).

### Part D: Learning Rate Scheduling
- Step, cosine annealing, exponential decay functions visualized
  (`lr_schedules.png`). Exercise: `ReduceLROnPlateau` stepping on validation
  loss.

### Part E: Warm-up & Gradient Clipping
- Linear LR warm-up (critical for transformers/large batches). Exercise: write
  `warmup_lr(step, warmup_steps, target_lr)`. Concept: gradient clipping caps
  the gradient norm to prevent exploding gradients.

## Key takeaways
- He init uses `√(2/fan_in)` for ReLU (the 2 accounts for ReLU killing half the
  activations); Xavier uses `√(2/(fan_in+fan_out))` for sigmoid/tanh.
- BN and Dropout both regularize by injecting noise into the training signal.
- Cosine annealing typically beats StepLR for SOTA models.
- Don't use BatchNorm with tiny batches or RNNs (use LayerNorm/GroupNorm).

## Outputs
- `init_comparison.png` — activation std per layer for 4 init strategies
- `batchnorm_comparison.png` — BN vs plain at high LR
- `dropout_comparison.png` — train/test loss, dropout vs no dropout
- `lr_schedules.png` — step / cosine / exponential LR curves