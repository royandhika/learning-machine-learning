# Chapter 02 — Linear Models & Optimization (From Scratch)

Implement linear and logistic regression with **only NumPy**. Understand gradient
descent before frameworks hide it. Everything that follows — neural nets,
backprop — builds on this intuition.

## Sections

### 1. Linear Regression — Two Solutions
- **1.1 Normal equation** — closed-form `w = (XᵀX)⁻¹Xᵀy`. FILL: complete the
  formula. THINK: when does it fail (n_features > n_samples, rank-deficient)?
- **1.2 Gradient descent** — `LinearRegressionGD` class. Gradients
  `dL/dw = (2/n)·Xᵀ(Xw−y)`. FILL: compute gradients and update. Plots loss
  curve (`loss_curve.png`).
- **1.3 Comparison with sklearn** — sanity check against `LinearRegression`.

### 2. GD Variants — Batch, Mini-batch, SGD
- Trade-offs described. Exercise: complete `MiniBatchGD` — shuffle, loop over
  mini-batches, compute batch gradients, update. THINK: impact of batch size.

### 3. Logistic Regression (Binary Classification)
- Model `p = σ(Xw+b)`, BCE loss, gradient `dL/dw = Xᵀ(p−y)/n`. FILL: the sigmoid
  function and the gradient step. Plots the decision boundary
  (`logreg_boundary.png`). THINK: linear vs logistic — output range, loss,
  decision boundary shape.

### 4. Regularization
- L2 (Ridge) vs L1 (Lasso): shrink vs sparsity. Exercise: add L2 penalty to the
  gradient in `RidgeRegressionGD`. Observe weights shrink toward zero.

## Key takeaways
- A model is a function `f_w(x)`; training finds the `w` that minimizes a loss.
- Standardize features for GD (not strictly needed for the normal equation).
- The sigmoid derivative cancels the log-loss derivative — that's why the
  logistic gradient is so clean: `Xᵀ(p−y)/n`.
- Shuffle each epoch in mini-batch GD to break ordering bias.

## Outputs
- `loss_curve.png` — GD convergence (log scale)
- `logreg_boundary.png` — decision boundary with P(y=1|x) contour