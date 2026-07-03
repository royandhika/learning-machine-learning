# Chapter 03 — Neural Network Fundamentals (From Scratch with NumPy)

Build a multi-layer perceptron entirely from NumPy. Master forward propagation,
backpropagation, and the chain rule. After this, PyTorch's autograd won't feel
like magic.

## Sections

### Part A: Forward Propagation
- **Activations**: ReLU, sigmoid, tanh, linear — each with its derivative.
  FILL: the identity (linear) activation. Sigmoid is clipped to avoid overflow.
- **3.1 `DenseLayer`** — a fully-connected layer with He/Xavier init, stores
  `X`, `Z`, `A` for backprop. `forward()` and `backward()` use the chain rule:
  `dZ = dA · activation'(Z)`, `dW = Xᵀ·dZ`, `db = ΣdZ`, `dX = dZ·Wᵀ`.

### Part B: Loss Functions
- `binary_cross_entropy` and `mse_loss` each return loss + gradient. FILL:
  `cross_entropy` — numerically-stable softmax, log-prob of correct class,
  gradient `(softmax − one_hot)/n`.

### Part C: The Full MLP
- `NeuralNetwork` chains `DenseLayer`s; `backward()` walks layers in reverse;
  `update()` does a GD step. Trained on the non-linear **moons** dataset.
  FILL: design the architecture. Plots the decision boundary
  (`mlp_boundary.png`). THINK: Universal Approximation — why deep vs wide?

### Part D: Multi-Class Classification
- 3-class blobs. FILL: build a multi-class MLP with 3 linear-output neurons.
  Trains with the from-scratch cross-entropy. Exercise: `count_parameters`.

### Part E: Gradient Checking
- Numerical gradient via central finite differences. Verifies analytical
  derivatives against `f(x)=x³+2x²` (analytical `3x²+4x`).

## Key takeaways
- A neural net is just composed linear maps + non-linearities; backprop is just
  the chain rule applied to that composition.
- He init for ReLU (`√(2/fan_in)`), Xavier for sigmoid/tanh (`√(1/fan_in)`) —
  ReLU kills half the activations, hence the factor-2.
- Store intermediates (`X`, `Z`) during forward; they're needed for the backward
  pass.
- Zero init fails: all neurons learn identical features (symmetry).

## Outputs
- `mlp_boundary.png` — non-linear decision boundary on the moons dataset