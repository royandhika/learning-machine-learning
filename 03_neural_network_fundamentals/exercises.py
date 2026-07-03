"""
=============================================================================
CHAPTER 03: NEURAL NETWORK FUNDAMENTALS (FROM SCRATCH WITH NUMPY)
=============================================================================
GOAL: Build a multi-layer perceptron entirely from NumPy.
      Master forward propagation, backpropagation, and the chain rule.
      After this chapter, PyTorch's autograd won't feel like magic.

KEY INSIGHT: A neural network is just a composition of linear transformations
             and non-linear activation functions. Backpropagation is just
             the chain rule applied to this composition.

STRUCTURE OF THIS CHAPTER:
    Part A: Forward propagation — pushing data through the network
    Part B: Backpropagation — computing gradients with the chain rule
    Part C: Training loop — putting it all together
    Part D: Multi-class extension — softmax + cross-entropy

RUN: python 03_neural_network_fundamentals/exercises.py
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)


# ============================================================================
# PART A: FORWARD PROPAGATION
# ============================================================================
print("=" * 60)
print("PART A: FORWARD PROPAGATION")
print("=" * 60)

# A layer computes: Z = X @ W + b, then A = activation(Z)
# The activations of one layer become the inputs to the next layer.

# ---------------------------------------------------------------------------
# Activation functions and their derivatives
# ---------------------------------------------------------------------------

def relu(z):
    """
    ReLU (Rectified Linear Unit).
    f(z) = max(0, z)
    Why ReLU?  It's cheap, avoids vanishing gradient (for z > 0), and works.
    The gradient is 0 for z < 0 and 1 for z > 0.
    """
    return np.maximum(0, z)

def relu_derivative(z):
    """Derivative of ReLU: 1 if z > 0 else 0."""
    return (z > 0).astype(float)

def sigmoid(z):
    """
    Sigmoid: f(z) = 1 / (1 + exp(-z)).
    Squashes values to (0, 1).  Used for binary classification output.
    Problem: saturates for large |z|, causing vanishing gradient.
    """
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # clip to avoid overflow

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def tanh(z):
    """
    Hyperbolic tangent: f(z) = (exp(z) - exp(-z)) / (exp(z) + exp(-z)).
    Squashes to (-1, 1).  Zero-centered (better than sigmoid).
    """
    return np.tanh(z)

def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2

# ---> FILL: Implement the identity function (for regression output) ---
# YOUR CODE HERE:
def linear(z):
    """
    Identity / linear activation (used for regression output).
    f(z) = z.  Derivative = 1 everywhere.
    """
    return z

def linear_derivative(z):
    return np.ones_like(z)


# ---------------------------------------------------------------------------
# 3.1 The building blocks: a single dense layer
# ---------------------------------------------------------------------------
print("\n--- 3.1 Single Dense Layer ---")

class DenseLayer:
    """
    A fully-connected (dense) layer.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    output_dim : int
        Number of output neurons.
    activation : str
        One of 'relu', 'sigmoid', 'tanh', 'linear'.
    """
    def __init__(self, input_dim, output_dim, activation="relu"):
        self.W = None
        self.b = None
        self.activation_name = activation

        # Weight initialization (He for ReLU, Xavier for sigmoid/tanh)
        if activation in ("relu", "linear"):
            # He initialization: weights ~ N(0, sqrt(2 / input_dim))
            # KEY INSIGHT: If weights are too large, activations saturate.
            #              If too small, gradients vanish.  Init matters!
            self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        else:
            # Xavier/Glorot initialization
            scale = np.sqrt(1.0 / input_dim)
            self.W = np.random.randn(input_dim, output_dim) * scale

        self.b = np.zeros((1, output_dim))

        # Store intermediate values for backprop
        self.Z = None    # pre-activation: X @ W + b
        self.A = None    # post-activation: activation(Z)
        self.X = None    # input (for gradient w.r.t. W)

    def forward(self, X):
        """Forward pass: store intermediates for backward pass."""
        self.X = X
        self.Z = X @ self.W + self.b   # shape: (n_samples, output_dim)

        if self.activation_name == "relu":
            self.A = relu(self.Z)
        elif self.activation_name == "sigmoid":
            self.A = sigmoid(self.Z)
        elif self.activation_name == "tanh":
            self.A = tanh(self.Z)
        elif self.activation_name == "linear":
            self.A = self.Z
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")

        return self.A

    def backward(self, dA):
        """
        Backward pass: compute gradients w.r.t. W, b, and the input X.
        Uses the CHAIN RULE:

        dL/dZ = dL/dA * dA/dZ   (gradient of activation)
        dL/dW = X^T @ dL/dZ     (gradient of weights)
        dL/db = sum(dL/dZ)      (gradient of bias)
        dL/dX = dL/dZ @ W^T     (gradient to pass to previous layer)

        Args:
            dA: gradient of loss w.r.t. this layer's output A.  Shape: (n, output_dim)
        Returns:
            dX: gradient of loss w.r.t. this layer's input X. Shape: (n, input_dim)
        """
        # Step 1: Gradient through activation function
        if self.activation_name == "relu":
            dZ = dA * relu_derivative(self.Z)
        elif self.activation_name == "sigmoid":
            dZ = dA * sigmoid_derivative(self.Z)
        elif self.activation_name == "tanh":
            dZ = dA * tanh_derivative(self.Z)
        elif self.activation_name == "linear":
            dZ = dA * linear_derivative(self.Z)
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")

        # Step 2: Gradients for weights and bias
        self.dW = self.X.T @ dZ    # shape: (input_dim, output_dim)
        self.db = np.sum(dZ, axis=0, keepdims=True)  # shape: (1, output_dim)

        # Step 3: Gradient to pass BACKWARD to the previous layer
        dX = dZ @ self.W.T          # shape: (n, input_dim)

        return dX


# Quick sanity test of a single layer
X_test = np.random.randn(4, 3)  # 4 samples, 3 features
layer = DenseLayer(3, 5, activation="relu")
A = layer.forward(X_test)
print(f"Input shape: {X_test.shape} -> Output shape: {A.shape}")


# ============================================================================
# PART B: LOSS FUNCTIONS
# ============================================================================
print("\n" + "=" * 60)
print("PART B: LOSS FUNCTIONS")
print("=" * 60)

def binary_cross_entropy(y_pred, y_true):
    """
    BCE loss for binary classification.
    L = -(1/n) * sum(y * log(p) + (1-y) * log(1-p))
    Returns loss and dL/d(y_pred).
    """
    eps = 1e-8  # avoid log(0)
    n = len(y_true)
    loss = -np.sum(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps)) / n
    dL = -(y_true / (y_pred + eps) - (1 - y_true) / (1 - y_pred + eps)) / n
    return loss, dL

def mse_loss(y_pred, y_true):
    """
    Mean squared error for regression.
    L = (1/n) * sum((y - y_pred)^2)
    Returns loss and dL/d(y_pred).
    """
    n = len(y_true)
    error = y_pred - y_true
    loss = np.mean(error ** 2)
    dL = 2 * error / n
    return loss, dL


# ---> FILL: Implement cross-entropy loss for multi-class classification ---
# YOUR CODE HERE:
def cross_entropy(logits, y_true):
    """
    Cross-entropy loss with softmax (multi-class).

    Args:
        logits: raw scores, shape (n_samples, n_classes)
        y_true: integer labels, shape (n_samples,)
    Returns:
        loss: scalar
        dL: gradient w.r.t. logits, shape (n_samples, n_classes)
    """
    n = len(y_true)
    # Shift for numerical stability (prevents exp overflow)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Loss: -log(probability of correct class)
    eps = 1e-8
    correct_probs = softmax_probs[np.arange(n), y_true]
    loss = -np.mean(np.log(correct_probs + eps))

    # Gradient: (softmax - one_hot)
    dL = softmax_probs.copy()
    dL[np.arange(n), y_true] -= 1
    dL /= n

    return loss, dL


# ============================================================================
# PART C: MULTI-LAYER PERCEPTRON (MLP)
# ============================================================================
print("\n" + "=" * 60)
print("PART C: THE FULL MLP")
print("=" * 60)

class NeuralNetwork:
    """
    A configurable feed-forward neural network.
    Architecture is defined by a list of (output_dim, activation) tuples.
    Example: [(16, 'relu'), (8, 'relu'), (1, 'sigmoid')] => 3-layer binary classifier.
    """

    def __init__(self, layers_config, input_dim):
        """
        Args:
            layers_config: list of (output_dim, activation) for each hidden+output layer
            input_dim: number of input features
        """
        self.layers = []
        prev_dim = input_dim
        for output_dim, activation in layers_config:
            self.layers.append(DenseLayer(prev_dim, output_dim, activation))
            prev_dim = output_dim

    def forward(self, X):
        """Pass data through all layers."""
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def backward(self, dA):
        """Backpropagate gradients through all layers in REVERSE order."""
        d = dA
        for layer in reversed(self.layers):
            d = layer.backward(d)

    def update(self, lr):
        """Gradient descent step on all layers."""
        for layer in self.layers:
            layer.W -= lr * layer.dW
            layer.b -= lr * layer.db

    def predict(self, X):
        out = self.forward(X)
        # Binary classification: threshold at 0.5
        return (out >= 0.5).astype(int).flatten()


# Generate a non-linear dataset (moons) — a linear model CANNOT separate this
X_moons, y_moons = make_moons(n_samples=500, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_moons, y_moons, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Reshape labels to (n, 1) for BCE loss
y_train_2d = y_train.reshape(-1, 1)
y_test_2d = y_test.reshape(-1, 1)

# ---> FILL: Design a network architecture for the moons dataset ---
# The moons dataset has 2 features, 2 classes, and is NOT linearly separable.
# YOUR CODE HERE: Choose layer sizes and activations
nn = NeuralNetwork(
    layers_config=[
        (16, "relu"),
        (8, "relu"),
        (1, "sigmoid"),
    ],
    input_dim=2,
)

# Training loop
lr = 0.1
n_epochs = 2000
train_losses = []
test_accs = []

print("\nTraining the MLP...")
for epoch in range(n_epochs):
    # Forward
    y_pred = nn.forward(X_train)

    # Loss
    loss, dL = binary_cross_entropy(y_pred, y_train_2d)

    # Backward
    nn.backward(dL)

    # Update
    nn.update(lr)

    train_losses.append(loss)

    # Test accuracy
    if epoch % 200 == 0:
        test_pred = nn.predict(X_test)
        test_acc = np.mean(test_pred == y_test)
        test_accs.append(test_acc)
        print(f"  Epoch {epoch:4d}: loss={loss:.4f}, test_acc={test_acc:.4f}")

test_acc_final = np.mean(nn.predict(X_test) == y_test)
print(f"\nFinal test accuracy: {test_acc_final:.4f}")


# Plot decision boundary
def plot_nn_boundary(X, y, nn, title, filename):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = nn.forward(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, Z, levels=20, cmap="RdBu", alpha=0.6)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="blue", label="Class 0", edgecolors="k", s=30)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="red", label="Class 1", edgecolors="k", s=30)
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    print(f"[Saved] {filename}")
    plt.close()


plot_nn_boundary(X_train, y_train, nn, "MLP Decision Boundary (Train)", "03_neural_network_fundamentals/mlp_boundary.png")


# ### THINK 01: Universal Approximation ###
# The Universal Approximation Theorem says that a feed-forward network with
# a single hidden layer and enough neurons can approximate ANY continuous function.
# So why do we use deep networks instead of very wide shallow ones?
# Write your reasoning before continuing.


# ============================================================================
# PART D: MULTI-CLASS MLP (SOFTMAX)
# ============================================================================
print("\n" + "=" * 60)
print("PART D: MULTI-CLASS CLASSIFICATION")
print("=" * 60)

# Generate a 3-class spiral dataset
from sklearn.datasets import make_blobs
X_multi, y_multi = make_blobs(n_samples=600, centers=3, n_features=2, random_state=42, cluster_std=2.5)
Xm_train, Xm_test, ym_train, ym_test = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

scaler_m = StandardScaler()
Xm_train = scaler_m.fit_transform(Xm_train)
Xm_test = scaler_m.transform(Xm_test)

# ---> FILL: Build a multi-class MLP ---
# YOUR CODE HERE: Choose architecture. Output must have 3 neurons with 'linear' activation.
mlp_multi = NeuralNetwork(
    layers_config=[
        (32, "relu"),
        (16, "relu"),
        (3, "linear"),  # 3 classes, raw logits (softmax in loss)
    ],
    input_dim=2,
)

lr_multi = 0.05
n_epochs_multi = 3000

print("\nTraining multi-class MLP...")
for epoch in range(n_epochs_multi):
    logits = mlp_multi.forward(Xm_train)
    loss, dL = cross_entropy(logits, ym_train)
    mlp_multi.backward(dL)
    mlp_multi.update(lr_multi)

    if epoch % 500 == 0:
        preds = np.argmax(logits, axis=1)
        acc = np.mean(preds == ym_train)
        print(f"  Epoch {epoch:4d}: loss={loss:.4f}, train_acc={acc:.4f}")

logits_test = mlp_multi.forward(Xm_test)
test_preds = np.argmax(logits_test, axis=1)
test_acc_multi = np.mean(test_preds == ym_test)
print(f"\nMulti-class test accuracy: {test_acc_multi:.4f}")


# ### EXERCISE 01: Compute parameter count ###
# ---> FILL: Count the number of trainable parameters in mlp_multi
# YOUR CODE HERE:
def count_parameters(network):
    """
    Count total number of trainable parameters (W and b) in the network.
    """
    total = 0
    for layer in network.layers:
        total += layer.W.size + layer.b.size
    return total


print(f"\nTotal trainable parameters in multi-class MLP: {count_parameters(mlp_multi)}")


# ============================================================================
# PART E: DEBUGGING — GRADIENT CHECKING
# ============================================================================
print("\n" + "=" * 60)
print("PART E: NUMERICAL GRADIENT CHECKING")
print("=" * 60)
# This is how you verify your backprop implementation is CORRECT.
# Compute the gradient numerically using finite differences:
#   df/dx ≈ (f(x + epsilon) - f(x - epsilon)) / (2 * epsilon)
# If analytical and numerical gradients match (within 1e-7ish), you're good!

def numerical_gradient(f, x, epsilon=1e-5):
    """
    Compute the gradient of f at x using central finite differences.
    Args:
        f: function that takes a scalar and returns a scalar
        x: point at which to compute gradient
    Returns:
        approx gradient
    """
    return (f(x + epsilon) - f(x - epsilon)) / (2 * epsilon)


# Test on a simple function
def test_func(x):
    return x ** 3 + 2 * x ** 2

# Analytical derivative: 3x^2 + 4x
x = 2.0
analytical = 3 * x**2 + 4 * x
numerical = numerical_gradient(test_func, x)
print(f"x={x}: analytical={analytical}, numerical={numerical:.6f}, error={abs(analytical - numerical):.2e}")


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why is the ReLU gradient 0 for z < 0? What problem does this cause?
#    (Look up "dying ReLU" if you don't know)
# 2. Why do we store Z and X during the forward pass?
# 3. Draw the chain rule path for a 3-layer network:
#    dL/dW1 = dL/dA3 * dA3/dZ3 * dZ3/dA2 * dA1/dZ1 * dZ1/dW1
# 4. Why do we use 'linear' activation on the output layer for multi-class?
# 5. What would happen if we initialized all weights to zero?

print("\n" + "=" * 60)
print("CHAPTER 03 COMPLETE — You've built a neural network from scratch!")
print("You now understand what PyTorch does under the hood.")
print("=" * 60)
