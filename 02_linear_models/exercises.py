"""
=============================================================================
CHAPTER 02: LINEAR MODELS & OPTIMIZATION (FROM SCRATCH)
=============================================================================
GOAL: Implement linear regression and logistic regression with ONLY NumPy.
      Understand gradient descent before frameworks hide it from you.
      Everything that follows — neural nets, backprop — builds on THIS intuition.

CRITICAL CONCEPT: A "model" is just a function f_w(x) parameterized by weights w.
                  "Training" means finding the w that minimizes a loss function.
                  Gradient descent gives us the algorithm to find that w.

RUN: python 02_linear_models/exercises.py
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression as SklearnLR

# Set seeds for reproducibility
np.random.seed(42)


# ============================================================================
# SECTION 1: LINEAR REGRESSION — THE TWO SOLUTION METHODS
# ============================================================================
# Problem: y = X @ w + b + noise   (where @ is matrix multiplication)
# Goal: Find w and b that minimize MSE = (1/n) * sum((y_pred - y_true)^2)
#
# Method A: Normal Equation (closed-form, exact, O(d^3) complexity)
#           w = (X^T X)^{-1} X^T y
#           Used when n (samples) >> d (features) and d is small.
#
# Method B: Gradient Descent (iterative, approximate, O(n*d) per step)
#           w := w - lr * gradient
#           Used when d is large (thousands+) or when adding a bias term.

# Generate synthetic data: y = 3*x1 + 2*x2 - 5 + noise
n_samples = 200
X = np.random.randn(n_samples, 2)  # 2 features, 200 samples
true_w = np.array([3.0, 2.0])       # We'll try to recover these
true_b = -5.0
y = X @ true_w + true_b + np.random.randn(n_samples) * 0.5

print("=" * 60)
print("SECTION 1: Linear Regression from Scratch")
print("=" * 60)
print(f"True weights: w={true_w}, b={true_b}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (IMPORTANT for gradient descent!)
# Without standardization, different feature scales cause GD to zigzag.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------------------------------------------
# 1.1 Normal Equation
# ---------------------------------------------------------------------------
print("\n--- 1.1 Normal Equation ---")
# Add bias column (column of 1s)
X_train_bias = np.c_[np.ones(X_train_scaled.shape[0]), X_train_scaled]

# w = (X^T X)^{-1} X^T y
# ---> FILL: Complete the normal equation ---
# YOUR CODE HERE:
XTX = X_train_bias.T @ X_train_bias            # X^T X
XTX_inv = np.linalg.inv(XTX)                    # (X^T X)^{-1}
w_normal = XTX_inv @ X_train_bias.T @ y_train   # (X^T X)^{-1} X^T y

print(f"Normal equation weights (includes bias): {w_normal}")
print(f"  bias ≈ {w_normal[0]:.4f} (true: {true_b})")
print(f"  w1   ≈ {w_normal[1]:.4f} (true: {true_w[0]})")
print(f"  w2   ≈ {w_normal[2]:.4f} (true: {true_w[1]})")

# Predict and compute error
y_pred_normal = X_train_bias @ w_normal
mse_train = np.mean((y_pred_normal - y_train) ** 2)
print(f"Train MSE: {mse_train:.4f}")

# ### THINK 01: When does the normal equation fail? ###
# What happens if n_features > n_samples?  What is the rank of X^T X then?
# Why do we add a column of 1s (bias column)?
# Write your thoughts before moving on.


# ---------------------------------------------------------------------------
# 1.2 Gradient Descent
# ---------------------------------------------------------------------------
print("\n--- 1.2 Gradient Descent ---")
# The MSE loss for linear regression: L = (1/n) * ||Xw - y||^2
# The gradient w.r.t. w:             dL/dw = (2/n) * X^T (Xw - y)

class LinearRegressionGD:
    """
    Linear regression trained with gradient descent.

    Parameters
    ----------
    lr : float
        Learning rate (step size). Too high => diverges. Too low => slow.
    n_epochs : int
        Number of passes through the full dataset.
    """
    def __init__(self, lr=0.01, n_epochs=1000):
        self.lr = lr
        self.n_epochs = n_epochs
        self.w = None
        self.b = None
        self.loss_history = []

    def predict(self, X):
        return X @ self.w + self.b

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # Initialize weights
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []

        for epoch in range(self.n_epochs):
            # Forward pass: make predictions
            y_pred = self.predict(X)

            # Compute gradients
            # loss = (1/n) * sum((y_pred - y)^2)
            # dL/dw = (2/n) * X^T (y_pred - y)
            # dL/db = (2/n) * sum(y_pred - y)

            error = y_pred - y

            # ---> FILL: Compute gradients ---
            # YOUR CODE HERE:
            dw = (2 / n_samples) * X.T @ error
            db = (2 / n_samples) * np.sum(error)

            # ---> FILL: Update parameters ---
            # YOUR CODE HERE:
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # Track loss
            loss = np.mean(error ** 2)
            self.loss_history.append(loss)

            if epoch % 200 == 0:
                print(f"  Epoch {epoch:4d}: loss = {loss:.4f}")

        return self


# Train with GD
lr_gd = LinearRegressionGD(lr=0.01, n_epochs=1000)
lr_gd.fit(X_train_scaled, y_train)

print(f"\nGradient descent weights: w={lr_gd.w}, b={lr_gd.b:.4f}")
y_pred_gd = lr_gd.predict(X_test_scaled)
mse_test_gd = np.mean((y_pred_gd - y_test) ** 2)
print(f"Test MSE: {mse_test_gd:.4f}")

# Plot loss curve
fig, ax = plt.subplots()
ax.plot(lr_gd.loss_history)
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.set_title("Gradient Descent Convergence")
ax.set_yscale("log")
plt.savefig("02_linear_models/loss_curve.png", dpi=100)
plt.close()


# ---------------------------------------------------------------------------
# 1.3 Comparing with sklearn
# ---------------------------------------------------------------------------
print("\n--- 1.3 Comparison with sklearn ---")
sklearn_model = SklearnLR()
sklearn_model.fit(X_train_scaled, y_train)
print(f"sklearn w: {sklearn_model.coef_}, sklearn b: {sklearn_model.intercept_:.4f}")
print(f"Our GD w:  {lr_gd.w}, Our GD b:  {lr_gd.b:.4f}")


# ============================================================================
# SECTION 2: GRADIENT DESCENT VARIANTS
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: GD Variants — Batch, Mini-batch, SGD")
print("=" * 60)
# Three flavors of gradient descent, and when to use each:
#
# BATCH GD:        Gradient computed on the ENTIRE dataset each step.
#                  Pros: stable convergence.  Cons: slow per epoch on big data.
#
# STOCHASTIC GD:   Gradient computed on ONE random sample each step.
#                  Pros: fast updates, escapes local minima.
#                  Cons: noisy, needs annealing LR.
#
# MINI-BATCH GD:   Gradient computed on a small BATCH (e.g., 32 samples).
#                  Best of both worlds.  This is what PyTorch uses.

# ### EXERCISE 01: Implement mini-batch GD ###
# Complete the MiniBatchGD class below.

class MiniBatchGD:
    def __init__(self, lr=0.01, batch_size=32, n_epochs=500):
        self.lr = lr
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.w = None
        self.b = None
        self.loss_history = []

    def predict(self, X):
        return X @ self.w + self.b

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []

        for epoch in range(self.n_epochs):
            # Shuffle data each epoch (why? prevents cycles / ordering bias)
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            # ---> FILL: Loop over mini-batches ---
            # YOUR CODE HERE:
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                batch_len = len(X_batch)

                # ---> FILL: Compute gradient on batch and update ---
                y_pred = self.predict(X_batch)
                error = y_pred - y_batch
                dw = (2 / batch_len) * X_batch.T @ error
                db = (2 / batch_len) * np.sum(error)
                self.w -= self.lr * dw
                self.b -= self.lr * db

            # Full loss
            total_error = self.predict(X) - y
            loss = np.mean(total_error ** 2)
            self.loss_history.append(loss)

            if epoch % 100 == 0:
                print(f"  Epoch {epoch:4d}: loss = {loss:.4f}")

        return self


mb_gd = MiniBatchGD(lr=0.01, batch_size=32, n_epochs=500)
mb_gd.fit(X_train_scaled, y_train)
print(f"MiniBatchGD Test MSE: {np.mean((mb_gd.predict(X_test_scaled) - y_test) ** 2):.4f}")


# ### THINK 02: Impact of batch size ###
# If batch_size=1       => Stochastic GD (noisy, potentially faster to converge in wall-clock)
# If batch_size=n       => Batch GD (stable, slow per step)
# If batch_size=32      => Mini-batch (sweet spot)
# What happens if batch_size is too large? Too small? Write your thoughts.


# ============================================================================
# SECTION 3: LOGISTIC REGRESSION (BINARY CLASSIFICATION)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Logistic Regression from Scratch")
print("=" * 60)
# Logistic regression = linear regression + sigmoid + binary cross-entropy loss.
#
# Model:     p = sigmoid(X @ w + b)  where sigmoid(z) = 1 / (1 + exp(-z))
# Loss:      L = -(y * log(p) + (1-y) * log(1-p))    [binary cross-entropy]
# Gradient:  dL/dw = X^T (p - y) / n   (beautifully simple!)

# Generate classification data: two Gaussian blobs
from sklearn.datasets import make_classification
X_clf, y_clf = make_classification(
    n_samples=500, n_features=2, n_redundant=0,
    n_clusters_per_class=1, random_state=42
)
X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

scaler_clf = StandardScaler()
X_clf_train = scaler_clf.fit_transform(X_clf_train)
X_clf_test = scaler_clf.transform(X_clf_test)


# ---> FILL: Implement the sigmoid function ---
# YOUR CODE HERE:
def sigmoid(z):
    """
    Compute the sigmoid (logistic) function.
    Args: z — can be a scalar, vector, or matrix (NumPy array)
    Returns: 1 / (1 + exp(-z))
    """
    return 1 / (1 + np.exp(-z))


class LogisticRegressionGD:
    """
    Binary logistic regression using gradient descent.

    The decision boundary is a LINE in feature space.
    The sigmoid squashes the linear output to [0, 1] —> interpreted as P(y=1|x).
    """
    def __init__(self, lr=0.1, n_epochs=1000):
        self.lr = lr
        self.n_epochs = n_epochs
        self.w = None
        self.b = None

    def predict_proba(self, X):
        """Return P(y=1|x) for each sample."""
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        """Return class labels (0 or 1)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.n_epochs):
            # Forward
            probs = self.predict_proba(X)          # shape (n,)

            # ---> FILL: Compute gradients ---
            # HINT: The gradient of BCE w.r.t. logits is (probs - y) / n
            # YOUR CODE HERE:
            error = probs - y
            dw = X.T @ error / n_samples
            db = np.sum(error) / n_samples

            # Update
            self.w -= self.lr * dw
            self.b -= self.lr * db

            if epoch % 200 == 0:
                loss = -np.mean(y * np.log(probs + 1e-8) + (1 - y) * np.log(1 - probs + 1e-8))
                acc = np.mean(self.predict(X) == y)
                print(f"  Epoch {epoch:4d}: loss={loss:.4f}, acc={acc:.4f}")

        return self


logreg = LogisticRegressionGD(lr=0.1, n_epochs=1000)
logreg.fit(X_clf_train, y_clf_train)

test_acc = np.mean(logreg.predict(X_clf_test) == y_clf_test)
print(f"\nLogistic Regression Test Accuracy: {test_acc:.4f}")
print(f"Weights: {logreg.w}, Bias: {logreg.b:.4f}")


# Plot decision boundary
def plot_decision_boundary(X, y, model, title, filename):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict_proba(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    contour = ax.contourf(xx, yy, Z, levels=20, cmap="RdBu", alpha=0.6)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="blue", label="Class 0", edgecolors="k", s=30)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="red", label="Class 1", edgecolors="k", s=30)
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)
    ax.set_title(title)
    ax.legend()
    plt.colorbar(contour, ax=ax, label="P(y=1|x)")
    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    print(f"[Saved] {filename}")
    plt.close()


plot_decision_boundary(X_clf_train, y_clf_train, logreg,
                       "Logistic Regression Decision Boundary (Train)", "02_linear_models/logreg_boundary.png")


# ### THINK 03: Connecting the dots ###
# What is the key difference between linear regression and logistic regression?
# 1) Output range:
# 2) Loss function:
# 3) Decision boundary shape:
# Answer these BEFORE moving to the next chapter!


# ============================================================================
# SECTION 4: REGULARIZATION
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: L1 vs L2 Regularization")
print("=" * 60)
# Regularization prevents overfitting by penalizing large weights.
#
# L2 (Ridge):   loss += lambda * ||w||^2    (shrinks all weights toward 0)
# L1 (Lasso):   loss += lambda * ||w||_1    (drives some weights to exactly 0 => feature selection)
#
# In gradient descent, this adds a term to the gradient:
#   L2: dw_regularization = 2 * lambda * w
#   L1: dw_regularization = lambda * sign(w)

# ### EXERCISE 02: Add L2 regularization to LinearRegressionGD ###
# Modify the fit() method of LinearRegressionGD (copy the class below and add L2):

class RidgeRegressionGD:
    """
    Linear regression with L2 (Ridge) regularization.
    lambda=0 => same as ordinary least squares.
    """
    def __init__(self, lr=0.01, n_epochs=1000, l2_lambda=0.1):
        self.lr = lr
        self.n_epochs = n_epochs
        self.l2_lambda = l2_lambda
        self.w = None
        self.b = None

    def predict(self, X):
        return X @ self.w + self.b

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.n_epochs):
            error = self.predict(X) - y

            # ---> FILL: Add L2 penalty to dw gradient ---
            # YOUR CODE HERE:
            dw = (2 / n_samples) * X.T @ error + 2 * self.l2_lambda * self.w
            db = (2 / n_samples) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

        return self


print("Implementing RidgeRegressionGD — compare weights with vs without regularization.")
ridge = RidgeRegressionGD(lr=0.01, n_epochs=1000, l2_lambda=10.0)
ridge.fit(X_train_scaled, y_train)
print(f"Ridge (lambda=10) w: {ridge.w}, b: {ridge.b:.4f}")
print(f"Ordinary GD  w: {lr_gd.w}, b: {lr_gd.b:.4f}")
# Notice how L2 shrinks the weights toward zero!


# ============================================================================
# CONCEPT CHECKPOINT (answer these BEFORE moving on):
# ============================================================================
# 1. Why must we standardize features for gradient descent but NOT for the normal equation?
# 2. What happens if the learning rate is too large in SGD?
# 3. Why do we shuffle data each epoch in mini-batch GD?
# 4. In logistic regression, why is the gradient dL/dw = X^T(p-y)/n so clean?
#    (Hint: the sigmoid derivative cancels out with the log loss derivative)
# 5. How does L1 regularization produce sparse weights but L2 does not?

print("\n" + "=" * 60)
print("CHAPTER 02 COMPLETE — You now understand optimization fundamentals.")
print("=" * 60)
