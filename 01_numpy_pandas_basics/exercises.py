"""
=============================================================================
CHAPTER 01: NUMPY, PANDAS & MATPLOTLIB FUNDAMENTALS
=============================================================================
GOAL: Master the bread-and-butter tools every ML engineer uses daily.
      Everything that follows depends on these. Do NOT skip.

INSTRUCTIONS:
    Each section has conceptual notes, code examples, and exercises.
    Sections marked with "### EXERCISE ###" require YOU to write code.
    Sections marked with "### THINK ###" are conceptual — answer in your head
    before looking at the answer (which is usually in the next code cell).
    Run: python 01_numpy_pandas_basics/exercises.py
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================================
# SECTION 1: NUMPY — THE FOUNDATION
# ============================================================================
# NumPy's ndarray is the fundamental data structure for all numerical computing
# in Python. PyTorch tensors are designed to feel like NumPy arrays.
# Key insight: NumPy operations are vectorized — they run in compiled C, not Python.

# ---------------------------------------------------------------------------
# 1.1 Array creation & attributes
# ---------------------------------------------------------------------------
print("=" * 60)
print("SECTION 1.1: Array Creation & Attributes")
print("=" * 60)

# From a Python list:
a = np.array([1, 2, 3, 4, 5])
print(f"a = {a}")
print(f"dtype: {a.dtype}  |  shape: {a.shape}  |  ndim: {a.ndim}")

# Common creation routines — understand when to use each:
zeros  = np.zeros((3, 4))        # All zeros.  Shape is a TUPLE: (rows, cols)
ones   = np.ones((2, 3))         # All ones
eye    = np.eye(4)               # Identity matrix (square)
arange = np.arange(0, 10, 2)    # Like Python's range(): start, stop, step
linsp  = np.linspace(0, 1, 5)   # 5 evenly-spaced points from 0 to 1 inclusive
rand   = np.random.randn(3, 4)  # Standard normal: mean=0, std=1. Shape (3,4)

# ### EXERCISE 01: Create arrays ###
# Create a 3x3 matrix of all zeros, then set its diagonal to 42.
# HINT: Think about how to index the diagonal...

# YOUR CODE HERE:
matrix_3x3 = np.zeros((3, 3))
# FILL: Set the diagonal of matrix_3x3 to 42 using np.fill_diagonal or slicing
matrix_3x3[range(3), range(3)] = 42
print("Exercise 01 result:\n", matrix_3x3)


# ### THINK 01: Shape logic ###
# If arr has shape (2, 3, 4), how many elements does it have?
# What is len(arr)? What does arr[0].shape return?
# ANSWER in your head, then verify:

arr_3d = np.arange(24).reshape(2, 3, 4)
print(f"\nShape (2,3,4): total elements = {arr_3d.size}")
print(f"len(arr) = {len(arr_3d)}")        # <-- THINK: why this number?
print(f"arr[0].shape = {arr_3d[0].shape}") # <-- THINK: why this shape?


# ---------------------------------------------------------------------------
# 1.2 Indexing & Slicing
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 1.2: Indexing & Slicing")
print("=" * 60)

arr = np.arange(36).reshape(6, 6)
print("Full 6x6 matrix:\n", arr)

# Basic slicing:  arr[row_start:row_end, col_start:col_end]
print("\nTop-left 3x3:\n", arr[:3, :3])

# Boolean (fancy) indexing — THIS IS CRITICAL for ML:
mask = arr > 20
print("\nElements > 20:", arr[mask])

# ### EXERCISE 02: Fancy indexing ###
# Extract every element from arr where the value is divisible by 7.
# HINT: a % b == 0 means a is divisible by b.

# YOUR CODE HERE:
div_by_7 = arr[arr % 7 == 0]
print("\nExercise 02 (divisible by 7):", div_by_7)


# ### THINK 02: Views vs Copies ###
# Does slicing create a view or a copy? When does NumPy copy data?
# This is a common source of silent bugs.

original = np.array([1, 2, 3, 4, 5])
sliced = original[1:4]     # Is this a view or copy?
sliced[0] = 999
print(f"\nOriginal after modifying slice: {original}")  # Did it change?

# EXERCISE: Write code to create a TRUE copy of the slice, modify it,
# and verify the original didn't change.
# YOUR CODE HERE:
sliced_copy = original[1:4].copy()
sliced_copy[0] = -1
print(f"Original: {original} | Copy: {sliced_copy}")


# ---------------------------------------------------------------------------
# 1.3 Broadcasting
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 1.3: Broadcasting")
print("=" * 60)
# Broadcasting is the set of rules NumPy uses to operate on arrays of
# different shapes. Many DL operations rely on it implicitly.
#
# Rule: Starting from the LAST dimension, two dimensions are compatible if:
#   1) they are equal, or
#   2) one of them is 1
# Missing dimensions are treated as 1.

# Example: Adding a vector to every row of a matrix
matrix = np.ones((3, 4))
row_vector = np.array([10, 20, 30, 40])  # shape (4,)
print("Matrix + row_vector:\n", matrix + row_vector)

# Example: Adding a column vector to every column
col_vector = np.array([[1], [2], [3]])   # shape (3, 1)  <-- NOTE the extra dim
print("\nMatrix + col_vector:\n", matrix + col_vector)

# ### THINK 03: Predict the output ###
# What is the shape of (3, 1) + (4,)?  Try to predict before running.
a = np.ones((3, 1))
b = np.arange(4)          # shape (4,)
result = a + b
print(f"\nShape of (3,1) + (4,): {result.shape}")  # Did you get it right?
print(result)


# ---------------------------------------------------------------------------
# 1.4 Aggregations & axis parameter
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 1.4: Axis Parameter")
print("=" * 60)
# The 'axis' parameter is confusing until you internalize this rule:
#   axis=0 means "operate along rows" (collapse rows => result has fewer rows)
#   axis=1 means "operate along columns" (collapse columns)
#   axis=-1 means the LAST axis
#   axis=-2 means the SECOND-TO-LAST axis

m = np.arange(12).reshape(3, 4)
print("Matrix (3x4):\n", m)
print(f"\nSum over axis=0 (collapse rows):  {m.sum(axis=0)}")  # shape (4,)
print(f"Sum over axis=1 (collapse cols):  {m.sum(axis=1)}")   # shape (3,)
print(f"Sum over axis=-1 (last axis):     {m.sum(axis=-1)}")  # same as axis=1

# ### EXERCISE 03: Axis understanding ###
# Write ONE line using np.mean to compute the channel-wise mean
# of a batch of images of shape (batch=16, channels=3, height=32, width=32).
# The result should have shape (3,).  Which axis/axes do you average over?

images = np.random.randn(16, 3, 32, 32)
# YOUR CODE HERE:
channel_mean = images.mean(axis=(0, 2, 3))
print(f"\nExercise 03: channel means shape = {channel_mean.shape}")  # should be (3,)


# ============================================================================
# SECTION 2: PANDAS — TABULAR DATA
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Pandas Fundamentals")
print("=" * 60)

# Create a sample DataFrame to work with
df = pd.DataFrame({
    "name":    ["Alice", "Bob", "Charlie", "Diana", "Eve"],
    "age":     [25, 30, 35, 28, 42],
    "salary":  [50000, 60000, 120000, 75000, 95000],
    "dept":    ["Eng", "Eng", "Sales", "HR", "Sales"],
    "yoe":     [2, 5, 10, 4, 15],   # years of experience
})
print(df)

# Basic exploration — THESE ARE YOUR FIRST STEPS ON ANY NEW DATASET:
print(f"\nShape: {df.shape}")
print(f"\nInfo:")
print(df.info())
print(f"\nDescribe (numerical columns):\n{df.describe()}")

# ### EXERCISE 04: Filtering ###
# (a) Select all rows where salary > 70000
# (b) Select names and salaries for people in the "Eng" department
# (c) What is the mean salary per department?

# YOUR CODE HERE:
high_salary = df[df["salary"] > 70000]
print(f"\n(a) Salary > 70k:\n{high_salary}")

eng_people = df.loc[df["dept"] == "Eng", ["name", "salary"]]
print(f"\n(b) Eng dept:\n{eng_people}")

mean_sal_by_dept = df.groupby("dept")["salary"].mean()
print(f"\n(c) Mean salary by dept:\n{mean_sal_by_dept}")


# ### THINK 04: .loc vs .iloc vs [] ###
# What are the differences between df["col"], df.loc[:, "col"] and df.iloc[:, 0]?
# When does each approach fail?  Try negative indexing with .iloc.
print(f"\nUsing .iloc[-1]:\n{df.iloc[-1]}")  # last row
print(f"\nUsing .loc[:, ['age', 'salary']]:\n{df.loc[:, ['age', 'salary']]}")


# ---------------------------------------------------------------------------
# 2.2 Handling missing data — REAL datasets have missing values
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SECTION 2.2: Missing Data")
print("=" * 60)

# Create a DataFrame with NaN values on purpose
df_missing = pd.DataFrame({
    "A": [1, 2, np.nan, 4],
    "B": [np.nan, 2, 3, 4],
    "C": [1, np.nan, np.nan, 4],
})
print("DataFrame with NaN:\n", df_missing)
print(f"\nIs any value NaN?\n{df_missing.isna()}")
print(f"\nHow many NaNs per column?\n{df_missing.isna().sum()}")

# Common strategies:
# 1. Drop rows with any NaN:     df.dropna()
# 2. Fill with a value:          df.fillna(0)
# 3. Fill with column mean:      df.fillna(df.mean())
# 4. Forward-fill:               df.fillna(method='ffill')

# ### EXERCISE 05: Imputation ###
# Fill each NaN in df_missing with the column's MEDIAN value.
# HINT: median() is the function.  apply() or fillna() may help.

# YOUR CODE HERE:
df_filled = df_missing.fillna(df_missing.median())
print(f"\nExercise 05 (filled with median):\n{df_filled}")


# ============================================================================
# SECTION 3: MATPLOTLIB — THE BARE ESSENTIALS
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Matplotlib Bare Essentials")
print("=" * 60)

# Generate some data
x = np.linspace(0, 4 * np.pi, 200)
y_sin = np.sin(x)
y_cos = np.cos(x)
y_noisy = y_sin + np.random.randn(200) * 0.15

# -- Subplot layout --
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Matplotlib Fundamentals", fontsize=14)

# Plot 1: Line plot
axes[0].plot(x, y_sin, label="sin(x)", color="blue", linewidth=2)
axes[0].plot(x, y_cos, label="cos(x)", color="red", linestyle="--")
axes[0].set_title("Line Plot")
axes[0].set_xlabel("x")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Scatter with noise
axes[1].scatter(x, y_noisy, s=5, alpha=0.6, label="sin(x) + noise")
axes[1].set_title("Scatter Plot")

# Plot 3: Histogram
axes[2].hist(y_noisy, bins=30, color="green", alpha=0.7, edgecolor="black")
axes[2].set_title("Histogram")
axes[2].axvline(y_noisy.mean(), color="red", linestyle="--", label=f"mean={y_noisy.mean():.2f}")
axes[2].legend()

plt.tight_layout()
plt.savefig("01_numpy_pandas_basics/basics_plot.png", dpi=100)
print("[Saved] basics_plot.png")
plt.close()


# ============================================================================
# SECTION 4: PUTTING IT ALL TOGETHER — MINI DATA PROJECT
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Mini Project — Boston-lite Dataset")
print("=" * 60)

# Generate a synthetic housing-like dataset
np.random.seed(42)
n_samples = 500

sqft = np.random.uniform(500, 4000, n_samples)          # square footage
bedrooms = np.random.randint(1, 6, n_samples)            # number of bedrooms
age = np.random.uniform(0, 100, n_samples)               # house age in years
# Price = base + sqft_effect + bedroom_effect - age_penalty + noise
price = (50000
         + 150 * sqft
         + 10000 * bedrooms
         - 500 * age
         + np.random.randn(n_samples) * 25000)

df_houses = pd.DataFrame({
    "sqft": sqft,
    "bedrooms": bedrooms,
    "age": age,
    "price": price,
})
print("Housing dataset head:\n", df_houses.head())
print("\nDataset statistics:\n", df_houses.describe())

# ### EXERCISE 06: Find correlation ###
# Compute the Pearson correlation matrix between all features.
# Which feature correlates MOST with price?  Is it what you expected?
# HINT: df.corr() method. Then use .loc to find the highest correlation with "price".

# YOUR CODE HERE:
corr_matrix = df_houses.corr()
price_corr = corr_matrix["price"].drop("price")  # exclude self-correlation
most_corr_feature = price_corr.abs().idxmax()
most_corr_value = price_corr[most_corr_feature]
print(f"\nCorrelation with price:\n{price_corr}")
print(f"Most correlated feature: {most_corr_feature} (r={most_corr_value:.3f})")


# ### EXERCISE 07: Scatter with trend ###
# Create a scatter plot showing sqft vs price.
# Color the points by the number of bedrooms.
# Add a horizontal line showing the mean price.
# Save the figure.

fig, ax = plt.subplots(figsize=(8, 5))
scatter = ax.scatter(df_houses["sqft"], df_houses["price"],
                     c=df_houses["bedrooms"], cmap="viridis",
                     alpha=0.6, edgecolors="k", linewidth=0.3)
ax.axhline(df_houses["price"].mean(), color="red", linestyle="--",
           label=f"Mean price: ${df_houses['price'].mean():,.0f}")
ax.set_xlabel("Square Footage")
ax.set_ylabel("Price ($)")
ax.set_title("House Price vs Square Footage")
plt.colorbar(scatter, label="Bedrooms")
ax.legend()
plt.tight_layout()
plt.savefig("01_numpy_pandas_basics/housing_scatter.png", dpi=100)
print("[Saved] housing_scatter.png")
plt.close()


# ============================================================================
# CONCEPT CHECKPOINT (answer these in your own words):
# ============================================================================
# 1. What's the difference between np.zeros((3,)) and np.zeros((3,1))?
# 2. When does NumPy broadcasting fail?
# 3. What does df["col"].value_counts() do? (look it up if you don't know!)
# 4. Why is `axis=0` the "row" axis but a sum over axis=0 collapses rows?
# 5. If plt.subplots(2, 3) is called, what does `axes` equal?

print("\n" + "=" * 60)
print("CHAPTER 01 COMPLETE")
print("=" * 60)
