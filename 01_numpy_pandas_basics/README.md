# Chapter 01 — NumPy, Pandas & Matplotlib Fundamentals

The foundation chapter. Master the bread-and-butter tools every ML engineer uses
daily. Everything that follows depends on these.

## Sections

### 1. NumPy — The Foundation
- **1.1 Array creation & attributes** — `np.array`, `zeros`, `ones`, `eye`,
  `arange`, `linspace`, `randn`. Exercise: create a 3×3 zeros matrix and set
  its diagonal to 42. THINK: shape logic for a `(2,3,4)` tensor.
- **1.2 Indexing & slicing** — basic slicing, boolean/fancy indexing. Exercise:
  extract all elements divisible by 7. THINK: views vs copies (silent bugs).
- **1.3 Broadcasting** — the compatibility rules; adding row vs column vectors.
  THINK: predict the shape of `(3,1) + (4,)`.
- **1.4 Aggregations & `axis`** — internalizing axis=0 collapses rows, axis=1
  collapses columns, axis=-1 is the last axis. Exercise: channel-wise mean of a
  `(16, 3, 32, 32)` image batch → shape `(3,)`.

### 2. Pandas — Tabular Data
- Creating DataFrames, `.info()`, `.describe()`. Exercise: filtering, `.loc`,
  `groupby` for mean salary per department. THINK: `.loc` vs `.iloc` vs `[]`.
- **2.2 Missing data** — `isna`, `dropna`, `fillna`. Exercise: impute NaN with
  column median.

### 3. Matplotlib — The Bare Essentials
- Line plots, scatter plots, histograms in a subplot grid. Saves
  `basics_plot.png`.

### 4. Mini Project — Housing Dataset
- Synthetic housing data. Exercise: correlation matrix, find the feature most
  correlated with price. Exercise: scatter colored by bedrooms with a mean line.
  Saves `housing_scatter.png`.

## Key takeaways
- Arrays, broadcasting (the rules), and the `axis` parameter are the three
  things you must internalize before PyTorch.
- `.copy()` matters when slicing — slices are views by default.
- `groupby` + `.agg` is the everyday Pandas pattern.

## Outputs
- `basics_plot.png` — line, scatter, histogram subplots
- `housing_scatter.png` — sqft vs price colored by bedrooms