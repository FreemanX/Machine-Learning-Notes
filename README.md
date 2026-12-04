# Machine Learning Notes    

## Setup

The notebooks run in a [uv](https://docs.astral.sh/uv/)-managed Python environment.

```sh
# one-time setup (installs Python 3.13 and all dependencies into .venv/)
uv sync

# start Jupyter with the project environment
uv run jupyter lab
```

Dependencies are pinned in `pyproject.toml` and `uv.lock`.
To add a package: `uv add <package>`.

### Verify notebooks run

```sh
# execute a single notebook (does not modify the file)
uv run jupyter execute N00_PythonBasics.ipynb

# execute all notebooks
uv run jupyter execute N*.ipynb
```

## Notebook 00 Python Basics
- NumPy
  - NumPy array manipulation
  - NumPy calculation (linalg, matmul, etc.)
- Matplotlib
  - Simple plot
  - Plot styles
  - Subplots
  - 3D plot

## Notebook 01 Regression
- Linear Model
- LASSO and Ridge

## Notebook 02 Feature
- Feature exploration and visualization

## Notebook 03 Bias and Variance
- Bias and variance decomposition

## Notebook 04 Maximum Likelihood Estimation
- MLE on Normal Distribution
- Compare biased and unbiased estimators

## Notebook 05 Optimization Methods
- Gradient decent
- Newton's method

## Notebook 06 Classification     
- Perceptron
- Logistic Regression
- Softmax Regression

## Notebook 07 Nonparametric Modeling
- kNN
- Decision Tree
- The curse of dimensionality

## Notebook 08 Ensemble Learning 
- Bootstrap Aggregation (Bagging)
- Random Forest Regression
- Adaptive Boosting (AdaBoost)
- Gradient Boost

## Notebook 09 Neural Learning
- Neuron model and Boolean functions (perceptron, batch rule, XOR failure)
- Differentiable sigmoid neuron, gradient descent, backpropagation derivation
- Multi-layer numpy network, MNIST


## Notebook 10 Unsupervised Learning
- PCA
- k-Means
- EM and Gaussian mixtures
- Hierarchical clustering
- Cluster evaluation (silhouette, elbow)

## Notebook 11 PyTorch