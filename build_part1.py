"""N09 part 1: neuron model, Boolean functions, batch perceptron, XOR."""
import json

P = "N09_NeuralLearning.ipynb"
nb = json.load(open(P))
nb["cells"] = [c for c in nb["cells"] if not (c["cell_type"] == "code" and not "".join(c["source"]).strip())]


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    src = src.replace("DQ", '"""')
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
This notebook bridges the gap between the single linear units of [N06](N06_Classification.ipynb) (perceptron, logistic regression) and the PyTorch models of [N11](N11_PyTorch.ipynb). We build networks in plain numpy: first the perceptron as a neuron, then a *differentiable* neuron trained by gradient descent (recycling the machinery of [N05](N05_OptimizationMethods.ipynb)), and finally multi-layer networks with the full backpropagation derivation.

Conventions. In N06 the perceptron used labels $y \in \{-1, +1\}$ and the step function $\text{sign}$. Here we follow the course lab and use $y \in \{0, 1\}$ with the threshold activation
$$
\hat y = \mathbf{1}\{h \ge 0\}, \qquad h = \sum_{j=1}^{p} w_j x_j + w_0 = w^T x,
$$
where $w_0$ is the bias (equivalently: append a constant feature and fold the bias into $w$). Same machine, different labels - the two conventions are interchanged by $y_{\pm 1} = 2y_{01} - 1$.""",
)

code(
    """import numpy as np
from matplotlib import pyplot as plt

xx_neg = np.linspace(-1, 0, 50)
xx_pos = np.linspace(0, 1, 50)
plt.plot(xx_neg, np.zeros_like(xx_neg), color="black")
plt.plot(xx_pos, np.ones_like(xx_pos), color="black")
plt.scatter(0, 0, s=80, color="black")
plt.scatter(0, 1, s=80, facecolors="none", edgecolors="black")
plt.title("y = 1{h >= 0}: the threshold activation")
plt.show()""",
)

md(
    r"""
### Boolean functions as a linear classifier

The classic sanity checks: can a single neuron represent OR and AND? Using inputs $x_1, x_2 \in \{0, 1\}$ and a bias feature of $-1$ (so $h = -w_0 + w_1 x_1 + w_2 x_2$ with the notation above adapted: $h = w^T x$ with $x = (x_1, x_2, -1)$):

**OR** with weights $w = (0.02,\ 0.03,\ 0.03)$:

| $x_1$ | $x_2$ | $h = 0.02x_1 + 0.03x_2 - 0.03$ | $\mathbf{1}\{h \ge 0\}$ | OR |
|---|---|---|---|---|
| 0 | 0 | $-0.02$ | 0 | 0 |
| 0 | 1 | $0.01$  | 1 | 1 |
| 1 | 0 | $0.01$  | 1 | 1 |
| 1 | 1 | $0.04$  | 1 | 1 |

**AND** with weights $w = (0.05,\ 0.03,\ 0.03)$:

| $x_1$ | $x_2$ | $h = 0.05x_1 + 0.03x_2 - 0.03$ | $\mathbf{1}\{h \ge 0\}$ | AND |
|---|---|---|---|---|
| 0 | 0 | $-0.05$ | 0 | 0 |
| 0 | 1 | $-0.02$ | 0 | 0 |
| 1 | 0 | $-0.02$ | 0 | 0 |
| 1 | 1 | $0.01$  | 1 | 1 |

Both are linearly separable, so weights exist; these particular ones come from the course lab.""",
)

code(
    """def threshold_activation(h):
    return np.where(h >= 0, 1, 0)


X_bool = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
bias_col = np.full((4, 1), -1.0)
X_aug = np.hstack([X_bool, bias_col])  # bias folded in as a third feature

for name, target, w in [
    ("OR", np.array([0, 1, 1, 1]), np.array([0.02, 0.03, 0.03])),
    ("AND", np.array([0, 0, 0, 1]), np.array([0.05, 0.03, 0.03])),
]:
    h = X_aug @ w
    pred = threshold_activation(h)
    print(f"{name}:  h = {np.round(h, 2)}  predictions = {pred}  target = {target}  "
          f"correct = {(pred == target).all()}")""",
)

md(
    r"""
### The batch perceptron rule

N06 trained the perceptron *incrementally*: on each misclassified instance, $w \leftarrow w + \eta\, y\, x$ (with $\pm 1$ labels). In the 0/1 convention the same idea becomes the **batch update** - compute all predictions first, then move the weights once:

$$
w \leftarrow w - \eta\, X^T(\hat y - y).
$$

Each misclassified instance contributes to the correction: if $\hat y_i = 1$ but $y_i = 0$, the term $-(\hat y_i - y_i)x_i = +x_i$ pushes the activation *down* for that instance; if $\hat y_i = 0$ but $y_i = 1$, it pushes *up*. Correctly classified instances contribute nothing. This is the same mistake-driven rule as N06's, just applied to the whole batch at once (and it is *not* gradient descent - the threshold activation has no useful gradient, which is the motivation for the sigmoid in the next section).""",
)

code(
    """def train_perceptron(X, y, eta=0.25, max_iter=100):
    DQBatch perceptron: w <- w - eta X^T(y_hat - y), until no mistakes.DQ
    w = np.zeros(X.shape[1])
    errors = []
    for _ in range(max_iter):
        pred = threshold_activation(X @ w)
        n_err = (pred != y).sum()
        errors.append(n_err)
        if n_err == 0:
            break
        w = w - eta * X.T @ (pred - y)
    return w, errors


for name, target in [("OR", np.array([0, 1, 1, 1])), ("AND", np.array([0, 0, 0, 1]))]:
    w, errors = train_perceptron(X_aug, target)
    print(f"{name}: converged after {len(errors)} iterations, w = {np.round(w, 3)}, "
          f"final predictions = {threshold_activation(X_aug @ w)}")""",
)

code(
    """# XOR: the classic failure - a single linear unit can never separate it
y_xor = np.array([0, 1, 1, 0])
w, errors = train_perceptron(X_aug, y_xor, max_iter=60)

plt.plot(errors, marker="o")
plt.xlabel("iteration")
plt.ylabel("number of misclassified instances")
plt.title("XOR never converges: 2 of 4 instances are always wrong")
plt.show()""",
)

md(
    r"""
Geometrically: the four XOR points $(0,0), (1,1)$ vs $(0,1), (1,0)$ form two diagonals of the unit square, and **no single line can separate opposite corners** - exactly the XOR example from [N06](N06_Classification.ipynb). This is not a training failure; the function is simply not representable by a linear classifier. The fix (two sections down) is to stack units into layers.

**Aside - the dual perceptron.** The incremental rule only ever updates by multiples of training points, so after training the weight vector can always be written $w = \sum_i \alpha_i y_i x_i$: the *dual* representation. Predictions then depend on the data only through inner products $x^T x_i$ - the observation that leads to kernel methods (see the course's kernel-methods lecture, and the distance-based view of [N07](N07_NonparametricModel.ipynb)).""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 1 appended,", len(nb["cells"]), "cells")
