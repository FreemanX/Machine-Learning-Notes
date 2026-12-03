"""Append cells to N07. Usage: python build_n07_part1.py"""
import json

P = "N07_NonparametricModel.ipynb"


def load():
    return json.load(open(P))


def save(nb):
    json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
    with open(P, "a") as f:
        f.write("\n")


def md(src, nb):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src, nb):
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src.splitlines(keepends=True),
        }
    )


nb = load()
# drop the empty placeholder code cell
nb["cells"] = [c for c in nb["cells"] if not (c["cell_type"] == "code" and not "".join(c["source"]).strip())]

md(
    r"""
Given a dataset $D=\{(x_1,y_1),...,(x_n,y_n)\}$ where $x_i \in \mathbb{R}^p$, kNN first defines, for a query point $x$, the set $N_k(x)$ of the $k$ training points closest to $x$ under some distance metric $d$.

The most common choice is the Euclidean distance, a special case of the *Minkowski* distance:
$$
d_r(x, x') = \left(\sum_{j=1}^{p} |x_j - x'_j|^r\right)^{1/r}, \qquad r \ge 1
$$
where $r=1$ gives the Manhattan distance and $r=2$ the Euclidean distance.

The kNN prediction is then:

* **Regression**: the average of the neighbours' targets
$$
\hat{y}(x) = \frac{1}{k}\sum_{i \in N_k(x)} y_i
$$

* **Classification**: the majority vote of the neighbours' labels
$$
\hat{y}(x) = \arg\max_{c} \sum_{i \in N_k(x)} \mathbf{1}\{y_i = c\}
$$

kNN is an *instance-based* (or *lazy*) learner: there is no training phase and no parameters to fit - the "model" *is* the training data. All the work happens at prediction time, when distances from the query to all $n$ training points must be computed.""",
    nb,
)

md(
    r"""
### A worked example

Classify the query point $x = (3, 3)$ using the 6-point training set below.

| $i$ | $x_{i1}$ | $x_{i2}$ | class |
|-----|----------|----------|-------|
| 1   | 1.0      | 1.0      | A     |
| 2   | 1.5      | 2.0      | A     |
| 3   | 3.0      | 2.5      | A     |
| 4   | 4.0      | 4.0      | B     |
| 5   | 5.0      | 5.0      | B     |
| 6   | 4.5      | 3.5      | B     |

Euclidean distances from $x=(3,3)$:

$$
\begin{align*}
d(x,x_1) &= \sqrt{(3-1)^2+(3-1)^2} = \sqrt{8}   &&\approx 2.83 \quad \text{(A)}\\
d(x,x_2) &= \sqrt{(3-1.5)^2+(3-2)^2} = \sqrt{3.25} &&\approx 1.80 \quad \text{(A)}\\
d(x,x_3) &= \sqrt{(3-3)^2+(3-2.5)^2} = \sqrt{0.25} &&\approx 0.50 \quad \text{(A)}\\
d(x,x_4) &= \sqrt{(3-4)^2+(3-4)^2} = \sqrt{2}   &&\approx 1.41 \quad \text{(B)}\\
d(x,x_5) &= \sqrt{(3-5)^2+(3-5)^2} = \sqrt{8}   &&\approx 2.83 \quad \text{(B)}\\
d(x,x_6) &= \sqrt{(3-4.5)^2+(3-3.5)^2} = \sqrt{2.5} &&\approx 1.58 \quad \text{(B)}
\end{align*}
$$

Sorted: $x_3$ (0.50, A), $x_4$ (1.41, B), $x_6$ (1.58, B), $x_2$ (1.80, A), $x_1$ (2.83, A), $x_5$ (2.83, B).

* **1-NN**: the single nearest neighbour is $x_3$ (class A) $\Rightarrow$ predict **A**
* **3-NN**: the three nearest are $x_3, x_4, x_6$ with votes A, B, B $\Rightarrow$ predict **B**

Note how the prediction flips with $k$ - the choice of $k$ matters.""",
    nb,
)

code(
    """import numpy as np

X_train = np.array([[1.0, 1.0], [1.5, 2.0], [3.0, 2.5], [4.0, 4.0], [5.0, 5.0], [4.5, 3.5]])
y_train = np.array(["A", "A", "A", "B", "B", "B"])
query = np.array([3.0, 3.0])

dists = np.sqrt(np.sum((X_train - query) ** 2, axis=1))
order = np.argsort(dists)
for i in order:
    print(f"x_{i + 1}  d = {dists[i]:.2f}  class = {y_train[i]}")

for k in (1, 3):
    neighbours = y_train[order[:k]]
    values, counts = np.unique(neighbours, return_counts=True)
    print(f"{k}-NN prediction: {values[np.argmax(counts)]}")""",
    nb,
)

md(
    r"""
### kNN and the bias-variance trade-off

The kNN regressor estimates the conditional expectation $\mathbb{E}[y \mid x]$ by averaging the $y_i$ of points in a *local neighbourhood* of $x$. The size of that neighbourhood is controlled by $k$:

* $k=1$: every training point is its own neighbour, so the training error is 0. The estimate tracks the data exactly - **low bias, high variance** (in the limit, the model is a Voronoi tessellation of the training points).
* $k=n$: every query uses *all* the data, so the prediction is the global mean everywhere - **high bias, zero variance**.

This is exactly the flexibility dial of [notebook N03](N03_BiasVariance.ipynb): $k$ plays the role that polynomial degree played there. Small $k$ = flexible model; large $k$ = rigid model.

Asymptotically, kNN is *consistent* (converges to the true $\mathbb{E}[y|x]$) if
$$
n \to \infty, \qquad k \to \infty, \qquad k/n \to 0,
$$
i.e. the neighbourhood must shrink (so it is local enough) but still contain a growing number of points (so the average is stable).""",
    nb,
)

md(
    r"""### kNN classification from scratch""",
    nb,
)

code(
    """import matplotlib.pyplot as plt


def knn_predict(X_train, y_train, X_query, k):
    \"\"\"Predict labels for each row of X_query by kNN majority vote.\"\"\"
    # pairwise distances (m queries x n training points)
    dists = np.sqrt(
        ((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(axis=2)
    )
    preds = np.empty(X_query.shape[0], dtype=y_train.dtype)
    for i in range(X_query.shape[0]):
        neighbours = y_train[np.argsort(dists[i])[:k]]
        values, counts = np.unique(neighbours, return_counts=True)
        preds[i] = values[np.argmax(counts)]
    return preds


# a toy 2D two-class dataset
rng = np.random.default_rng(42)
Xa = rng.normal(loc=[1, 1], scale=0.7, size=(30, 2))
Xb = rng.normal(loc=[3, 3], scale=0.7, size=(30, 2))
X = np.vstack([Xa, Xb])
y = np.array(["A"] * 30 + ["B"] * 30)

# decision regions for several values of k
grid = np.stack(np.meshgrid(np.linspace(-2, 6, 200), np.linspace(-2, 6, 200)), axis=-1).reshape(-1, 2)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True, sharey=True)
for ax, k in zip(axes, [1, 5, 25]):
    region = knn_predict(X, y, grid, k).reshape(200, 200)
    ax.contourf(np.linspace(-2, 6, 200), np.linspace(-2, 6, 200),
                (region == "B").astype(float), alpha=0.2, cmap="coolwarm")
    ax.scatter(Xa[:, 0], Xa[:, 1], color="blue", s=12)
    ax.scatter(Xb[:, 0], Xb[:, 1], color="red", s=12)
    ax.set_title(f"k = {k}")
fig.suptitle("kNN decision regions: small k overfits, large k oversmooths")
plt.show()""",
    nb,
)

md(
    r"""
### kNN regression

For a numeric target, kNN predicts the average of the $k$ nearest targets - a *local constant* fit. Below we reuse the 1D test function from N03 and sweep $k$.""",
    nb,
)

code(
    """def f(x):
    return 0.00002 * x**3 + 0.2 * np.cos(x**1.2)


def f_sampler(f, n=30, sigma=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(low=1, high=10, size=n)
    y = f(x) + sigma * rng.normal(0, 1, size=n)
    return x, y


def knn_regress(x_train, y_train, x_query, k):
    dists = np.abs(x_train[:, None] - x_query[None, :])  # 1D distance
    idx = np.argsort(dists, axis=0)[:k]  # k nearest per query
    return y_train[idx].mean(axis=0)


x_train, y_train = f_sampler(f, n=30, seed=1)
xx = np.linspace(1, 10, 400)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, k in zip(axes, [1, 5, 25]):
    ax.plot(xx, f(xx), color="red", linewidth=2, label="truth")
    ax.scatter(x_train, y_train, color="black", s=15, zorder=3)
    ax.plot(xx, knn_regress(x_train, y_train, xx, k), color="orange", linewidth=2, label=f"kNN, k={k}")
    ax.set_ylim(-0.8, 0.8)
    ax.set_title(f"k = {k}")
axes[0].legend()
fig.suptitle("kNN regression: k=1 interpolates the noise, k=25 oversmooths")
plt.show()""",
    nb,
)

md(
    r"""
### kNN with `sklearn`

Practical notes:

* Distances are **scale-sensitive**: a feature measured in thousands dominates one measured in units. Always standardize features first.
* For binary classification, an **odd $k$** avoids tied votes.
* Choose $k$ by **cross-validation**, exactly like $C$ in [N06](N06_Classification.ipynb).
* Cost: no training, but each prediction costs $O(np)$ - the data must be kept in memory.

We use the Titanic dataset (also used below for decision trees): the goal is to predict `Survived` from the passenger attributes.""",
    nb,
)

code(
    """import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

titanic = pd.read_csv("data/titanic.csv")
df = titanic.drop(columns=["PassengerId", "Name", "Ticket", "Cabin", "Embarked"])
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = df.dropna()
print(f"{df.shape[0]} complete cases out of {titanic.shape[0]}")

X = df.drop(columns="Survived")
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)

# standardize using training statistics only (see the scaler-leakage note in N01)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

grid = GridSearchCV(
    KNeighborsClassifier(),
    param_grid={"n_neighbors": np.arange(1, 26, 2)},
    cv=10,
)
grid.fit(X_train_s, y_train)
print(f"best k = {grid.best_params_['n_neighbors']}, CV accuracy = {grid.best_score_:.3f}")
print(f"test accuracy = {grid.score(X_test_s, y_test):.3f}")""",
    nb,
)

code(
    """k_range = np.arange(1, 26, 2)
cv_scores = grid.cv_results_["mean_test_score"]
plt.plot(k_range, cv_scores, marker="o")
plt.axvline(grid.best_params_["n_neighbors"], color="red", linestyle="--")
plt.xlabel("k")
plt.ylabel("10-fold CV accuracy")
plt.title("Choosing k by cross-validation")
plt.show()""",
    nb,
)

md(
    r"""
### Remarks

* **No assumptions** on $f$: kNN is the canonical nonparametric method - but that also means it cannot "extrapolate" structure beyond the data (a query far from all training points is predicted by whatever happens to be closest).
* **The curse of dimensionality** hits kNN hardest: in high dimensions "nearest" stops being meaningful. This is the subject of the last section of this notebook.
* kNN is a **stable** learner (small data perturbations rarely change its predictions), which - as we will see in [N08](N08_EnsembleLearning.ipynb) - is exactly why bagging does *not* help it.""",
    nb,
)

save(nb)
print("part 1 appended,", len(nb["cells"]), "cells")
