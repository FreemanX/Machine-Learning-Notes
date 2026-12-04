"""N10 part 1: PCA."""
import json

P = "N10_UnsupervisedLearning.ipynb"
nb = json.load(open(P))
nb["cells"] = [c for c in nb["cells"] if not (c["cell_type"] == "code" and not "".join(c["source"]).strip())]


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
In supervised learning (N01-N09) every training instance comes with a label. **Unsupervised learning** drops the labels: the data is just $\{x_1, \dots, x_n\}$, and the task is to discover structure - clusters, low-dimensional structure, or a generative model. It matters because most data in the wild is unlabelled: labelling is slow, expensive and error-prone.

Two classic problems, both covered in this notebook:

* **Dimensionality reduction** - find fewer new features that preserve most of the information (PCA);
* **Clustering** - find groups of similar instances (k-means, EM/mixtures, hierarchical clustering).""",
)

md(
    r"""
## Principal Component Analysis

Each feature is a dimension; related features are redundant. **PCA** builds $k$ new features as linear combinations of the original $p$, chosen to preserve as much variance as possible (with $k \ll p$, e.g. 2914-pixel face images summarized by 150 components in the classic eigenfaces result).

**Why variance?** With zero-centred data, the variance along a direction is the mean squared distance the projections spread over - the "signal" carried by that direction. Discarding a low-variance direction discards little.

**The algorithm** (as in the course slides):

1. put the data in an $n \times p$ matrix $X$ and centre each column (subtract its mean);
2. form the covariance matrix $C = \frac{1}{n}X^T X$;
3. eigendecompose $C = V S V^{-1}$ with $S$ diagonal;
4. sort the eigenvalues in decreasing order (they are the variances along the eigenvectors);
5. keep the top $k$ eigenvectors ("principal components"), discard the rest.

**Why eigenvectors?** We derive it. A candidate new feature is a unit vector $u$; the projected data is $Xu$ with variance $u^T C u$ (using the centred $C$). So the first principal component solves
$$
\max_{u}\; u^T C u \quad \text{subject to} \quad u^T u = 1.
$$
Introduce a Lagrange multiplier $\lambda$ for the constraint and set derivatives to zero:
$$
\nabla_u \left[ u^T C u - \lambda(u^T u - 1) \right] = 2Cu - 2\lambda u = 0 \quad\Longrightarrow\quad Cu = \lambda u.
$$
$u$ must be an **eigenvector** of $C$ - and the objective value is $u^TCu = \lambda$, so we take the eigenvector with the *largest* eigenvalue. Restricting the second component to be orthogonal to the first (uncorrelated features) repeats the argument on the remaining subspace, giving the eigenvectors in decreasing eigenvalue order.

A second view: projecting onto the top-$k$ eigenvectors minimizes the **reconstruction error** - with $\hat x_i$ the projection of $x_i$ onto a $k$-dimensional subspace,
$$
\sum_i \|x_i - \hat x_i\|^2 = \sum_{j > k} \lambda_j,
$$
the variance you threw away. Maximizing retained variance and minimizing lost reconstruction error are the same thing.

(Cost note: the eigendecomposition is cubic in the number of features, which is why PCA on very wide data is expensive; random projections are a cheap alternative that preserves distances.)""",
)

md(
    r"""
### PCA by hand

Four zero-centred points in the plane: $X = \{(2,0),\ (1,1),\ (-1,-1),\ (-2,0)\}$ (column means are $(0, 0)$). The covariance entries:
$$
C_{xx} = \tfrac{1}{4}(4+1+1+4) = 2.5, \qquad C_{xy} = \tfrac{1}{4}(0+1+1+0) = 0.5, \qquad C_{yy} = \tfrac{1}{4}(0+1+1+0) = 0.5,
$$
$$
C = \begin{pmatrix} 2.5 & 0.5 \\ 0.5 & 0.5 \end{pmatrix}.
$$
Characteristic polynomial: $\det(C - \lambda I) = (2.5-\lambda)(0.5-\lambda) - 0.25 = \lambda^2 - 3\lambda + 1$, so
$$
\lambda_{1,2} = \frac{3 \pm \sqrt{9-4}}{2} = \frac{3 \pm \sqrt 5}{2}, \qquad \lambda_1 \approx 2.618, \quad \lambda_2 \approx 0.382
$$
(the golden ratio pair, $\lambda_1 = \varphi^2$, $\lambda_2 = \varphi^{-2}$). The first component carries a fraction
$$
\frac{\lambda_1}{\lambda_1 + \lambda_2} = \frac{2.618}{3} \approx 0.873
$$
of the total variance - we can drop the second dimension and keep 87%.""",
)

code(
    """import numpy as np
from matplotlib import pyplot as plt

X_hand = np.array([[2.0, 0.0], [1.0, 1.0], [-1.0, -1.0], [-2.0, 0.0]])
C_hand = X_hand.T @ X_hand / len(X_hand)
print(f"covariance matrix:\\n{C_hand}")

eigvals, eigvecs = np.linalg.eigh(C_hand)  # ascending order
eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]
print(f"eigenvalues: {np.round(eigvals, 3)}  (hand: 2.618, 0.382)")
print(f"explained variance ratio: {eigvals / eigvals.sum()}")
print(f"first principal component: {np.round(eigvecs[:, 0], 3)}")""",
)

code(
    """from sklearn.decomposition import PCA

pca_hand = PCA(2).fit(X_hand)
print(f"sklearn explained variance ratio: {np.round(pca_hand.explained_variance_ratio_, 3)}")
print(f"sklearn components:\\n{np.round(pca_hand.components_, 3)}")""",
)

code(
    """# the lab's 2-D toy: correlated Gaussian data with the principal axes drawn
rng = np.random.default_rng(1)
A = rng.random((2, 2)) / 2 - 0.5  # a random mixing matrix
X_2d = (A @ rng.standard_normal((2, 200))).T
X_2d = X_2d - X_2d.mean(axis=0)

pca_2d = PCA(2).fit(X_2d)

plt.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.4, s=10)
for length, vector in zip(pca_2d.explained_variance_, pca_2d.components_):
    axis = 3 * np.sqrt(length) * vector  # scale components by 3 std devs
    plt.annotate("", pca_2d.mean_ + axis, pca_2d.mean_ - axis,
                 arrowprops=dict(arrowstyle="<->", color="red", linewidth=2))
plt.axis("equal")
plt.title("Principal components: the orthogonal directions of maximal variance")
plt.show()""",
)

md(
    r"""
### Dimensionality reduction and reconstruction

Projecting onto the top $k$ components maps $p$ features to $k$; `inverse_transform` maps back to $p$ dimensions (the projection $\hat x_i$). On the 8x8 sklearn digits (1797 samples, 64 features), keeping 2 components shows the classes forming groups; keeping more reconstructs progressively sharper digits - the discarded eigenvalues are exactly the reconstruction error.""",
)

code(
    """from sklearn.datasets import load_digits

digits = load_digits()
X_dig = digits.data  # (1797, 64)
print(f"digits data: {X_dig.shape}")

pca_dig = PCA(2).fit(X_dig)
X_proj = pca_dig.transform(X_dig)
plt.scatter(X_proj[:, 0], X_proj[:, 1], c=digits.target, cmap="Spectral", s=6)
plt.colorbar()
plt.xlabel("first component")
plt.ylabel("second component")
plt.title("64-dimensional digits projected to 2 dimensions: structure survives")
plt.show()""",
)

code(
    """# how many components to keep? cumulative explained variance
pca_full = PCA().fit(X_dig)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)

plt.plot(np.arange(1, 65), cumvar, marker=".")
for target in [0.75, 0.9]:
    k = np.searchsorted(cumvar, target) + 1
    plt.axhline(target, color="grey", linewidth=0.5)
    plt.annotate(f"{k} comps", (k, target), xytext=(k + 4, target - 0.12),
                 arrowprops=dict(arrowstyle="->"))
plt.xlabel("number of components")
plt.ylabel("cumulative explained variance")
plt.title("Digits: ~10 components carry 75% of the variance, ~20 carry 90%")
plt.show()""",
)

code(
    """# noise filtering: project noisy data to few components, reconstruct
rng = np.random.default_rng(42)
noisy = X_dig + rng.normal(0, 4, X_dig.shape)

pca_50 = PCA(0.5).fit(noisy)  # keep the fewest components explaining 50% of variance
print(f"PCA(0.5) keeps {pca_50.n_components_} of 64 components")
filtered = pca_50.inverse_transform(pca_50.transform(noisy))

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
axes[0].imshow(X_dig[0].reshape(8, 8), cmap="gray")
axes[0].set_title("original")
axes[1].imshow(noisy[0].reshape(8, 8), cmap="gray")
axes[1].set_title("noisy")
axes[2].imshow(filtered[0].reshape(8, 8), cmap="gray")
axes[2].set_title("PCA-filtered")
for ax in axes:
    ax.axis("off")
plt.show()""",
)

md(
    r"""
### Eigen-digits on MNIST

The lab demonstrated *eigenfaces* (faces summarized by 150 principal components). We do the same with the MNIST images of [N06](N06_Classification.ipynb)/[N09](N09_NeuralLearning.ipynb): each 28x28 image is one 784-dimensional point, and every principal component is itself a 784-pixel image.""",
)

code(
    """from torchvision.datasets import MNIST

trainset = MNIST(root="./data", train=True, download=True)
rng = np.random.default_rng(0)
idx = rng.choice(len(trainset), size=5000, replace=False)
X_mnist = trainset.data.numpy()[idx].reshape(-1, 784) / 255.0

pca_mnist = PCA(150).fit(X_mnist)
cumvar = np.cumsum(pca_mnist.explained_variance_ratio_)
print(f"150 components explain {cumvar[-1]:.1%} of MNIST variance")

fig, axes = plt.subplots(2, 8, figsize=(12, 3.2))
for j, ax in enumerate(axes.flat):
    ax.imshow(pca_mnist.components_[j].reshape(28, 28), cmap="RdBu_r")
    ax.set_title(f"PC {j + 1}", fontsize=8)
    ax.axis("off")
fig.suptitle("The first 16 eigen-digits: global stroke/loop patterns come first")
plt.tight_layout()
plt.show()""",
)

md(
    r"""
### Real data: life expectancy

Back to `life_expectancy.csv` from [N02](N02_FeatureExploration.ipynb): 10 numeric features. After standardization (features live on different scales - distance/variance comparisons need that, as in [N07](N07_NonparametricModel.ipynb)), how much structure do the first two components carry?""",
)

code(
    """import pandas as pd
from sklearn.preprocessing import StandardScaler

life = pd.read_csv("data/life_expectancy.csv")
features = life.select_dtypes(include=[np.number])
X_life = StandardScaler().fit_transform(features)

pca_life = PCA().fit(X_life)
cumvar = np.cumsum(pca_life.explained_variance_ratio_)
print(f"first 2 components explain {cumvar[1]:.1%} of standardized variance")
print(f"first 4 explain {cumvar[3]:.1%}")

Z = PCA(2).fit_transform(X_life)
plt.scatter(Z[:, 0], Z[:, 1], s=8, alpha=0.6)
plt.xlabel("first component")
plt.ylabel("second component")
plt.title("Life expectancy data: 10 standardized features projected to 2")
plt.show()""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 1 appended,", len(nb["cells"]), "cells")
