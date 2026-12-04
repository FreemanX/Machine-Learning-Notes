"""N10 part 2: clustering setup, k-means, evaluation."""
import json

P = "N10_UnsupervisedLearning.ipynb"
nb = json.load(open(P))


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
## Clustering

Find groups: instances within a cluster similar (**homogeneity**), clusters far apart (**separation**). The two goals compete - finer clusters are always more homogeneous - so every clustering method trades them off implicitly.

Representations of a clustering: a **partition** (each instance in exactly one cluster, what k-means produces), overlapping groups, a **probabilistic** assignment (soft membership, what mixtures produce), or a **dendrogram** (nested hierarchy, what agglomerative methods produce). Inputs are either an $n \times p$ feature matrix or an $n \times n$ similarity/distance matrix.""",
)

md(
    r"""
### k-means

Given $k$, k-means alternates two steps from random initial centres:

1. **assign** each instance to its nearest centre;
2. **update** each centre to the mean of its assigned instances,

until nothing changes. The objective it descends is the within-cluster sum of *squared* Euclidean distances
$$
E = \sum_{i=1}^{n} \left\| x_i - c_{P(i)} \right\|^2,
$$
where $P(i)$ is the cluster of instance $i$ and $c_j$ its centre. (The course slide writes an unsquared distance $d(i, c(P(i)))$ - but then the mean is *not* the optimal centre. With squared distances it is, by a one-line derivation: differentiating $\sum_{i \in C}\|x_i - c\|^2$ w.r.t. $c$,
$$
\frac{\partial}{\partial c}\sum_{i \in C}\|x_i - c\|^2 = -2\sum_{i \in C}(x_i - c) = 0 \quad\Longrightarrow\quad c = \frac{1}{|C|}\sum_{i \in C} x_i,
$$
the sample mean. Each step can only decrease $E$, and there are finitely many partitions, so the algorithm converges - but only to a *local* minimum.)

Statistically, k-means is approximate maximum-likelihood estimation of $k$ means (each cluster a Gaussian blob around its mean) - made precise by the EM view in the next section.""",
)

md(
    r"""
### k-means by hand

One-dimensional data $\{1, 2, 3, 4, 10, 11, 12, 13\}$, $k = 2$, initial centres $c_1 = 1$, $c_2 = 2$ (a deliberately bad start).

**Iteration 1 - assign:** every point is closer to one of the two seeds; the split is $C_1 = \{1\}$ (distance to $c_2 = 2$ is 1, tie at $x=1$... boundary cases aside: $C_1 = \{1\}$, $C_2 = \{2,3,4,10,11,12,13\}$). **Update:** $c_1 = 1$, $c_2 = \frac{2+3+4+10+11+12+13}{7} = \frac{55}{7} \approx 7.857$.

**Iteration 2 - assign:** now $x = 2, 3, 4$ are closer to $c_1 = 1$ than to $7.857$ (e.g. $|4 - 1| = 3 < |4 - 7.857| = 3.857$): $C_1 = \{1,2,3,4\}$, $C_2 = \{10,11,12,13\}$. **Update:** $c_1 = 2.5$, $c_2 = 11.5$.

**Iteration 3:** assignments unchanged - converged. Even from a bad seed, this instance recovers the natural clusters.""",
)

code(
    """def kmeans_1d(data, centres, max_iter=10):
    centres = list(centres)
    history = []
    for _ in range(max_iter):
        clusters = [[x for x in data if abs(x - c) == min(abs(x - cc) for cc in centres)]
                    for c in centres]
        new_centres = [np.mean(cl) for cl in clusters]
        history.append((clusters, list(new_centres)))
        if new_centres == centres:
            break
        centres = new_centres
    return centres, history


data_1d = [1, 2, 3, 4, 10, 11, 12, 13]
final, history = kmeans_1d(data_1d, [1, 2])
for t, (clusters, centres) in enumerate(history, 1):
    print(f"iteration {t}: clusters = {clusters}  centres = {[round(c, 3) for c in centres]}")""",
)

md(
    r"""
### k-means from scratch (and its failure modes)""",
)

code(
    """from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances_argmin

X_km, y_km_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)


def find_clusters(X, n_clusters, rseed=2):
    rng = np.random.default_rng(rseed)
    centres = X[rng.choice(len(X), n_clusters, replace=False)]
    while True:
        labels = pairwise_distances_argmin(X, centres)
        new_centres = np.array([X[labels == j].mean(axis=0) for j in range(n_clusters)])
        if np.all(centres == new_centres):
            break
        centres = new_centres
    return centres, labels


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, rseed, title in [(axes[0], 2, "good seed"), (axes[1], 0, "bad seed: local minimum")]:
    centres, labels = find_clusters(X_km, 4, rseed=rseed)
    ax.scatter(X_km[:, 0], X_km[:, 1], c=labels, s=10, cmap="viridis")
    ax.scatter(centres[:, 0], centres[:, 1], color="red", s=100, marker="x")
    ax.set_title(title)
fig.suptitle("k-means converges, but not necessarily to the global optimum")
plt.show()""",
)

code(
    """# the course slide's rectangle example: 4 corner points, k=2
X_rect = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 1.0], [4.0, 1.0]])


def within_cluster_E(X, labels):
    return sum(
        np.sum((X[labels == j] - X[labels == j].mean(axis=0)) ** 2)
        for j in np.unique(labels)
    )


vertical = np.array([0, 1, 0, 1])  # left pair, right pair
horizontal = np.array([0, 0, 1, 1])  # top pair, bottom pair
print(f"vertical split:   E = {within_cluster_E(X_rect, vertical):.0f}")
print(f"horizontal split: E = {within_cluster_E(X_rect, horizontal):.0f}")

# k-means from an unlucky seed lands in the horizontal split and stays there
centres, labels = find_clusters(X_rect, 2, rseed=0)
print(f"kmeans(rseed=0) labels = {labels}, E = {within_cluster_E(X_rect, labels):.0f}")

plt.scatter(X_rect[:, 0], X_rect[:, 1], c=labels, s=120, cmap="coolwarm")
plt.scatter(centres[:, 0], centres[:, 1], color="red", s=200, marker="x")
plt.title("Rectangle (course slide): k-means stuck in the horizontal split (E=16)\nwhile the vertical split is better (E=1)")
plt.show()""",
)

md(
    r"""
**Practical issues** (from the course slides and lab):

* **Local minima** - mitigate with random restarts (sklearn's `n_init`, default `'auto'`) or informed seeding (**k-means++**: spread the initial centres far apart, choosing each next centre with probability proportional to its squared distance from the existing ones).
* **k must be chosen** - by the elbow/silhouette methods below.
* **Linear boundaries** - clusters separated by curved regions (two crescents) cannot be recovered; the assignment step draws perpendicular bisectors between centres.
* **Scalability** - `MiniBatchKMeans` fits on subsets per step for large $n$.""",
)

code(
    """from sklearn.cluster import KMeans

kmeans_digits = KMeans(10, n_init=10, random_state=0).fit(X_dig)
cluster_centres = kmeans_digits.cluster_centers_.reshape(10, 8, 8)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for j, ax in enumerate(axes.flat):
    ax.imshow(cluster_centres[j], cmap="gray_r")
    ax.axis("off")
fig.suptitle("k-means centres on digits are (mostly) recognizable digits - no labels used")
plt.show()""",
)

code(
    """# accuracy after matching each cluster to its majority digit (the lab's mode-matching)
from scipy import stats

labels = kmeans_digits.labels_
matched = np.zeros_like(labels)
for j in range(10):
    mask = labels == j
    matched[mask] = stats.mode(digits.target[mask], keepdims=False).mode
print(f"k-means digits accuracy after mode matching: {(matched == digits.target).mean():.3f}")

from sklearn.metrics import adjusted_rand_score

print(f"adjusted Rand index vs true labels: {adjusted_rand_score(digits.target, labels):.3f}")""",
)

md(
    r"""
### Choosing k: elbow and silhouette

**Elbow**: plot the within-cluster dispersion $E$ against $k$ and look for the "elbow" where adding clusters stops paying - often ambiguous (the course's microarray example had no clear elbow).

**Silhouette** (Rousseeuw): for each instance $i$ let $a(i)$ be its average distance to its own cluster and $b(i)$ the smallest average distance to any *other* cluster:
$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, 1].
$$
$s(i) \approx 1$: well placed (own cluster much tighter than the nearest other one); $s(i) \approx 0$: on a boundary; $s(i) < 0$: probably misassigned. The average silhouette over the whole dataset compares clusterings - including different $k$.

**By hand.** Clusters $A = \{1, 2, 3, 4\}$ and $B = \{10, 11, 12\}$ (1-D, Euclidean). For instance $1$: $a(1) = \frac{1+2+3}{3} = 2$, $b(1) = \frac{9+10+11}{3} = 10$, so $s(1) = \frac{10-2}{10} = 0.8$. For instance $4$ (the edge of $A$): $a(4) = \frac{3+2+1}{3} = 2$, $b(4) = \frac{6+7+8}{3} = 7$, so $s(4) = \frac{7-2}{7} \approx 0.714$.""",
)

code(
    """# verify the silhouette arithmetic, then use the average silhouette to choose k
from sklearn.metrics import silhouette_samples, silhouette_score

hand = np.array([1, 2, 3, 4, 10, 11, 12])
hand_labels = np.array([0, 0, 0, 0, 1, 1, 1])
s_hand = silhouette_samples(hand.reshape(-1, 1), hand_labels)
print(f"silhouettes: {np.round(s_hand, 3)}  (hand: s(1)=0.8, s(4)=0.714)")

scores = []
ks = range(2, 9)
for k in ks:
    labels = KMeans(k, n_init=10, random_state=0).fit_predict(X_km)
    scores.append(silhouette_score(X_km, labels))
plt.plot(list(ks), scores, marker="o")
plt.xlabel("k")
plt.ylabel("average silhouette")
plt.title("Blobs were generated with k=4 - the silhouette agrees")
plt.show()""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 2 appended,", len(nb["cells"]), "cells")
