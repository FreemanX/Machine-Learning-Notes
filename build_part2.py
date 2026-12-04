"""N08 part 2: bootstrap, bagging, random forests."""
import json

P = "N08_EnsembleLearning.ipynb"
nb = json.load(open(P))


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
## Bagging

**Bootstrap** sampling: draw $n$ instances from a dataset of size $n$ *with replacement*. The resulting sample almost surely contains duplicates, and leaves others out. The probability that a given instance is *not* picked in $n$ draws is
$$
\left(1 - \frac{1}{n}\right)^n \;\xrightarrow{\;n \to \infty\;}\; e^{-1} \approx 0.368,
$$
using the limit definition $(1 + x/n)^n \to e^x$ with $x = -1$. So roughly **36.8%** of the dataset is missing from each bootstrap sample, and each bootstrap replicate looks "fresh" to the learner.

(The same arithmetic underlies the **0.632 error estimator** from statistics: a bootstrap-based error estimate weights the test-on-missing error and train error as $0.632 \cdot \text{err}_{test} + 0.368 \cdot \text{err}_{train}$. In ML, cross-validation is preferred for error estimation - the bootstrap's value here is *diversity*.)

**Worked example.** For $n = 5$: $\left(\frac{4}{5}\right)^5 = 0.32768$. For $n = 30$: $\left(\frac{29}{30}\right)^{30} \approx 0.361$. Already close to the limit $e^{-1} = 0.3679$.

**Bagging** (bootstrap aggregating) runs the learner on $T$ bootstrap samples and combines by vote/average:

$$
\begin{aligned}
&\textbf{Algorithm Bagging}(D, T, A)\\
&\textbf{Input: dataset } D,\ \text{ensemble size } T,\ \text{learning algorithm } A\\
&\textbf{Output: ensemble of models, combined by voting or averaging}\\
&1.\ \text{for } t = 1 \text{ to } T \text{ do}\\
&2.\ \quad \text{bootstrap sample } D_t \text{ from } D \text{ (} |D_t| = |D| \text{, with replacement)}\\
&3.\ \quad \text{run } A \text{ on } D_t \text{ to produce model } M_t\\
&4.\ \text{return } \{M_1, \dots, M_T\}
\end{aligned}
$$

Why it works: the $M_t$ are trained on *different* random datasets, so their errors are partly independent - averaging cancels the fluctuating part. **Variance drops** (by roughly a factor $T$ for fully independent models), **bias stays the same**. That is why bagging helps *unstable* learners (trees) and does nothing for stable ones (kNN). The price: a bagged tree is a *forest* - the single interpretable tree of [N07](N07_NonparametricModel.ipynb) is gone.""",
)

code(
    """# verify: fraction of unique instances per bootstrap sample ~ 0.632
rng = np.random.default_rng(42)
n = 30
fractions = []
for _ in range(2000):
    sample = rng.integers(0, n, size=n)  # n draws with replacement
    fractions.append(len(np.unique(sample)) / n)

print(f"n = {n}: theoretical unique fraction = {1 - (1 - 1 / n) ** n:.4f}")
print(f"empirical mean over 2000 bootstrap samples = {np.mean(fractions):.4f}")""",
)

code(
    """# the handout's bagging experiment (p.33):
# n=30 train, 5 features, Pr(Y=1|x1<=0.5)=0.2 vs 0.8, test n=2000, 200 bootstrap samples
from sklearn.tree import DecisionTreeClassifier

rng = np.random.default_rng(9417)


def simulate(n):
    X = rng.uniform(size=(n, 5))
    p1 = np.where(X[:, 0] <= 0.5, 0.2, 0.8)
    y = rng.random(n) < p1
    return X, y


X_train, y_train = simulate(30)
X_test, y_test = simulate(2000)

T = 200
n_boot = len(X_train)
trees, kept = [], []
for t in range(T):
    idx = rng.integers(0, n_boot, size=n_boot)
    tree = DecisionTreeClassifier(random_state=t).fit(X_train[idx], y_train[idx])
    trees.append(tree)
    kept.append(len(np.unique(idx)) / n_boot)
print(f"mean unique fraction across the {T} bootstrap samples: {np.mean(kept):.3f}")

# test error of the growing ensemble: majority vote vs averaged probabilities
vote_err, proba_err = [], []
for t in range(1, T + 1):
    votes = np.array([m.predict(X_test) for m in trees[:t]])
    margin = votes.mean(axis=0)
    vote_err.append((margin > 0.5) != y_test.mean())
    probas = np.array([m.predict_proba(X_test)[:, 1] for m in trees[:t]])
    proba_err.append(((probas.mean(axis=0) > 0.5) != y_test).mean())

single_tree = DecisionTreeClassifier().fit(X_train, y_train)
base_err = (single_tree.predict(X_test) != y_test).mean()
print(f"single tree test error: {base_err:.3f}")
print(f"bagged (T=200) vote error: {vote_err[-1]:.3f}, averaged-probability error: {proba_err[-1]:.3f}")

plt.plot(np.arange(1, T + 1), vote_err, label="bagged trees (vote)")
plt.plot(np.arange(1, T + 1), proba_err, label="bagged trees (average probabilities)")
plt.axhline(base_err, color="red", linestyle="--", label="single tree")
plt.xlabel("ensemble size T")
plt.ylabel("test error")
plt.legend()
plt.title("Averaging unstable trees cuts variance: error drops with ensemble size")
plt.show()""",
)

md(
    r"""
### Random Forests

Bagging randomizes the *input*; a **random forest** additionally randomizes the *algorithm*: at each split, the tree only considers a random subset of $d$ features (chosen per split, best-of-$d$ instead of best-of-all).

$$
\begin{aligned}
&\textbf{Algorithm RandomForest}(D, T, d)\\
&1.\ \text{for } t = 1 \text{ to } T \text{ do}\\
&2.\ \quad \text{bootstrap sample } D_t \text{ from } D\\
&3.\ \quad \text{grow an unpruned tree on } D_t;\ \text{at each node, choose the best split}\\
&\quad\ \ \text{among } d \text{ randomly selected features}\\
&4.\ \text{return the ensemble (vote / average)}
\end{aligned}
$$

Randomizing splits forces *more* diversity between trees than bootstrap samples alone (which still share most of their informative features), at no accuracy cost per split - and searching $d \ll p$ features per node makes training faster.""",
)

code(
    """from sklearn.ensemble import BaggingClassifier, RandomForestClassifier

models = [
    ("single tree", DecisionTreeClassifier(random_state=0)),
    ("bagging (100 trees)", BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0)),
    ("random forest (100 trees)", RandomForestClassifier(n_estimators=100, random_state=0)),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharex=True, sharey=True)
xx, yy = np.meshgrid(np.linspace(-7, 8, 300), np.linspace(-5, 8, 300))
for ax, (name, model) in zip(axes, models):
    model.fit(X, y)
    zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.2, cmap="viridis")
    ax.scatter(X[:, 0], X[:, 1], c=y, s=6, cmap="viridis")
    ax.set_title(name)
fig.suptitle("Same blobs as the stability demo: ensembles recover a much smoother partition")
plt.show()""",
)

md(
    r"""
### Random forest regression

For regression, each tree predicts a value and the forest averages them. Averaging $T$ noisy but roughly unbiased predictors divides the noise by $\sqrt{T}$-ish - the fit below tracks a wiggly function without the stepwise overfit of a single deep tree.""",
)

code(
    """from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(1)
x = 10 * rng.random(200)
y = np.sin(5 * x) + np.sin(0.5 * x) + 0.3 * rng.normal(size=200)
xfit = np.linspace(0, 10, 1000)

from sklearn.tree import DecisionTreeRegressor

forest = RandomForestRegressor(200, random_state=0).fit(x[:, None], y)
tree = DecisionTreeRegressor().fit(x[:, None], y)

plt.scatter(x, y, s=8, color="black", alpha=0.5)
plt.plot(xfit, tree.predict(xfit[:, None]), color="orange", label="single tree")
plt.plot(xfit, forest.predict(xfit[:, None]), color="red", linewidth=2, label="random forest (200 trees)")
plt.legend()
plt.title("A single deep tree interpolates; the forest averages into a smooth fit")
plt.show()""",
)

md(
    r"""
### Real data: CarSeats

Back to `CarSeats.csv` (first used in [N05](N05_OptimizationMethods.ipynb)): predict `Sales` from the other attributes, comparing a single deep tree, bagging, a random forest - and (next section) gradient boosting.""",
)

code(
    """from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

carseats = pd.read_csv("data/CarSeats.csv")
X_cs = carseats.drop(columns="Sales")
y_cs = carseats["Sales"]

categorical = ["ShelveLoc", "Urban", "US"]
numeric = [c for c in X_cs.columns if c not in categorical]
preprocess = ColumnTransformer(
    [("onehot", OneHotEncoder(drop="first"), categorical)],
    remainder="passthrough",
)
X_cs_t = preprocess.fit_transform(X_cs)

X_tr, X_te, y_tr, y_te = train_test_split(X_cs_t, y_cs, test_size=0.3, random_state=42)

models = {
    "single tree (max_depth=6)": DecisionTreeRegressor(max_depth=6, random_state=0),
    "bagging (100 trees)": BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=0),
    "random forest (100 trees)": RandomForestRegressor(100, random_state=0),
    "gradient boosting (100 stumps)": GradientBoostingRegressor(n_estimators=100, max_depth=1, random_state=0),
}

for name, model in models.items():
    model.fit(X_tr, y_tr)
    print(f"{name:32s} R^2 train = {model.score(X_tr, y_tr):.3f}   test = {model.score(X_te, y_te):.3f}")""",
)

code(
    """forest = models["random forest (100 trees)"]
feature_names = preprocess.get_feature_names_out()
importances = pd.Series(forest.feature_importances_, index=feature_names).sort_values()

importances.plot(kind="barh", figsize=(8, 5))
plt.title("Random forest feature importances: Price and ShelveLoc drive Sales")
plt.tight_layout()
plt.show()""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 2 appended,", len(nb["cells"]), "cells")
