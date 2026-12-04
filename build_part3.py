"""N08 part 3: boosting, gradient boosting, stacking, summary."""
import json

P = "N08_EnsembleLearning.ipynb"
nb = json.load(open(P))


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    src = src.replace("DQ", '"""')
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
## Boosting

Bagging attacks **variance**. Boosting attacks **bias**: it builds models *sequentially*, each new model focusing on the examples the current ensemble gets wrong.

The theoretical origin (Kearns & Valiant, in the PAC framework): is a **weak learner** - one barely better than chance, error $\varepsilon < 0.5$ on any distribution - enough to build a **strong learner** with arbitrarily small error? Schapire (1990) showed yes: three weak learners, each with error $\varepsilon$, can be combined with error at most
$$
3\varepsilon^2 - 2\varepsilon^3.
$$
For $\varepsilon = 0.4$: $3(0.4)^2 - 2(0.4)^3 = 0.48 - 0.128 = 0.352 < 0.4$ - each round of boosting makes the error smaller, and iterating drives it towards 0. **AdaBoost** (adaptive boosting, Freund & Schapire 1995) is the practical, iterative version.""",
)

md(
    r"""
### A worked example of the weight update

A classifier's performance on 100 equally-weighted instances:

|                 | predicted $\oplus$ | predicted $\ominus$ |     |
|-----------------|------|------|-----|
| **actual $\oplus$** | 24   | 16   | 40  |
| **actual $\ominus$** | 9    | 51   | 60  |
|                 | 33   | 67   | 100 |

The error is $\varepsilon = (16 + 9)/100 = 0.25$ - 25 misclassified instances (16 + 9), 75 correct.

Boosting reweights so the *misclassified* instances get half the total weight. Multiplying misclassified weights by $\frac{1}{2\varepsilon} = \frac{1}{0.5} = 2$ and correct weights by $\frac{1}{2(1-\varepsilon)} = \frac{1}{1.5} = \frac{2}{3}$:

$$
24 \cdot \tfrac{2}{3} = 16, \qquad 16 \cdot 2 = 32, \qquad 9 \cdot 2 = 18, \qquad 51 \cdot \tfrac{2}{3} = 34
$$

|                 | predicted $\oplus$ | predicted $\ominus$ |     |
|-----------------|------|------|-----|
| **actual $\oplus$** | 16   | 32   | 48  |
| **actual $\ominus$** | 18   | 34   | 52  |
|                 | 34   | 66   | 100 |

The misclassified now carry $(32 + 18)/100 = 0.5$ of the weight - the next classifier is presented with a **completely fresh problem** (error 0.5 on the reweighted data), with the hard instances doubled in importance.

The model's vote also gets a weight. For $\varepsilon = 0.25$:
$$
\alpha = \frac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon} = \frac{1}{2}\ln 3 \approx 0.5493.
$$
A good model (small $\varepsilon$) gets a large $\alpha$; as $\varepsilon \to 0.5$ the model is worthless and $\alpha \to 0$.""",
)

code(
    """# verify the worked example
table = np.array([[24, 16], [9, 51]])  # rows: actual +,- ; cols: predicted +,-
eps = table[0, 1] + table[1, 0]
total = table.sum()
print(f"error epsilon = {eps / total}")

reweighted = np.zeros_like(table, dtype=float)
reweighted[0, 0] = table[0, 0] / (2 * (1 - eps / total))
reweighted[0, 1] = table[0, 1] / (2 * eps / total)
reweighted[1, 0] = table[1, 0] / (2 * eps / total)
reweighted[1, 1] = table[1, 1] / (2 * (1 - eps / total))
print(f"reweighted misclassified weight = {(reweighted[0, 1] + reweighted[1, 0]) / reweighted.sum():.3f} (target 0.5)")

alpha = 0.5 * np.log((1 - 0.25) / 0.25)
print(f"alpha = 0.5 ln 3 = {alpha:.4f}")

# Schapire's three-model bound, tabulated
for e in [0.5, 0.45, 0.4, 0.3, 0.2]:
    print(f"epsilon = {e:.2f} -> 3e^2 - 2e^3 = {3 * e**2 - 2 * e**3:.3f}")""",
)

md(
    r"""
### The AdaBoost algorithm

$$
\begin{aligned}
&\textbf{Algorithm AdaBoost}(D, T, A) \qquad \text{with } y_i \in \{-1, +1\}\\
&1.\ \ w_i^{(1)} = 1/|D| \quad \text{for all } i\\
&2.\ \ \text{for } t = 1 \text{ to } T \text{ do}\\
&3.\ \ \quad \text{run } A \text{ on } D \text{ with instance weights } w^{(t)}, \text{ producing model } M_t\\
&4.\ \ \quad \varepsilon_t = \sum_i w_i^{(t)} \, \mathbf{1}\{M_t(x_i) \ne y_i\} \quad \text{(weighted error)}\\
&5.\ \ \quad \alpha_t = \tfrac{1}{2}\ln\frac{1-\varepsilon_t}{\varepsilon_t}\\
&6.\ \ \quad w_i^{(t+1)} = \begin{cases} w_i^{(t)}/(2\varepsilon_t) & M_t(x_i) \ne y_i \quad\text{(misclassified: } \times \frac{1}{2\varepsilon_t})\\[2pt] w_i^{(t)}/(2(1-\varepsilon_t)) & \text{otherwise} \quad (\times \frac{1}{2(1-\varepsilon_t)}) \end{cases}\\
&7.\ \ \text{return } M(x) = \operatorname{sign}\left(\sum_{t=1}^{T} \alpha_t M_t(x)\right)
\end{aligned}
$$

**Why those $\alpha_t$?** Write the two update factors as reciprocal terms normalized by a common $Z_t$:
$$
\frac{1}{2\varepsilon_t} = \frac{\delta_t}{Z_t}, \qquad \frac{1}{2(1-\varepsilon_t)} = \frac{1/\delta_t}{Z_t}.
$$
Multiplying the two equations: $\frac{1}{4\varepsilon_t(1-\varepsilon_t)} = \frac{1}{Z_t^2}$, so
$$
Z_t = 2\sqrt{\varepsilon_t(1-\varepsilon_t)}, \qquad \text{and dividing the equations: } \delta_t = \sqrt{\frac{1-\varepsilon_t}{\varepsilon_t}} = e^{\alpha_t}.
$$
So the update multiplies misclassified weights by $e^{\alpha_t}/Z_t$ and correct weights by $e^{-\alpha_t}/Z_t$. Since $y_i M_t(x_i) = +1$ for correct and $-1$ for misclassified instances, one line covers both cases:
$$
w_i^{(t+1)} = \frac{w_i^{(t)} \exp\left(-\alpha_t\, y_i M_t(x_i)\right)}{Z_t},
$$
which is the form found in the literature. The reweighting is an *exponential* tilting towards the mistakes.

**Margins.** Why does test error keep falling after training error reaches 0? The vote $\frac{1}{2}\sum_t \alpha_t y M_t(x) \in [-1, 1]$ is the classification **margin**; continuing to boost increases the *margin* on training instances (their confidence) even when no instance is misclassified - and larger margins imply better generalization.""",
)

code(
    """# AdaBoost from scratch with axis-aligned decision stumps (after Marsland, Lab 8)
# stumps: threshold in {0.1, ..., 0.9} on either feature, predicting +1 above the threshold


def ada_boost_stumps(X, y, T=20, thresholds=np.arange(0.1, 1.0, 0.1)):
    n, d = X.shape
    w = np.full(n, 1 / n)
    stumps, alphas = [], []

    def stump_predict(dim, thr):
        return np.where(X[:, dim] > thr, 1.0, -1.0)

    for t in range(T):
        # pick the stump with the lowest weighted error
        best = None
        for dim in range(d):
            for thr in thresholds:
                pred = stump_predict(dim, thr)
                err = np.sum(w[pred != y])
                if best is None or err < best[0]:
                    best = (err, dim, thr)
        err, dim, thr = best
        if err <= 0 or err >= 0.5:  # perfect, or no better than chance: stop
            if err <= 0:
                stumps.append((dim, thr))
                alphas.append(1.0)
            break
        alpha = 0.5 * np.log((1 - err) / err)
        pred = stump_predict(dim, thr)
        w = w * np.exp(-alpha * y * pred)
        w = w / w.sum()
        stumps.append((dim, thr))
        alphas.append(alpha)
    return stumps, np.array(alphas)


def ada_predict(X, stumps, alphas):
    vote = np.zeros(len(X))
    for (dim, thr), alpha in zip(stumps, alphas):
        vote += alpha * np.where(X[:, dim] > thr, 1.0, -1.0)
    return np.where(vote >= 0, 1.0, -1.0)


# corner data (Lab 8): class +1 only when BOTH coordinates exceed 0.4 -
# not linearly separable, and no single stump can do better than ~0.6
rng = np.random.default_rng(9417)
X_boost = rng.random((50, 2))
y_boost = np.where((X_boost[:, 0] > 0.4) & (X_boost[:, 1] > 0.4), 1.0, -1.0)

stumps, alphas = ada_boost_stumps(X_boost, y_boost, T=20)
print(f"{len(stumps)} stumps selected, alphas = {np.round(alphas, 3)}")
train_err = (ada_predict(X_boost, stumps, alphas) != y_boost).mean()
print(f"training error of the boosted ensemble: {train_err:.3f}")""",
)

code(
    """# decision surface of the boosted ensemble, with the chosen stumps
xx, yy = np.meshgrid(np.linspace(-0.1, 1.1, 300), np.linspace(-0.1, 1.1, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
zz = ada_predict(grid, stumps, alphas).reshape(xx.shape)

plt.contourf(xx, yy, zz, alpha=0.2, cmap="coolwarm")
plt.scatter(X_boost[:, 0], X_boost[:, 1], c=y_boost, cmap="coolwarm", edgecolors="black")
for i, ((dim, thr), alpha) in enumerate(zip(stumps, alphas)):
    color = "grey" if i else "black"
    if dim == 0:
        plt.axvline(thr, color=color, linewidth=0.5 + alpha, alpha=0.7)
    else:
        plt.axhline(thr, color=color, linewidth=0.5 + alpha, alpha=0.7)
plt.title("20 axis-aligned stumps, weighted by alpha, vote a non-linear boundary")
plt.show()""",
)

code(
    """# cross-check against sklearn's AdaBoost with the same weak learner (depth-1 trees)
sk_ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=20, random_state=0)
sk_ada.fit(X_boost, y_boost)
print(f"sklearn AdaBoost (20 stumps) training accuracy: {sk_ada.score(X_boost, y_boost):.3f}")

# error vs number of estimators - the margin story in one curve
errors = []
for t in range(1, len(sk_ada.estimators_) + 1):
    partial = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=t, random_state=0)
    partial.fit(X_boost, y_boost)
    errors.append(1 - partial.score(X_boost, y_boost))
plt.plot(range(1, len(errors) + 1), errors, marker="o")
plt.xlabel("number of stumps T")
plt.ylabel("training error")
plt.title("Training error hits 0 quickly - further stumps grow the margin")
plt.show()""",
)

md(
    r"""
### Real data: Titanic

Boosting high-bias stumps on `titanic.csv` (preprocessing as in [N06](N06_Classification.ipynb) / [N07](N07_NonparametricModel.ipynb)), compared against the models of previous notebooks.""",
)

code(
    """from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

titanic = pd.read_csv("data/titanic.csv")
df = titanic.drop(columns=["PassengerId", "Name", "Ticket", "Cabin", "Embarked"])
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df = df.dropna()

X_ti = df.drop(columns="Survived")
y_ti = df["Survived"]
X_tr, X_te, y_tr, y_te = train_test_split(X_ti, y_ti, test_size=0.25, random_state=7)

models = {
    "logistic regression": LogisticRegression(max_iter=1000),
    "single stump": DecisionTreeClassifier(max_depth=1),
    "AdaBoost (50 stumps)": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=0),
    "random forest (100 trees)": RandomForestClassifier(100, random_state=0),
}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    print(f"{name:26s} test accuracy = {model.score(X_te, y_te):.3f}")

print()
print(classification_report(y_te, models["AdaBoost (50 stumps)"].predict(X_te), target_names=["dead", "survived"]))""",
)

md(
    r"""
## Gradient Boosting

The boosting idea generalizes past classification. **Forward stagewise additive modeling**: build an additive model $F(x) = \sum_{t=1}^{T} \rho\, h_t(x)$ one weak learner $h_t$ at a time, each fitted to *what the current ensemble still gets wrong*:

$$
F_t(x) = F_{t-1}(x) + \rho\, h_t(x), \qquad h_t \approx \arg\min_h \sum_i L\left(y_i,\ F_{t-1}(x_i) + \rho\, h(x_i)\right).
$$

For squared loss $L(y, \hat y) = \frac{1}{2}(y - \hat y)^2$ the best next model fits the **residuals** - the negative gradient of the loss:
$$
-\frac{\partial L(y_i, \hat y)}{\partial \hat y}\bigg|_{\hat y = F_{t-1}(x_i)} = y_i - F_{t-1}(x_i).
$$
(This is gradient descent in *function space*, one step per learner - the same $\beta \leftarrow \beta - \alpha \nabla L$ of [N05](N05_OptimizationMethods.ipynb), but updating the prediction function instead of a parameter vector.) For other losses the negative gradient is not the residual, but fitting a regression tree to it is still a valid descent step - hence **gradient boosting**: at each round, fit a small regression tree to the negative gradient, with step size $\rho$ (the learning rate).

**Worked example** (constructed for these notes). Fit $y = \{2, 4, 6, 8\}$ with $x = \{1, 2, 3, 4\}$ stagewise, using constant (mean) models:
$$
h_1 = \bar y = 5 \quad\Rightarrow\quad \text{residuals } r = \{-3, -1, 1, 3\}, \qquad h_2 = \bar r = 0.
$$
With constants, stagewise adds nothing - but replace $h_2$ by a stump splitting $x \le 2$ vs $x > 2$:
$$
h_2(x) = \begin{cases} -2 & x \le 2\\ +2 & x > 2\end{cases} \quad\Rightarrow\quad F_2(x) = 5 + h_2(x) \Rightarrow \text{predictions } \{3, 3, 7, 7\},
$$
residuals $\{-1, 1, -1, 1\}$, MSE $4 \to 1$. Each round chips away at what is left.""",
)

code(
    """# verify the stagewise example
x_ex = np.array([1, 2, 3, 4])
y_ex = np.array([2.0, 4, 6, 8])

h1 = y_ex.mean()
r1 = y_ex - h1
h2 = np.where(x_ex <= 2, r1[x_ex <= 2].mean(), r1[x_ex > 2].mean())
F2 = h1 + h2
print(f"h1 = {h1}, residuals after h1 = {r1}")
print(f"h2 = {h2}  (stump on x<=2)")
print(f"F2 predictions = {F2}, residuals = {y_ex - F2}")
print(f"MSE: {np.mean((y_ex - h1) ** 2):.2f} -> {np.mean((y_ex - F2) ** 2):.2f}")""",
)

code(
    """# gradient boosting by hand on a 1-D function: depth-1 trees fitted to residuals
rng = np.random.default_rng(3)
x = np.sort(rng.uniform(0, 10, 60))
y = np.sin(x) + 0.15 * rng.normal(size=60)

rho = 0.5  # learning rate / step size
T = 8
trees = []
F = np.full_like(y, y.mean())  # initial model: the mean
for t in range(T):
    residual = y - F  # negative gradient of squared loss
    stump = DecisionTreeRegressor(max_depth=1).fit(x[:, None], residual)
    F = F + rho * stump.predict(x[:, None])
    trees.append(stump)

xfit = np.linspace(0, 10, 500)[:, None]
plt.scatter(x, y, s=10, color="black", label="data")
snapshots = [1, 2, 4, 8]
for t in snapshots:
    pred = np.full(500, y.mean())
    for s in trees[:t]:
        pred = pred + rho * s.predict(xfit)
    plt.plot(xfit[:, 0], pred, label=f"F after {t} stumps")
plt.legend()
plt.title("Each stump fits the residuals of the current ensemble (rho = 0.5)")
plt.show()""",
)

code(
    """# staged test error on CarSeats: how gradient boosting improves with T
from sklearn.ensemble import GradientBoostingRegressor

X_tr_cs, X_te_cs, y_tr_cs, y_te_cs = train_test_split(X_cs_t, y_cs, test_size=0.3, random_state=42)
gb = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.1, random_state=0)
gb.fit(X_tr_cs, y_tr_cs)

staged = np.array(list(gb.staged_score(X_te_cs, y_te_cs)))
plt.plot(np.arange(1, len(staged) + 1), staged)
best_t = staged.argmax() + 1
plt.axvline(best_t, color="red", linestyle="--", label=f"best T = {best_t}")
plt.xlabel("number of boosting stages T")
plt.ylabel("test R^2")
plt.legend()
plt.title("Gradient boosting on CarSeats: test R^2 improves then flattens")
plt.show()""",
)

md(
    r"""
## Other ensemble methods

* **Stacking** (Wolpert): instead of a fixed vote, learn the *combiner*. Level-0 models are trained on the data; their out-of-fold predictions (computed cross-validation-style, to avoid overfitting the combiner) become the input to a level-1 **meta-learner** - usually a smooth global model like logistic regression. `sklearn`'s `StackingClassifier` automates this.
* **Mixture of experts**: a gating model learns *which* base model to trust in which region of input space (a soft, input-dependent combiner).
* **Option trees / alternating decision trees**: trees with soft splits that keep several options alive, averaging over them.

These are mentioned for completeness - the workhorse ensembles are bagging/forests (variance) and boosting (bias).""",
)

code(
    """# stacking on titanic: logistic + tree + knn -> logistic meta-learner
from sklearn.ensemble import StackingClassifier
from sklearn.neighbors import KNeighborsClassifier

stack = StackingClassifier(
    estimators=[
        ("lr", LogisticRegression(max_iter=1000)),
        ("tree", DecisionTreeClassifier(max_depth=4, random_state=0)),
        ("knn", KNeighborsClassifier(15)),
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=10,
)
stack.fit(X_tr, y_tr)
print(f"stacked ensemble test accuracy: {stack.score(X_te, y_te):.3f}")
for name, model in stack.named_estimators_.items():
    print(f"  level-0 {name:5s} alone: {model.score(X_te, y_te):.3f}")""",
)

md(
    r"""
## Summary

| method | what it reduces | base learner | how |
|---|---|---|---|
| bagging / random forests | **variance** | unstable (deep trees) | bootstrap + vote/average |
| boosting / gradient boosting | **bias** | weak (stumps, shallow trees) | sequential reweighting / residual fitting |
| stacking | both, adaptively | heterogeneous | learned combiner |

Match the ensemble to the failure mode (Ng's recipe above): high variance $\Rightarrow$ bag it; high bias $\Rightarrow$ boost it. And the closing reminder from the course: the **No Free Lunch theorem** - averaged over all possible problems, no learner beats any other, so there is no universally best ensemble either.

Next: [N09](N09_NeuralLearning.ipynb) - neural learning.""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 3 appended,", len(nb["cells"]), "cells")
