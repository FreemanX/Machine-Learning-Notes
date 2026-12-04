"""N08 part 1: motivation, bias-variance recap, stability."""
import json

P = "N08_EnsembleLearning.ipynb"
nb = json.load(open(P))
# drop the empty placeholder code cell
nb["cells"] = [c for c in nb["cells"] if not (c["cell_type"] == "code" and not "".join(c["source"]).strip())]


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
An **ensemble** combines multiple models into one predictor: instead of asking one learner for its answer, we build many *diverse* base models and aggregate them - by voting (classification) or averaging (regression).

All ensemble methods share two ingredients:

1. a way to produce **diverse base models** from one dataset - most often by *resampling* the training data (bagging) or *reweighting* it (boosting);
2. a way to **combine** their predictions - usually a (weighted) vote or average.

The lens through which we will understand all of this is the **bias-variance decomposition** of [N03](N03_BiasVariance.ipynb): averaging reduces variance without changing bias (bagging), while sequentially fitting what earlier models got wrong reduces bias (boosting). Trees from [N07](N07_NonparametricModel.ipynb) - high-variance, unstable learners - are the classic base model for bagging; weak stumps are the classic base model for boosting.""",
)

md(
    r"""
## Bias-variance recap

From [N03](N03_BiasVariance.ipynb), for a regressor $\hat f$ trained on a random dataset, the expected prediction error at a point $x$ decomposes as
$$
\mathbb{E}\left[(y - \hat f(x))^2\right] = \underbrace{\left(f(x) - \mathbb{E}[\hat f(x)]\right)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\left[(\hat f(x) - \mathbb{E}[\hat f(x)])^2\right]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{noise}},
$$
where the expectation is over random training sets (and the noise). Bias comes from the model being too rigid, variance from it tracking the particular sample too closely. (The dartboard picture: bias = shots centred away from the bullseye, variance = shots scattered.)

For classification with 0-1 loss no single canonical decomposition exists; the course notes use the informal version
$$
\text{error} \approx \text{bias} + \text{variance},
$$
where *bias* is the error of the average classifier and *variance* is the extra error due to the particular training set.

**Diagnosis recipe** (Andrew Ng): with *human-level error* as a proxy for the noise floor,
$$
\text{avoidable bias} \approx \text{training error} - \text{human error}, \qquad \text{variance} \approx \text{validation error} - \text{training error}.
$$
High avoidable bias $\Rightarrow$ bigger/less rigid model or features (boosting helps); high variance $\Rightarrow$ more data or regularization (**bagging helps**).""",
)

code(
    """import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def make_data(N=30, err=0.8, rseed=1):
    rng = np.random.default_rng(rseed)
    x = rng.uniform(size=N)[:, None]
    y = 10 - 1.0 / (x.ravel() + 0.1)
    if err > 0:
        y += err * rng.normal(size=N)
    return x, y


def polynomial_regression(degree=1, n_terms=100, **kwargs):
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    return make_pipeline(PolynomialFeatures(degree), LinearRegression(**kwargs))


x, y = make_data()
xfit = np.linspace(-0.1, 1.0, 500)[:, None]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
for ax, degree in zip(axes, [1, 20]):
    # the two half-samples stand in for "two different training sets"
    for subset, color in [([0, 2, 3, 5, 7, 9, 12, 14], "red"), ([1, 4, 6, 8, 10, 11, 13, 15], "darkred")]:
        model = polynomial_regression(degree).fit(x[subset], y[subset])
        ax.plot(xfit, model.predict(xfit), color=color, linewidth=1.5)
    ax.scatter(x, y, color="black", s=10)
    ax.set_ylim(-2, 12)
    ax.set_title(f"degree {degree}")
fig.suptitle("A rigid model is stable; a flexible model varies wildly across samples (variance)")
plt.show()""",
)

md(
    r"""
Model complexity has two failure modes:

* **Too rigid** (degree 1): both fits are nearly the same - low variance, high bias. All fits make the *same* wrong assumption.
* **Too flexible** (degree 20): each fit follows its own sample into the noise - low bias, high variance. The fits disagree with each other.

Two curves summarize this. The **validation curve** (error vs model complexity) is U-shaped: bias dominates on the left, variance on the right. The **learning curve** (error vs training-set size) shows that more data shrinks the *variance* gap between training and validation error, but never removes the bias of a misspecified model.""",
)

code(
    """from sklearn.model_selection import validation_curve

degrees = np.arange(1, 21)
train_score, val_score = validation_curve(
    polynomial_regression(), x, y, param_name="polynomialfeatures__degree",
    param_range=degrees, cv=10, scoring="neg_mean_squared_error",
)

plt.plot(degrees, -train_score.mean(axis=1), label="training error")
plt.plot(degrees, -val_score.mean(axis=1), label="validation error")
plt.ylim(0, 4)
plt.xlabel("polynomial degree (model complexity)")
plt.ylabel("MSE")
plt.legend()
plt.title("Validation curve: bias dominates at low degree, variance at high degree")
plt.show()""",
)

md(
    r"""
## Stability

An algorithm is **stable** if small changes to the training data produce small changes in the learned model, and **unstable** otherwise. Stability and variance are two views of the same property.

* **kNN is stable** for moderate $k$ (moving one point changes few predictions).
* **Decision trees are unstable**: a slightly different sample can flip the root split, restructuring the whole tree. The classic example (Duda, Hart & Stork): a two-feature, 16-instance dataset where changing *one* feature value of *one* instance ($x_2 = 0.36 \to 0.32$) changes which feature is chosen at the root - and with it the entire tree.

Degenerate cases: kNN with $k = n$ always predicts the global majority (maximally stable, useless); an unpruned tree on contradictory data can change with every example.

This is exactly why bagging (next section) pairs with trees: averaging many *unstable* models cancels their variance. Bagging a *stable* learner like kNN changes almost nothing.""",
)

code(
    """from sklearn.datasets import make_blobs
from sklearn.tree import DecisionTreeClassifier

X, y = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=0)

# the same learner on two disjoint halves of the SAME dataset
x_half1, y_half1 = X[::2], y[::2]
x_half2, y_half2 = X[1::2], y[1::2]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
xx, yy = np.meshgrid(np.linspace(-7, 8, 300), np.linspace(-5, 8, 300))
for ax, (Xh, yh) in zip(axes, [(x_half1, y_half1), (x_half2, y_half2)]):
    tree = DecisionTreeClassifier().fit(Xh, yh)
    zz = tree.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.2, cmap="viridis")
    ax.scatter(Xh[:, 0], Xh[:, 1], c=yh, s=12, cmap="viridis")
    ax.set_title(f"tree fit on {len(yh)} of the 300 points")
fig.suptitle("Unstable learner: two halves of one dataset give different trees")
plt.show()""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 1 appended,", len(nb["cells"]), "cells")
