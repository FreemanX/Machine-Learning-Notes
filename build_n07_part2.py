"""N07 part 2: decision trees. Docstrings inside code cells use the DQ placeholder,
replaced with triple double quotes at write time."""
import json

P = "N07_NonparametricModel.ipynb"
nb = json.load(open(P))


def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})


def code(src):
    src = src.replace("DQ", '"""')
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)})


md(
    r"""
## Decision Trees

A decision tree partitions the feature space $\mathbb{R}^p$ into a set of axis-aligned regions $R_1, ..., R_J$ (the *leaves*) via a recursive sequence of binary splits of the form "$x_j \le s$". The model is a **piecewise-constant function**:
$$
f(x) = \sum_{j=1}^{J} c_j \, \mathbf{1}\{x \in R_j\},
$$
where $c_j$ is the (majority class / mean target) of the training points in region $R_j$.

Trees are nonparametric: the number of regions (the "parameters") is not fixed in advance but grows with the data - controlled by stopping or pruning rules.

Learning a optimal tree over all possible partitions is NP-complete, so the standard **TDIDT** (top-down induction of decision trees) algorithm is *greedy*:

1. At the current node with sample $S$, evaluate every candidate split (attribute, threshold).
2. Pick the split that most improves a **splitting criterion** (e.g. information gain).
3. Recurse on each child, until a stopping rule fires (pure node, no split helps, or max depth reached).

Every split is axis-aligned, so a tree can express any Boolean function of the features - but at the cost of **replicating subtrees**. For example, XOR needs the tree to test the same concept in several branches, and $[A \wedge B] \vee [C \wedge D]$ replicates the $C \wedge D$ subtree twice. An expressive hypothesis class does not make learning easy: the more complex the target function, the more data is needed to pin down the right tree.""",
)

md(
    r"""
### Splitting criteria: entropy and information gain

For classification with class values $c \in \{1, ..., K\}$, the **entropy** of a sample $S$ (measured in bits) is
$$
H(S) = -\sum_{c=1}^{K} p_c \log_2 p_c, \qquad p_c = \frac{|\{i \in S : y_i = c\}|}{|S|}.
$$
$H(S) = 0$ when $S$ is pure (one class only) and is maximal ($\log_2 K$) when the classes are uniformly distributed.

Splitting $S$ on attribute $A$ with values $v_1, ..., v_m$ produces sub-samples $S_1, ..., S_m$. The **information gain** is the entropy removed by the split:
$$
IG(S, A) = H(S) - \sum_{j=1}^{m} \frac{|S_j|}{|S|} H(S_j).
$$

**Worked example.** Take a 10-example sample with 6 positives and 4 negatives:
$$
H(S) = -\frac{6}{10}\log_2\frac{6}{10} - \frac{4}{10}\log_2\frac{4}{10} \approx 0.971.
$$

Attribute $X_1$ (2 values) splits $S$ into $S_1$ = 4 pos, 0 neg (pure, $H = 0$) and $S_2$ = 2 pos, 4 neg ($H = -\frac{1}{3}\log_2\frac{1}{3} - \frac{2}{3}\log_2\frac{2}{3} \approx 0.918$):
$$
IG(S, X_1) = 0.971 - \frac{4}{10}(0) - \frac{6}{10}(0.918) \approx 0.420.
$$

Attribute $X_2$ (3 values) splits $S$ into $(2\,\text{pos}, 0\,\text{neg})$, $(2, 2)$ and $(2, 2)$ with entropies $0, 1, 1$:
$$
IG(S, X_2) = 0.971 - \frac{2}{10}(0) - \frac{4}{10}(1) - \frac{4}{10}(1) \approx 0.571.
$$

By information gain alone, $X_2$ wins.""",
)

md(
    r"""
### The many-values problem and Gain Ratio

Information gain has a systematic bias: it **favours attributes with many values**. An extreme case: a split on a unique ID attribute puts every example in its own pure leaf, giving maximal information gain and a useless tree.

The **gain ratio** corrects for this by dividing by the *split information* - the entropy of the split sizes themselves:
$$
SI(S, A) = -\sum_{j=1}^{m} \frac{|S_j|}{|S|} \log_2 \frac{|S_j|}{|S|}, \qquad GR(S, A) = \frac{IG(S, A)}{SI(S, A)}.
$$

Continuing the worked example:

$$
SI(S, X_1) = -\frac{4}{10}\log_2\frac{4}{10} - \frac{6}{10}\log_2\frac{6}{10} \approx 0.971, \qquad GR(S, X_1) = \frac{0.420}{0.971} \approx 0.433
$$
$$
SI(S, X_2) = -\frac{2}{10}\log_2\frac{2}{10} - 2 \times \frac{4}{10}\log_2\frac{4}{10} \approx 1.522, \qquad GR(S, X_2) = \frac{0.571}{1.522} \approx 0.375
$$

Under the gain ratio the verdict **flips**: $X_1$ wins. The extra gain of $X_2$ came from having more values, not from being more predictive.

A second example from the course tutorial: in the 12-example dataset below, "species" has more values than "rebel" and indeed a higher information gain (0.52 vs 0.48), but its split information is much larger too (2.46 vs 0.98):
$$
GR(\text{species}) = \frac{0.52}{2.46} \approx 0.21, \qquad GR(\text{rebel}) = \frac{0.48}{0.98} \approx 0.49,
$$
so gain ratio correctly selects **rebel**.""",
)

code(
    """def entropy(labels):
    DQ DQ Entropy (bits) of a label array. DQ DQ
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def split_information(labels):
    DQ DQ Entropy of the split sizes. DQ DQ
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def gain_ratio(df, attribute, target):
    groups = df.groupby(attribute, observed=True)[target]
    overall = entropy(df[target])
    remainder = sum(len(g) / len(df) * entropy(g) for _, g in groups)
    ig = overall - remainder
    si = split_information(df[attribute])
    return ig, ig / si


# the tutorial dataset
tutorial = pd.DataFrame(
    {
        "species": ["pearl", "bismuth", "pearl", "garnet", "amethyst", "amethyst",
                    "garnet", "diamond", "diamond", "amethyst", "pearl", "jasper"],
        "rebel": ["yes", "yes", "no", "yes", "no", "yes",
                  "yes", "no", "no", "no", "no", "no"],
        "age": [6000, 8000, 6000, 5000, 6000, 5000, 6000, 6000, 8000, 5000, 8000, 6000],
        "ability": ["regeneration", "regeneration", "weapon-summoning", "regeneration",
                    "shapeshifting", "shapeshifting", "weapon-summoning", "regeneration",
                    "regeneration", "shapeshifting", "shapeshifting", "weapon-summoning"],
        "homeworld": ["no", "no", "no", "no", "no", "no", "no",
                      "yes", "yes", "yes", "yes", "yes"],
    }
)

for attribute in ["species", "rebel", "ability"]:
    ig, gr = gain_ratio(tutorial, attribute, "homeworld")
    print(f"{attribute:12s} IG = {ig:.3f}   Gain Ratio = {gr:.3f}")""",
)

md(
    r"""The numbers reproduce the tutorial's: information gain prefers `species`, gain ratio prefers `rebel`.""",
)

md(
    r"""
### Overfitting and tree size

An unpruned tree grown until every leaf is pure achieves **zero training error** - it can even fit noise. Two remarks from the course tutorial:

* If two training examples have identical attribute values but contradictory labels, no tree can separate them: at least one of the two will always be misclassified. So a fully-grown tree's training error is bounded below by such contradictions.
* For a $k$-class problem, the worst-case training error of a decision tree is $\frac{k-1}{k}$ (predict the majority class everywhere - no tree can do worse).

Both effects are managed by **pruning**:

* *Pre-pruning* (stopping rules): stop growing when splits stop helping (`max_depth`, `min_samples_leaf`, ...).
* *Post-pruning* (cost-complexity pruning): grow a large tree, then prune leaves back, trading error for size by minimizing $\text{error} + \alpha \cdot \text{size}$.""",
)

md(
    r"""
### A decision tree from scratch

We now implement the greedy TDIDT loop following the structure of the course lab. To keep it simple, for a numerical attribute we only consider the candidate threshold "split at the attribute mean", and the splitting criterion is information gain.""",
)

code(
    """def divide_data(data, fkey, fval):
    DQ DQ Split data into (left: fkey <= fval, right: fkey > fval). DQ DQ
    mask = data[fkey] <= fval
    return data[mask], data[~mask]


def information_gain(data, fkey, fval, target):
    left, right = divide_data(data, fkey, fval)
    if len(left) == 0 or len(right) == 0:
        return -np.inf  # invalid split
    n = len(left) + len(right)
    return entropy(data[target]) - (
        len(left) / n * entropy(left[target]) + len(right) / n * entropy(right[target])
    )


class DecisionTree:
    def __init__(self, depth=0, max_depth=5):
        self.left = None
        self.right = None
        self.fkey = None
        self.fval = None
        self.max_depth = max_depth
        self.depth = depth
        self.target = None

    def train(self, data, target, features):
        # best split = highest information gain over (feature, mean-threshold) candidates
        best_gain, best_key = -np.inf, None
        for fkey in features:
            gain = information_gain(data, fkey, data[fkey].mean(), target)
            if gain > best_gain:
                best_gain, best_key = gain, fkey

        majority = data[target].mode()[0]
        if best_key is None:  # no valid split (all features constant here)
            self.target = majority
            return
        self.fkey, self.fval = best_key, data[best_key].mean()

        left, right = divide_data(data, self.fkey, self.fval)

        # stopping rules: pure node, empty side, or max depth reached
        if entropy(data[target]) == 0 or len(left) == 0 or len(right) == 0 or self.depth >= self.max_depth:
            self.target = majority
            return

        for side, subset in (("left", left), ("right", right)):
            child = DecisionTree(depth=self.depth + 1, max_depth=self.max_depth)
            child.train(subset, target, features)
            setattr(self, side, child)
        self.target = majority

    def predict(self, row):
        if self.left is None and self.right is None:
            return self.target
        if row[self.fkey] > self.fval:
            return self.right.predict(row) if self.right is not None else self.target
        return self.left.predict(row) if self.left is not None else self.target""",
)

code(
    """# same preprocessing and split as the kNN section (df, X_train, X_test, ...)
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
train_data = pd.concat([X_train, y_train], axis=1)
test_data = pd.concat([X_test, y_test], axis=1)

tree = DecisionTree(max_depth=5)
tree.train(train_data, "Survived", features)

print(f"root split: {tree.fkey} <= {tree.fval:.3f}")
print(f"level-1 splits: {tree.left.fkey} <= {tree.left.fval:.3f} | {tree.right.fkey} <= {tree.right.fval:.3f}")

predictions = test_data.apply(tree.predict, axis=1)
accuracy = (predictions == test_data["Survived"]).mean()
print(f"from-scratch tree test accuracy: {accuracy:.3f}")""",
)

md(
    r"""### Decision trees with `sklearn`""",
)

code(
    """from sklearn.tree import DecisionTreeClassifier, plot_tree

clf = DecisionTreeClassifier(max_depth=5, random_state=7)
clf.fit(X_train, y_train)
print(f"sklearn tree (max_depth=5) test accuracy: {clf.score(X_test, y_test):.3f}")

plt.figure(figsize=(20, 8))
plot_tree(clf, feature_names=X.columns, class_names=["dead", "survived"], filled=True, fontsize=8)
plt.show()""",
)

code(
    """# overfitting curve: training vs test accuracy as the tree is allowed to grow
depths = np.arange(1, 21)
train_acc, test_acc = [], []
for depth in depths:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=7).fit(X_train, y_train)
    train_acc.append(clf.score(X_train, y_train))
    test_acc.append(clf.score(X_test, y_test))

plt.plot(depths, train_acc, marker="o", label="train")
plt.plot(depths, test_acc, marker="s", label="test")
plt.xlabel("max depth")
plt.ylabel("accuracy")
plt.legend()
plt.title("A deep tree memorizes the training set (train accuracy 1.0)")
plt.show()""",
)

md(
    r"""
### Regression trees and model trees

Everything above transfers to a numeric target by replacing the impurity measure: for regression the split criterion is **variance reduction**,
$$
IG_{reg}(S, A) = \mathrm{Var}(S) - \sum_j \frac{|S_j|}{|S|}\mathrm{Var}(S_j),
$$
and a leaf predicts the mean of its training targets. sklearn's `DecisionTreeRegressor` implements exactly this.

A richer variant is the **model tree**: each leaf holds a *linear* model instead of a constant. Linear models at deep leaves are fit on few examples and can be erratic, so the classic **smoothing heuristic** backs them off towards the coarser models at internal nodes. Writing $p$ for the leaf's prediction, $q$ for the parent node's prediction, $n$ for the number of examples at the leaf and $k$ for a smoothing constant, the value passed up the tree is
$$
p' = \frac{n\,p + k\,q}{n + k}.
$$

**Worked example** (from the course tutorial): a target approximated near $x = 2$ by $y = 2x + 1$ (so the true value is $y = 5$). A leaf holds the model $y = 5x + 1$ (predicting $11$ at $x = 2$), its parent node holds $y = 1.5x + 1$ (predicting $4$), the leaf was fit on $n = 2$ examples and the smoothing constant is $k = 5$:
$$
p' = \frac{2 \times 11 + 5 \times 4}{2 + 5} = \frac{42}{7} = 6,
$$
which is closer to the true value 5 than the raw leaf prediction 11. The leaf's small $n$ means we trust it less; $k$ acts as a number of "virtual examples" voting for the parent's smoother prediction.""",
)

code(
    """# verify the smoothing arithmetic
p, q, n, k = 11.0, 4.0, 2, 5
p_smoothed = (n * p + k * q) / (n + k)
print(f"leaf predicts {p}, parent predicts {q}, smoothed prediction = {p_smoothed}")
print(f"true value = 5 -> smoothing moved the prediction closer: {abs(p_smoothed - 5) < abs(p - 5)}")""",
)

json.dump(nb, open(P, "w"), indent=1, ensure_ascii=False)
open(P, "a").write("\n")
print("part 2 appended,", len(nb["cells"]), "cells")
