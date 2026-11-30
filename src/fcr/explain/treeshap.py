"""Interventional TreeSHAP for LightGBM, including categorical splits (C14, Section 6.1).

Why this exists: `shap.TreeExplainer` (0.54) computes interventional attributions
only for trees whose splits are all numeric thresholds; for a model with
categorical splits it accepts `feature_perturbation="tree_path_dependent"` alone,
which uses no background set. G1 and G2 split on 47 categorical features, and the
project's whole point about reference populations (Section 6.1) needs the
background to be explicit. So the algorithm is implemented here, on the trees
LightGBM itself dumps, and checked three ways in the tests: against shap on
numeric-only models, against brute-force Shapley enumeration on small models with
categorical splits, and leaf by leaf against LightGBM's own `pred_leaf`.

The quantity. For an explicand x and one reference row r, the interventional game
is v(S) = f(x_S, r_rest): features in S take x's value, the rest r's. Its Shapley
values sum to f(x) - f(r). Averaging over a reference population R gives
attributions that sum to f(x) - mean_R f(r), the base value. f is the raw
log-odds (Section 3.1), so attributions add up exactly to the score the decision
threshold is written on.

The algorithm (Lundberg et al. 2020, "independent" TreeSHAP), per leaf. Take the
distinct features on the leaf's path. For each, x either satisfies every split on
it along the path or not; likewise r. A hybrid row reaches the leaf only if, for
every path feature, the side it is taken from satisfies it. Call B the path
features x fails and A those r fails. If A and B intersect, no hybrid reaches the
leaf. Otherwise the leaf value v enters f(x_S, r_rest) exactly when S contains A
(those must come from x) and avoids B (those must come from r). That is a game
with a closed-form Shapley value: for i in A, v * (a-1)! b! / (a+b)!; for i in B,
-v * a! (b-1)! / (a+b)!, with a = |A|, b = |B|; every other feature gets 0.
Rows are grouped by their fail pattern, so each leaf costs one small matrix
product over the distinct patterns rather than one pass per (x, r) pair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import polars as pl

from fcr.models import gbm

K_ZERO = 1e-35          # LightGBM's kZeroThreshold
MAX_PATH_FEATURES = 62  # fail patterns are packed into int64 bit masks


@dataclass
class Tree:
    """One tree in arrays. Internal nodes are 0..n_nodes-1; each leaf keeps its root-to-leaf path."""
    feature: np.ndarray          # int, per internal node
    threshold: np.ndarray        # float, per internal node (numeric splits)
    categories: list[np.ndarray | None]   # per internal node: category codes that go left, or None
    default_left: np.ndarray     # bool
    missing_type: list[str]      # "None" | "Zero" | "NaN"
    leaf_value: np.ndarray       # float, per leaf (in leaf_index order)
    leaf_index: np.ndarray       # LightGBM's leaf index for each entry of leaf_value
    paths: list[list[tuple[int, bool]]] = field(default_factory=list)  # per leaf: (node, went_left)
    children: list[tuple[int, int]] = field(default_factory=list)      # per node: (left, right); leaves as -1-k

    @property
    def n_nodes(self) -> int:
        return len(self.feature)


def _parse_tree(structure: dict) -> Tree:
    feature, threshold, categories, default_left, missing, children = [], [], [], [], [], []
    leaf_value, leaf_index, paths = [], [], []

    def walk(node: dict, path: list[tuple[int, bool]]) -> int:
        if "leaf_value" in node and "split_feature" not in node:
            k = len(leaf_value)
            leaf_value.append(float(node["leaf_value"]))
            leaf_index.append(int(node.get("leaf_index", 0)))
            paths.append(list(path))
            return -1 - k
        i = len(feature)
        feature.append(int(node["split_feature"]))
        if node["decision_type"] == "==":
            categories.append(np.array(sorted(int(c) for c in str(node["threshold"]).split("||")), dtype=np.int64))
            threshold.append(np.nan)
        elif node["decision_type"] == "<=":
            categories.append(None)
            threshold.append(float(node["threshold"]))
        else:
            raise ValueError(f"unsupported decision type {node['decision_type']!r}")
        default_left.append(bool(node["default_left"]))
        missing.append(str(node.get("missing_type", "None")))
        children.append((0, 0))
        left = walk(node["left_child"], path + [(i, True)])
        right = walk(node["right_child"], path + [(i, False)])
        children[i] = (left, right)
        return i

    walk(structure, [])
    return Tree(np.array(feature, dtype=np.int64), np.array(threshold, dtype=np.float64), categories,
                np.array(default_left, dtype=bool), missing, np.array(leaf_value, dtype=np.float64),
                np.array(leaf_index, dtype=np.int64), paths, children)


def goes_left(tree: Tree, node: int, X: np.ndarray) -> np.ndarray:
    """LightGBM's decision at one node for every row of X (float64, categories as codes, NaN = missing)."""
    v = X[:, tree.feature[node]]
    nan = np.isnan(v)
    cats = tree.categories[node]
    if cats is not None:
        # CategoricalDecision: NaN and negative codes go right; otherwise left iff the code is in the set
        left = np.zeros(v.shape[0], dtype=bool)
        ok = ~nan & (v >= 0)
        left[ok] = np.isin(v[ok].astype(np.int64), cats)
        return left
    mt = tree.missing_type[node]
    if mt != "NaN" and nan.any():
        v = np.where(nan, 0.0, v)
    left = v <= tree.threshold[node]
    if mt == "Zero":
        left = np.where((v >= -K_ZERO) & (v <= K_ZERO), tree.default_left[node], left)
    elif mt == "NaN":
        left = np.where(nan, tree.default_left[node], left)
    return left


@dataclass
class Ensemble:
    trees: list[Tree]
    feature_names: list[str]
    pandas_categorical: list[list] | None

    @classmethod
    def from_booster(cls, booster) -> Ensemble:
        dump = booster.dump_model()
        if dump.get("average_output"):
            raise ValueError("random-forest mode (average_output) is not supported")
        trees = [_parse_tree(t["tree_structure"]) for t in dump["tree_info"]]
        return cls(trees, list(dump["feature_names"]), dump.get("pandas_categorical"))

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def encode(self, df: pl.DataFrame, categorical: set[str], levels: dict) -> np.ndarray:
        """The float64 matrix LightGBM sees: the same frame `gbm.lgb_frame` builds, categories as the
        model's own codes (its stored pandas categories), missing as NaN."""
        frame = gbm.lgb_frame(df, self.feature_names, categorical, levels)
        return encode_frame(frame, self.pandas_categorical)

    def leaves(self, X: np.ndarray) -> np.ndarray:
        """(n, n_trees) LightGBM leaf index of every row in every tree; compared with `pred_leaf` in checks."""
        out = np.empty((X.shape[0], len(self.trees)), dtype=np.int64)
        for t, tree in enumerate(self.trees):
            if tree.n_nodes == 0:
                out[:, t] = tree.leaf_index[0]
                continue
            node = np.zeros(X.shape[0], dtype=np.int64)
            done = np.zeros(X.shape[0], dtype=bool)
            leaf = np.empty(X.shape[0], dtype=np.int64)
            while not done.all():
                for n in np.unique(node[~done]):
                    rows = np.flatnonzero(~done & (node == n))
                    left = goes_left(tree, n, X[rows])
                    nxt = np.where(left, tree.children[n][0], tree.children[n][1])
                    is_leaf = nxt < 0
                    leaf[rows[is_leaf]] = tree.leaf_index[-1 - nxt[is_leaf]]
                    done[rows[is_leaf]] = True
                    node[rows[~is_leaf]] = nxt[~is_leaf]
            out[:, t] = leaf
        return out

    def raw(self, X: np.ndarray) -> np.ndarray:
        """Raw score from the parsed trees: the sum of the leaf each row reaches."""
        leaves = self.leaves(X)
        total = np.zeros(X.shape[0])
        for t, tree in enumerate(self.trees):
            lookup = dict(zip(tree.leaf_index.tolist(), tree.leaf_value.tolist()))
            total += np.vectorize(lookup.__getitem__, otypes=[float])(leaves[:, t])
        return total


def encode_frame(frame: pd.DataFrame, pandas_categorical: list[list] | None) -> np.ndarray:
    """Mirror LightGBM's pandas handling: categorical columns re-coded against the categories the
    model was trained with (in column order), code -1 read as missing; numbers as given."""
    X = np.empty(frame.shape, dtype=np.float64)
    cat_cols = [i for i, c in enumerate(frame.columns) if isinstance(frame[c].dtype, pd.CategoricalDtype)]
    if pandas_categorical is not None and len(pandas_categorical) != len(cat_cols):
        raise ValueError(f"the model stores {len(pandas_categorical)} categorical columns, the frame has {len(cat_cols)}")
    k = 0
    for i, c in enumerate(frame.columns):
        col = frame[c]
        if i in cat_cols:
            if pandas_categorical is not None:
                col = col.cat.set_categories(pandas_categorical[k])
                k += 1
            codes = col.cat.codes.to_numpy().astype(np.float64)
            codes[codes < 0] = np.nan
            X[:, i] = codes
        else:
            X[:, i] = col.to_numpy(dtype=np.float64)
    return X


def _weights(max_d: int) -> tuple[np.ndarray, np.ndarray]:
    """wpos[a, b] = (a-1)! b! / (a+b)!  (a >= 1);  wneg[a, b] = a! (b-1)! / (a+b)!  (b >= 1)."""
    wpos = np.zeros((max_d + 1, max_d + 1))
    wneg = np.zeros((max_d + 1, max_d + 1))
    for a in range(max_d + 1):
        for b in range(max_d + 1):
            if a + b == 0:
                continue
            denom = math.factorial(a + b)
            if a >= 1:
                wpos[a, b] = math.factorial(a - 1) * math.factorial(b) / denom
            if b >= 1:
                wneg[a, b] = math.factorial(a) * math.factorial(b - 1) / denom
    return wpos, wneg


def _leaf_plan(tree: Tree) -> list[tuple[float, np.ndarray, list[list[tuple[int, bool]]]]]:
    """Per leaf: value, distinct path features, and for each feature the (node, went_left) splits on it."""
    plan = []
    for value, path in zip(tree.leaf_value, tree.paths):
        by_feature: dict[int, list[tuple[int, bool]]] = {}
        for node, left in path:
            by_feature.setdefault(int(tree.feature[node]), []).append((node, left))
        feats = np.array(list(by_feature), dtype=np.int64)
        if len(feats) > MAX_PATH_FEATURES:
            raise ValueError(f"a leaf path uses {len(feats)} distinct features; at most {MAX_PATH_FEATURES} supported")
        plan.append((float(value), feats, list(by_feature.values())))
    return plan


def _fail_codes(decisions: np.ndarray, groups: list[list[tuple[int, bool]]]) -> np.ndarray:
    """Bit j set where a row fails some split on the leaf path's j-th feature."""
    code = np.zeros(decisions.shape[1], dtype=np.int64)
    for j, splits in enumerate(groups):
        ok = np.ones(decisions.shape[1], dtype=bool)
        for node, left in splits:
            ok &= decisions[node] if left else ~decisions[node]
        code |= (~ok).astype(np.int64) << j
    return code


def interventional_shap(ens: Ensemble, X: np.ndarray, R: np.ndarray, batch: int = 4096) -> tuple[np.ndarray, float]:
    """Attributions phi (n_x, n_features) of the raw score against reference rows R, and the base value.

    phi[i].sum() + base == raw(X[i]) up to floating-point error; base = mean raw score over R.
    """
    if X.shape[1] != ens.n_features or R.shape[1] != ens.n_features:
        raise ValueError("X and R must have one column per model feature, in the model's order")
    n_r = R.shape[0]
    if n_r == 0:
        raise ValueError("the reference population is empty")
    max_d = max((len(p) for t in ens.trees for p in t.paths), default=0)
    wpos, wneg = _weights(max_d)
    phi = np.zeros((X.shape[0], ens.n_features))
    base = 0.0
    for tree in ens.trees:
        if tree.n_nodes == 0:
            base += tree.leaf_value[0]
            continue
        dec_r = np.stack([goes_left(tree, n, R) for n in range(tree.n_nodes)])
        plan = _leaf_plan(tree)
        r_codes = [np.unique(_fail_codes(dec_r, groups), return_counts=True) for _, _, groups in plan]
        # base: mean over R of the leaf each reference row reaches (a leaf with no fails)
        for (value, feats, _), (ur, cnt) in zip(plan, r_codes):
            if ur[0] == 0:
                base += value * cnt[0] / n_r
        for start in range(0, X.shape[0], batch):
            Xb = X[start:start + batch]
            dec_x = np.stack([goes_left(tree, n, Xb) for n in range(tree.n_nodes)])
            for (value, feats, groups), (ur, cnt) in zip(plan, r_codes):
                if value == 0.0 or len(feats) == 0:
                    continue
                d = len(feats)
                ux, inv = np.unique(_fail_codes(dec_x, groups), return_inverse=True)
                a = np.bitwise_count(ur).astype(np.int64)
                b = np.bitwise_count(ux).astype(np.int64)
                valid = (ux[:, None] & ur[None, :]) == 0
                w = valid * cnt[None, :]
                wp = wpos[a[None, :], b[:, None]] * w
                wn = (wneg[a[None, :], b[:, None]] * w).sum(axis=1)
                bits = np.arange(d, dtype=np.int64)
                bits_r = ((ur[:, None] >> bits) & 1).astype(np.float64)
                bits_x = ((ux[:, None] >> bits) & 1).astype(np.float64)
                contrib = (value / n_r) * (wp @ bits_r - bits_x * wn[:, None])
                phi[start:start + Xb.shape[0], feats] += contrib[inv.ravel()]
    return phi, float(base)
