"""Eleventh step in the cross-store product clustering pipeline

UPI builder: HAC with a learned merge rule.
UPI = Universal Product Identifier

    1. Build work units for val and test (same as cluster.py)
    2. Average-linkage HAC tree per unit: each tree node proposes merging its two children
    3. Describe each proposal with 11 features. Label = both side have same majority product
    4. Train: GBDT on half the val units, use other half to fine-tune
    5. Test: merge accepted only if GBDT says yes AND both children were accepted

Output: adds a learned_hac column to data/predictions_test.parquet

Usage: uv run python build_upi.py
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier

from cluster import (
    EMBEDDINGS_PATH,
    MERGE_THRESHOLD,
    OFFERS_PATH,
    SCORED_PATH,
    make_units,
)
from evaluate import pairwise_scores

PREDICTIONS_PATH = "data/predictions_test.parquet"

STRONG = 0.5  # threshold for cross pair score that counts as a strong link
NEGATIVE = 0.1  # threshold for cross pair score that counts as evidence against merge
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SEED = 42

FEATURES = [
    "mean_score",
    "density",
    "concentration",
    "cohesion",
    "contradiction",
    "size_small",
    "size_large",
    "l2_min",
    "l2_contradiction",
    "l2_share",
    "retrieve_share",
]


def unit_matrices(members, pair_scores, l2_scores, retrieved):
    """Score, L2 score, and retrieved flag for every pair in a unit"""
    k = len(members)
    score = np.eye(k)
    l2 = np.full((k, k), np.nan)
    found = np.zeros((k, k), dtype=bool)

    # go through all offer rows in the unit
    for i in range(k):
        for j in range(i + 1, k):
            pair = members[i], members[j]
            score[i, j] = score[j, i] = pair_scores[pair]
            l2[i, j] = l2[j, i] = l2_scores.get(pair, np.nan)
            found[i, j] = found[j, i] = pair in retrieved
    return score, l2, found


def majority(products):
    """Most common product in a group of offers"""
    values, counts = np.unique(products, return_counts=True)
    return values[counts.argmax()]


def tree_features(tree, score, l2, found, products):
    """One row per tree node: features describing the merge of its two children"""
    k = len(products)
    leaves = {c: [c] for c in range(k)}
    internal_sum = dict.fromkeys(
        range(k), 0.0
    )  # sum of scores over pairs inside a cluster
    internal_mean = dict.fromkeys(range(k), 1.0)  # singleton counts as perfectly tight

    rows = []
    for node, (a, b) in enumerate(tree[:, :2].astype(int)):
        left, right = leaves[a], leaves[b]
        n_left, n_right = len(left), len(right)
        cross = score[left][:, right]
        cross_l2 = l2[left][:, right]
        has_l2 = ~np.isnan(cross_l2)

        strong = cross >= STRONG
        n_strong = strong.sum()
        busiest = max(strong.sum(axis=1).max(), strong.sum(axis=0).max())
        mean_score = cross.mean()

        rows.append(
            {
                "mean_score": mean_score,
                "density": strong.mean(),
                "concentration": busiest / n_strong if n_strong else 0.0,
                "cohesion": mean_score / min(internal_mean[a], internal_mean[b]),
                "contradiction": (cross < NEGATIVE).mean(),
                "size_small": min(n_left, n_right),
                "size_large": max(n_left, n_right),
                "l2_min": cross_l2[has_l2].min() if has_l2.any() else np.nan,
                "l2_contradiction": (cross_l2[has_l2] < NEGATIVE).mean()
                if has_l2.any()
                else np.nan,
                "l2_share": has_l2.mean(),
                "retrieve_share": found[left][:, right].mean(),
                "same": majority(products[left]) == majority(products[right]),
            }
        )

        leaves[k + node] = left + right
        internal_sum[k + node] = internal_sum[a] + internal_sum[b] + cross.sum()
        n = n_left + n_right
        internal_mean[k + node] = internal_sum[k + node] / (n * (n - 1) / 2)

    return pd.DataFrame(rows)


def build_units(split, offers, embeddings, pairs):
    """Work units with their HAC tree and one row of features per proposed merge"""
    pairs, rows, unit_members, pair_scores = make_units(
        split, offers, embeddings, pairs
    )
    l2_pairs = pairs[pairs["l2_score"].notna()]
    l2_scores = dict(
        zip(zip(l2_pairs["left"], l2_pairs["right"]), l2_pairs["l2_score"])
    )
    retrieved = set(zip(pairs["left"], pairs["right"]))
    products = offers["cluster_id"].values

    units = []
    for members in unit_members:
        score, l2, found = unit_matrices(members, pair_scores, l2_scores, retrieved)

        if len(members) > 1:
            tree = linkage(squareform(1 - score), method="average")
            proposals = tree_features(tree, score, l2, found, products[members])
        else:
            tree = np.empty((0, 4))
            proposals = pd.DataFrame(columns=FEATURES + ["same"])
        units.append({"members": members, "tree": tree, "proposals": proposals})
    print(f"{split}: {sum(len(u['tree']) for u in units):,} merge proposals")
    return units


def add_probabilities(units, model):
    """Store GBDT's merge probability for all proposals"""
    with_tree = [u for u in units if len(u["tree"])]
    proposals = pd.concat([u["proposals"] for u in with_tree])
    probs = model.predict_proba(proposals[FEATURES])[:, 1]
    starts = np.cumsum([0] + [len(u["tree"]) for u in with_tree])
    for u, start, end in zip(with_tree, starts[:-1], starts[1:]):
        u["proposals"]["prob"] = probs[start:end]


def accept_merges(tree, k, merge):
    """Walk through tree bottom-up. Node merges only if merge says yes and both children merged"""
    labels = np.arange(k)
    rep = list(range(k))  # one leaf of each tree cluster
    accepted = np.zeros(len(tree), dtype=bool)
    for node, (a, b) in enumerate(tree[:, :2].astype(int)):
        rep.append(rep[a])
        children_ok = (a < k or accepted[a - k]) and (b < k or accepted[b - k])
        if merge[node] and children_ok:
            accepted[node] = True
            labels[labels == labels[rep[b]]] = labels[rep[a]]
    return labels


def cluster_units(units, column, threshold):
    """Cluster id per offer row. Proposal merges if col >= threshold"""
    ids = []
    offset = 0
    for u in units:
        k = len(u["members"])
        if k > 1:
            merge = u["proposals"][column].values >= threshold
            labels = accept_merges(u["tree"], k, merge)
        else:
            labels = np.zeros(1, dtype=int)
        ids.append(offset + labels)
        offset += k
    return pd.Series(np.concat(ids), index=np.concat([u["members"] for u in units]))


def score_rule(units, column, threshold, products):
    """Pairwise precision, recall, f1, wrong pairs of a merge rule"""
    ids = cluster_units(units, column, threshold)
    return pairwise_scores(products[ids.index], ids.values)


def main():
    offers = pd.read_parquet(OFFERS_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    pairs = pd.read_parquet(SCORED_PATH)
    products = offers["cluster_id"].values

    # 1. split val units in half (half to train, other half to fine-tune)
    val_units = build_units("val", offers, embeddings, pairs)
    rng = np.random.default_rng(SEED)
    is_train = rng.random(len(val_units)) < 0.5
    train_units = [u for u, train in zip(val_units, is_train) if train]
    tune_units = [u for u, train in zip(val_units, is_train) if not train]

    # 2. train GBDT
    train = pd.concat([u["proposals"] for u in train_units if len(u["tree"])])
    print(
        f"Training on {len(train):,} proposals, {train['same'].mean():.0%} are the same product"
    )
    model = HistGradientBoostingClassifier(random_state=SEED)
    model.fit(train[FEATURES], train["same"])
    add_probabilities(tune_units, model)

    # 3. precision first - most recall without losing precision compared to fixed threshold
    fixed_p, fixed_r, _, fixed_wrong = score_rule(
        tune_units, "mean_score", MERGE_THRESHOLD, products
    )
    print(
        f"tune, fixed HAC: precision {fixed_p:.3f}, recall {fixed_r:.3f}, wrong pairs {fixed_wrong:,}"
    )

    results = []
    for threshold in THRESHOLDS:
        p, r, f1, wrong = score_rule(tune_units, "prob", threshold, products)
        results.append(
            {
                "threshold": threshold,
                "precision": p,
                "recall": r,
                "f1": f1,
                "wrong_pairs": wrong,
            }
        )
    results = pd.DataFrame(results)
    print(results.round(3).to_string(index=False))

    precise = results[results["precision"] >= fixed_p]
    if precise.empty:
        raise ValueError("No threshold matches HAC precision on tune units")
    threshold = precise.loc[precise["recall"].idxmax(), "threshold"]
    print(f"Chosen merge probability threshold: {threshold}")

    # 4. apply to test set
    test_units = build_units("test", offers, embeddings, pairs)
    add_probabilities(test_units, model)
    ids = cluster_units(test_units, "prob", threshold)

    predictions = pd.read_parquet(PREDICTIONS_PATH)
    predictions["learned_hac"] = ids[predictions["row"]].values

    for method in ["bounded_hac", "learned_hac"]:
        p, r, f1, wrong = pairwise_scores(predictions["true"], predictions[method])
        print(
            f"test, {method}: precision {p:.3f}, recall {r:.3f}, f1 {f1:.3f}, wrong pairs {wrong:,}"
        )

    predictions.to_parquet(PREDICTIONS_PATH, index=False)
    print(f"Saved {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
