"""Compare against connected components at more strict thresholds

Is baseline set too loose? Re-run connected components on the same test
scores at higher thresholds, and comapre with bounded_hac

Usage: uv run python compare_baseline.py
"""

import numpy as np
import pandas as pd

from bounded_union_find import bounded_union_find
from evaluate import pairwise_scores

OFFERS_PATH = "data/offers.parquet"
SCORED_PATH = "data/scored_pairs.parquet"
SPLIT = "test"
THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]


def main():
    offers = pd.read_parquet(OFFERS_PATH)
    pairs = pd.read_parquet(SCORED_PATH)
    pairs = pairs[pairs["split"] == SPLIT]
    predictions = pd.read_parquet(f"data/predictions_{SPLIT}.parquet")

    n_nodes = len(offers)
    rows = predictions["row"].values
    true = predictions["true"]
    no_degree = np.zeros(n_nodes)

    results = []
    for threshold in THRESHOLDS:
        edges = pairs[pairs["score"] >= threshold]
        components = bounded_union_find(n_nodes, edges, no_degree, np.inf)
        p, r, _, wrong = pairwise_scores(true, components[rows])
        results.append(
            {
                "method": f"cc >= {threshold}",
                "precision": p,
                "recall": r,
                "wrong_pairs": wrong,
            }
        )

    p, r, _, wrong = pairwise_scores(true, predictions["bounded_hac"])
    results.append(
        {"method": "bounded_hac", "precision": p, "recall": r, "wrong_pairs": wrong}
    )

    print(pd.DataFrame(results).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
