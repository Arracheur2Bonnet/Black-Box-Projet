"""Control of E1 (added after the oral presentation): is the black box held back by its grid?

In E1 the gradient boosting chose 300 trees with two leaves in 8 of the 10
folds: the largest number of trees and the smallest trees of its grid. Here the
same nested cross-validation is run with a grid of 20 settings that goes beyond
that edge (up to 2,000 trees, and trees with three leaves), and the gap to the
sparse logistic regression of E1 is measured again on the same resamples.
The main results of E1 are left unchanged; this is a check.

Run:  python src/e1_wider_grid.py   (a few minutes)
Writes outputs/e1_wider_grid.csv.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from common import N_BOOTSTRAP, OUTPUT_DIR, bootstrap_indices, percentile_interval
from data import COMPAS_FEATURES, load_compas
from e1_compas import BLACK_BOX, DECISION_THRESHOLD, candidate_models, out_of_fold_scores

WIDER_GRID = {"num_leaves": [2, 3, 4, 8], "n_estimators": [100, 300, 600, 1000, 2000]}


def main():
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    data = load_compas()
    X, y = data[COMPAS_FEATURES], data["two_year_recid"].to_numpy()
    models = candidate_models()
    _, logistic, logistic_grid = models["Sparse logistic regression"]
    _, boosting, boosting_grid = models[BLACK_BOX]

    scores = {"Sparse logistic regression": out_of_fold_scores(logistic, logistic_grid, X, data["two_year_recid"])[0]}
    chosen = {}
    for name, grid in ((f"{BLACK_BOX}, grid of E1", boosting_grid), (f"{BLACK_BOX}, wider grid", WIDER_GRID)):
        scores[name], chosen[name] = out_of_fold_scores(boosting, grid, X, data["two_year_recid"])

    idx = bootstrap_indices(len(y), N_BOOTSTRAP)       # the resamples of E1
    labels = {name: (s >= DECISION_THRESHOLD).astype(int) for name, s in scores.items()}
    boot = {name: np.array([accuracy_score(y[p], labels[name][p]) for p in idx]) for name in scores}
    rows = []
    for name in scores:
        row = {"model": name, "auc": roc_auc_score(y, scores[name]), "accuracy": accuracy_score(y, labels[name])}
        if name != "Sparse logistic regression":
            gap = boot[name] - boot["Sparse logistic regression"]
            low, high = percentile_interval(gap)
            row.update({"accuracy_gap_to_logistic": row["accuracy"] - accuracy_score(y, labels["Sparse logistic regression"]),
                        "gap_low": low, "gap_high": high,
                        "settings chosen in the 10 folds": "; ".join(f"{s}: {n}" for s, n in
                                                                    pd.Series(chosen[name]).value_counts().items())})
        rows.append(row)
    table = pd.DataFrame(rows).round(6)
    table.to_csv(OUTPUT_DIR / "e1_wider_grid.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
