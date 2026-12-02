"""Control of E2b (added after the oral presentation): is the black box held back by its grid?

In E2b the gradient boosting chose 1,000 trees with 8 leaves on the validation
weeks: the most trees and the smallest trees of its grid. Here the grid goes
beyond that edge (4 to 31 leaves, up to 4,000 trees), the setting is chosen on
the same validation weeks, and the chosen boosting forecasts 2014 with the same
monthly refits. Its MAPE is compared with that of the regression per
half-hour on the same block-bootstrap resamples. The main results of E2b are
left unchanged; this is a check.

Run:  python src/e2b_wider_grid.py   (about 15 to 30 minutes)
Writes outputs/e2b_wider_grid.csv.
"""

import warnings

import numpy as np
import pandas as pd

from common import N_BOOTSTRAP, OUTPUT_DIR, SEED, block_bootstrap_indices, percentile_interval
from e2b_electricity import (BLOCK_DAYS, FIRST_TEST_DAY, PER_DAY, VALIDATION_DAYS, mape, new_boosting,
                             prepare_data)

WIDER_GRID = [(leaves, trees) for leaves in (4, 8, 16, 31) for trees in (300, 1000, 2000, 4000)]


def main():
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    d, day, y, X_tree, _, _ = prepare_data()

    # Settings chosen on the last eight weeks of 2013, as in E2b; a boosting with
    # 4,000 trees contains those with fewer, so one fit per number of leaves suffices.
    fit_part = day < FIRST_TEST_DAY - VALIDATION_DAYS
    val_part = (day >= FIRST_TEST_DAY - VALIDATION_DAYS) & (day < FIRST_TEST_DAY)
    scores = {}
    for leaves in sorted({leaves for leaves, _ in WIDER_GRID}):
        trees = [n for grid_leaves, n in WIDER_GRID if grid_leaves == leaves]
        model = new_boosting(leaves, max(trees), 0.05).fit(X_tree[fit_part], y[fit_part])
        for n in trees:
            error = model.predict(X_tree[val_part], num_iteration=n) - y[val_part]
            scores[(leaves, n)] = float(np.sqrt(np.mean(error ** 2)))
    leaves, trees = min(scores, key=scores.get)
    print("validation RMSE:", {f"{l} leaves, {n} trees": round(s, 1) for (l, n), s in scores.items()})
    print(f"chosen: {trees} trees of {leaves} leaves")

    # Forecasts of 2014 with monthly refits, as in E2b.
    month = (pd.Timestamp("2012-01-01") + pd.to_timedelta(day, unit="D")).month.to_numpy()
    test = day >= FIRST_TEST_DAY
    forecast = np.full(len(y), np.nan)
    for month_number in range(1, 13):
        target = test & (month == month_number)
        past = day < day[target].min()
        forecast[target] = new_boosting(leaves, trees, 0.05).fit(X_tree[past], y[past]).predict(X_tree[target])

    # Paired comparison with the forecasts of E2b, on the same resamples of days.
    e2b = pd.read_csv(OUTPUT_DIR / "e2b_forecasts.csv")
    n_days = len(e2b) // PER_DAY
    actual = e2b["actual"].to_numpy().reshape(n_days, PER_DAY)
    methods = {"Gradient boosting, wider grid": forecast[test],
               "Gradient boosting, grid of E2b": e2b["Gradient boosting"].to_numpy(),
               "Linear regression per half-hour": e2b["Linear regression per half-hour"].to_numpy()}
    percent = {m: (np.abs(f.reshape(n_days, PER_DAY) - actual) / actual).sum(axis=1) * 100 for m, f in methods.items()}
    rng = np.random.default_rng(SEED)
    boot = {m: np.empty(N_BOOTSTRAP) for m in methods}
    for b in range(N_BOOTSTRAP):
        days = block_bootstrap_indices(n_days, BLOCK_DAYS, rng)
        for m in methods:
            boot[m][b] = mape(percent[m], days)
    all_days = np.arange(n_days)
    rows = []
    for m in methods:
        row = {"method": m, "mape": mape(percent[m], all_days)}
        if m != "Linear regression per half-hour":
            low, high = percentile_interval(boot["Linear regression per half-hour"] - boot[m])
            # regression per half-hour minus this boosting: positive = the boosting is more accurate
            row.update({"gap_of_regression_per_half_hour": mape(percent["Linear regression per half-hour"], all_days) - row["mape"],
                        "gap_low": low, "gap_high": high})
        rows.append(row)
    table = pd.DataFrame(rows)
    table["chosen setting of the wider grid"] = f"{trees} trees of {leaves} leaves"
    table.round(4).to_csv(OUTPUT_DIR / "e2b_wider_grid.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
