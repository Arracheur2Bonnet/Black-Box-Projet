"""A neural network as a second black box, in E1 and E2b (added after the oral presentation).

The question raised after the oral was whether a neural network, another kind
of black box, would do better than the gradient boosting. Each network gets the
same information and the same tuning effort as the gradient boosting of the
experiment (six candidate settings), and the same bootstrap resamples, so the
gaps are paired exactly as in E1 and E2b. E2a is left out: 429 forecasts are
far too few to train a network.

Run:  python src/neural_network.py   (after e1_compas.py and e2b_electricity.py)
Writes outputs/nn_e1_results.csv, nn_e1_gaps.csv, nn_e2b_results.csv,
nn_e2b_gaps.csv and nn_models.txt.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import e1_compas as e1
import e2b_electricity as e2b
from common import N_BOOTSTRAP, OUTPUT_DIR, SEED, block_bootstrap_indices, bootstrap_indices, percentile_interval
from data import COMPAS_FEATURES, load_compas

NETWORK = "Neural network"
E1_GRID = {"mlpclassifier__hidden_layer_sizes": [(16,), (64,), (64, 32)], "mlpclassifier__alpha": [0.001, 0.1]}
E2B_GRID = [(hidden, alpha) for hidden in [(64,), (128, 64), (256, 128)] for alpha in (0.0001, 0.01)]


def with_intervals(name, values, boot):
    row = {"model": name}
    for measure, value in values.items():
        low, high = percentile_interval(boot[measure])
        row.update({measure: value, f"{measure}_low": low, f"{measure}_high": high})
    return row


def e1_network():
    """Nested cross-validation of the network on COMPAS, compared with the gradient boosting and the logistic regression."""
    data = load_compas()
    X, y = data[COMPAS_FEATURES], data["two_year_recid"]
    truth = y.to_numpy()
    network = make_pipeline(StandardScaler(), MLPClassifier(early_stopping=True, max_iter=1000, random_state=SEED))
    models = e1.candidate_models()
    scores, chosen = {}, {}
    scores[NETWORK], chosen[NETWORK] = e1.out_of_fold_scores(network, E1_GRID, X, y)
    for name in (e1.BLACK_BOX, "Sparse logistic regression"):
        scores[name], chosen[name] = e1.out_of_fold_scores(*models[name][1:], X, y)

    measures = {"auc": roc_auc_score, "accuracy": lambda t, s: accuracy_score(t, s >= 0.5),
                "brier": brier_score_loss}
    idx = bootstrap_indices(len(truth), N_BOOTSTRAP)          # the same resamples as in E1
    boot = {name: {m: np.array([f(truth[r], s[r]) for r in idx]) for m, f in measures.items()}
            for name, s in scores.items()}
    values = {name: {m: f(truth, s) for m, f in measures.items()} for name, s in scores.items()}

    results = pd.DataFrame([with_intervals(name, values[name], boot[name]) for name in scores])
    gaps = []
    for other in (e1.BLACK_BOX, "Sparse logistic regression"):
        row = {"comparison": f"{NETWORK} minus {other}"}
        for m in measures:
            low, high = percentile_interval(boot[NETWORK][m] - boot[other][m])
            row.update({f"{m}_gap": values[NETWORK][m] - values[other][m], f"{m}_gap_low": low, f"{m}_gap_high": high})
        gaps.append(row)
    counts = pd.Series(chosen[NETWORK]).value_counts()
    lines = ["== E1: neural network ==", "settings chosen in the 10 outer folds: "
             + ", ".join(f"{setting}: {n} times" for setting, n in counts.items())]
    return results, pd.DataFrame(gaps), lines


def new_network(hidden, alpha):
    # The half-hour and the day of the week (the first two inputs) are categories for a
    # network; the other inputs are scaled, and so is the demand it learns to forecast.
    inputs = ColumnTransformer([("calendar", OneHotEncoder(handle_unknown="ignore"), [0, 1])],
                               remainder=StandardScaler())
    network = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True, max_iter=300,
                           random_state=SEED)
    return TransformedTargetRegressor(make_pipeline(inputs, network), transformer=StandardScaler())


def e2b_network():
    """Settings chosen on the last weeks of 2013, monthly refits over 2014, errors paired with E2b."""
    d, day, y, X_tree, _, _ = e2b.prepare_data()
    fit_part = day < e2b.FIRST_TEST_DAY - e2b.VALIDATION_DAYS
    val_part = (day >= e2b.FIRST_TEST_DAY - e2b.VALIDATION_DAYS) & (day < e2b.FIRST_TEST_DAY)
    validation = {}
    for hidden, alpha in E2B_GRID:
        forecast = new_network(hidden, alpha).fit(X_tree[fit_part], y[fit_part]).predict(X_tree[val_part])
        validation[(hidden, alpha)] = float(np.sqrt(np.mean((forecast - y[val_part]) ** 2)))
    hidden, alpha = min(validation, key=validation.get)

    month = (pd.Timestamp("2012-01-01") + pd.to_timedelta(day, unit="D")).month.to_numpy()
    test = day >= e2b.FIRST_TEST_DAY
    forecast = np.full(len(y), np.nan)
    for month_number in range(1, 13):
        target = test & (month == month_number)
        past = day < day[target].min()
        forecast[target] = new_network(hidden, alpha).fit(X_tree[past], y[past]).predict(X_tree[target])

    # The other methods are read from the forecasts of E2b, in the same order of half-hours.
    others = pd.read_csv(OUTPUT_DIR / "e2b_forecasts.csv")
    assert np.allclose(others["actual"].to_numpy(), y[test], atol=0.01)
    n_days = int(test.sum()) // e2b.PER_DAY
    actual = y[test].reshape(n_days, e2b.PER_DAY)
    methods = {NETWORK: forecast[test]} | {m: others[m].to_numpy() for m in (e2b.GBM, e2b.LINEAR_HH, e2b.ADDITIVE_HH, e2b.LINEAR)}
    squared, percent = {}, {}
    for m, f in methods.items():
        error = f.reshape(n_days, e2b.PER_DAY) - actual
        squared[m], percent[m] = (error ** 2).sum(axis=1), (np.abs(error) / actual).sum(axis=1) * 100

    rng = np.random.default_rng(SEED)              # the same block resamples as in E2b
    boot = {m: {"mape": np.empty(N_BOOTSTRAP), "rmse": np.empty(N_BOOTSTRAP)} for m in methods}
    for b in range(N_BOOTSTRAP):
        days = block_bootstrap_indices(n_days, e2b.BLOCK_DAYS, rng)
        for m in methods:
            boot[m]["mape"][b], boot[m]["rmse"][b] = e2b.mape(percent[m], days), e2b.rmse(squared[m], days)
    all_days = np.arange(n_days)
    values = {m: {"mape": e2b.mape(percent[m], all_days), "rmse": e2b.rmse(squared[m], all_days)} for m in methods}

    results = pd.DataFrame([with_intervals(NETWORK, values[NETWORK], boot[NETWORK])]).rename(columns={"model": "method"})
    gaps = []
    for other in (e2b.GBM, e2b.LINEAR_HH, e2b.ADDITIVE_HH, e2b.LINEAR):
        row = {"comparison": f"{NETWORK} minus {other}"}
        for m in ("mape", "rmse"):
            low, high = percentile_interval(boot[NETWORK][m] - boot[other][m])
            row.update({f"{m}_gap": values[NETWORK][m] - values[other][m], f"{m}_gap_low": low, f"{m}_gap_high": high})
        gaps.append(row)
    lines = ["== E2b: neural network ==", f"chosen on the last {e2b.VALIDATION_DAYS} days of 2013: "
             f"hidden layers {hidden}, alpha {alpha}",
             "validation RMSE of the six candidates: "
             + ", ".join(f"{h} alpha {a}: {s:.1f}" for (h, a), s in validation.items())]
    return results, pd.DataFrame(gaps), lines


def main():
    # Hide convergence and column-name warnings, so that the printed tables stay readable.
    warnings.filterwarnings("ignore")
    e1_results, e1_gaps, e1_lines = e1_network()
    e1_results.round(6).to_csv(OUTPUT_DIR / "nn_e1_results.csv", index=False)
    e1_gaps.round(6).to_csv(OUTPUT_DIR / "nn_e1_gaps.csv", index=False)
    e2b_results, e2b_gaps, e2b_lines = e2b_network()
    e2b_results.round(4).to_csv(OUTPUT_DIR / "nn_e2b_results.csv", index=False)
    e2b_gaps.round(4).to_csv(OUTPUT_DIR / "nn_e2b_gaps.csv", index=False)
    (OUTPUT_DIR / "nn_models.txt").write_text("\n".join(e1_lines + [""] + e2b_lines) + "\n", encoding="utf-8")

    pd.set_option("display.width", 200)
    for title, table in (("E1, results", e1_results), ("E1, gaps (AUC, accuracy: positive = network better)", e1_gaps),
                         ("E2b, results (MAPE in %, RMSE in MWh)", e2b_results),
                         ("E2b, gaps (negative = network better)", e2b_gaps)):
        print(f"\n{title}\n{table.round(4).to_string(index=False)}")
    print("\n" + "\n".join(e1_lines + e2b_lines))


if __name__ == "__main__":
    main()
