"""Check of E4 (added after review): does the `lime` package give the same results as our implementation?

E4 builds LIME's local surrogate in a few lines (src/e4_fidelity.py). Here the
package itself (lime 0.2.0.1, LimeTabularExplainer with discretize_continuous=False,
the setting of E4) explains the first 10 of the 50 black boxes of E3 for 300
test people drawn at random, and both versions are compared: share of people
put on the same side of 0.5 as the black box, same main variable as exact
SHAP, and agreement between the two versions.

Run:  python src/e4_lime_package.py   (about 10 to 20 minutes)
Writes outputs/e4_lime_package.csv.
"""

import warnings

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

from common import OUTPUT_DIR, SEED
from data import COMPAS_FEATURES, load_compas
from e3_rashomon import DECISION_THRESHOLD, TEST_SHARE, explain_all, keep_equally_accurate, train_boostings
from e4_fidelity import N_LIME_SAMPLES, lime_style

N_MODELS = 10
N_PEOPLE = 300


def main():
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED)
    data = load_compas()
    X, y = data[COMPAS_FEATURES], data["two_year_recid"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=SEED)
    candidates = train_boostings(rng, X_train, y_train, X_test, y_test)
    _, _, kept = keep_equally_accurate(candidates, rng)
    models = [candidates[i][1] for i in kept][:N_MODELS]
    _, _, _, shap_top = explain_all(models, X_test)
    people = np.sort(np.random.default_rng(SEED + 4).choice(len(X_test), size=N_PEOPLE, replace=False))

    rows = []
    for m, model in enumerate(models):
        decision = model.predict_proba(X_test)[:, 1][people] >= DECISION_THRESHOLD
        ours_risk, ours_weights = lime_style(model, X_train, X_test, seed=SEED + m)   # the draws of E4
        ours_risk, ours_top = ours_risk[people], np.abs(ours_weights[people]).argmax(axis=1)

        explainer = LimeTabularExplainer(X_train.to_numpy(float), feature_names=COMPAS_FEATURES, mode="classification",
                                         discretize_continuous=False, random_state=SEED + m)
        predict = lambda rows_: model.predict_proba(pd.DataFrame(rows_, columns=COMPAS_FEATURES))
        package_risk, package_top = np.empty(N_PEOPLE), np.empty(N_PEOPLE, dtype=int)
        for k, j in enumerate(people):
            explanation = explainer.explain_instance(X_test.iloc[j].to_numpy(float), predict, labels=(1,),
                                                     num_features=len(COMPAS_FEATURES), num_samples=N_LIME_SAMPLES)
            package_risk[k] = explanation.local_pred[0]
            package_top[k] = explanation.as_map()[1][0][0]     # largest absolute weight first

        rows.append({
            "black box": m + 1,
            "package: same side of 0.5 as the black box": np.mean((package_risk >= DECISION_THRESHOLD) == decision),
            "ours: same side of 0.5 as the black box": np.mean((ours_risk >= DECISION_THRESHOLD) == decision),
            "package and ours: same side of 0.5": np.mean((package_risk >= DECISION_THRESHOLD) == (ours_risk >= DECISION_THRESHOLD)),
            "package: same main variable as exact SHAP": np.mean(package_top == shap_top[m][people]),
            "ours: same main variable as exact SHAP": np.mean(ours_top == shap_top[m][people]),
            "package and ours: same main variable": np.mean(package_top == ours_top),
            "package: predicts a new arrest": np.mean(package_risk >= DECISION_THRESHOLD),
            "ours: predicts a new arrest": np.mean(ours_risk >= DECISION_THRESHOLD),
        })
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table.loc[len(table)] = {"black box": "mean", **table.drop(columns="black box").mean().to_dict()}
    table.round(4).to_csv(OUTPUT_DIR / "e4_lime_package.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
