"""Experiment 4 (fidelity, added after the oral presentation): are post-hoc explanations faithful?

Rudin's first claim is that an explanation of a black box cannot be fully
faithful to it. We take the 50 equally accurate gradient boostings of E3 (same
data, same split, same models) and measure how often two common kinds of
post-hoc explanation say what the black box does:

- a global surrogate: a readable model (a tree of depth 3, or a logistic
  regression) trained to imitate the yes/no decisions of the black box on the
  training data, then compared with it on the test people;
- a local surrogate built as LIME does when continuous inputs are not
  discretised (Ribeiro et al., 2016), the setting used by Slack et al. (2020):
  points drawn around the data, weighted by their closeness to the person, and
  a weighted ridge regression of the black-box risk on them. As in LIME, the
  main variable of a person is the one with the largest absolute coefficient.

The `lime` package is not used: its tabular method with continuous inputs comes
down to the few lines of `lime_style`, which avoids one more dependency.

Run:  python src/e4_fidelity.py   (5 to 10 minutes; trains the 200 candidates of E3 again)
Writes outputs/e4_fidelity.csv.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import N_BOOTSTRAP, OUTPUT_DIR, SEED, bootstrap_indices
from data import COMPAS_FEATURES, load_compas
from e3_rashomon import (DECISION_THRESHOLD, NEAR_THRESHOLD, TEST_SHARE, central_95, explain_all,
                         keep_equally_accurate, train_boostings)

N_LIME_SAMPLES = 5000
N_AROUND_SAMPLES = 1000   # draws per person when they are centred on the person (a model predicts them all)


def lime_style(model, X_train, X_test, seed):
    """Local linear surrogate of `model` for every test person, as LIME builds it for continuous inputs.

    LIME draws each input from a normal law with the mean and standard
    deviation of the training data, independently of the person explained; only
    the weights depend on the person (LIME's default kernel, the square root of
    exp(-d^2 / w^2) with w = 0.75 times the square root of the number of inputs,
    on standardised inputs). The draws are therefore shared by all people, which
    lets us fit every surrogate at once. Returns, per person, the surrogate's
    risk at the person and its coefficients (LIME's weights).
    """
    rng = np.random.default_rng(seed)
    mean, std = X_train.mean().to_numpy(), X_train.std(ddof=0).to_numpy()
    z = rng.standard_normal((N_LIME_SAMPLES, len(mean)))            # standardised draws
    target = model.predict_proba(pd.DataFrame(z * std + mean, columns=X_train.columns))[:, 1]
    x = (X_test.to_numpy() - mean) / std                            # (people, inputs)
    width = 0.75 * np.sqrt(len(mean))
    # Squared distances written as |x|^2 + |z|^2 - 2 x.z, so that no (people, draws, inputs) array is built.
    distance2 = (x ** 2).sum(axis=1)[:, None] + (z ** 2).sum(axis=1)[None, :] - 2 * x @ z.T
    weights = np.sqrt(np.exp(-distance2 / width ** 2))                            # (people, draws)

    # Weighted ridge regression with penalty 1 on the coefficients, not on the
    # intercept (as scikit-learn's Ridge, which LIME uses), solved for all people at once.
    design = np.hstack([np.ones((len(z), 1)), z])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    gram = np.einsum("pn,ni,nj->pij", weights, design, design, optimize=True) + penalty
    right = np.einsum("pn,ni,n->pi", weights, design, target)
    coef = np.linalg.solve(gram, right[:, :, None])[:, :, 0]
    local_risk = coef[:, 0] + (coef[:, 1:] * x).sum(axis=1)
    return local_risk, coef[:, 1:]


def lime_around(model, X_train, X_test, seed, width_factor=0.75):
    """The same surrogate with LIME's option sample_around_instance=True (added after review).

    The draws are now centred on the person, with the standard deviations of
    the training data. The same standardised offsets are used for everyone, so
    the weights, which depend only on the offset, are shared; the risk of the
    surrogate at the person is its intercept in the offsets. Returns the same
    two arrays as lime_style.
    """
    rng = np.random.default_rng(seed)
    mean, std = X_train.mean().to_numpy(), X_train.std(ddof=0).to_numpy()
    offsets = rng.standard_normal((N_AROUND_SAMPLES, len(mean)))
    x = X_test.to_numpy()
    points = (x[:, None, :] + offsets[None, :, :] * std).reshape(-1, len(mean))
    target = model.predict_proba(pd.DataFrame(points, columns=X_train.columns))[:, 1].reshape(len(x), -1)
    width = width_factor * np.sqrt(len(mean))
    weights = np.sqrt(np.exp(-(offsets ** 2).sum(axis=1) / width ** 2))
    design = np.hstack([np.ones((len(offsets), 1)), offsets])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    gram = design.T @ (weights[:, None] * design) + penalty
    coef = np.linalg.solve(gram, design.T @ (weights[:, None] * target.T)).T     # (people, 1 + inputs)
    return coef[:, 0], coef[:, 1:]


def global_surrogates(model, X_train, X_test):
    """Train two readable models on the black box's own decisions; return their test decisions."""
    imitated = model.predict_proba(X_train)[:, 1] >= DECISION_THRESHOLD
    tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X_train, imitated)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="liblinear",
                                                                  intercept_scaling=1000, random_state=SEED))
    logistic.fit(X_train, imitated)
    return tree.predict(X_test).astype(bool), logistic.predict(X_test).astype(bool)


def main():
    warnings.filterwarnings("ignore")
    OUTPUT_DIR.mkdir(exist_ok=True)

    # The 50 black boxes of E3: same split, same random draws, same models.
    rng = np.random.default_rng(SEED)
    data = load_compas()
    X, y = data[COMPAS_FEATURES], data["two_year_recid"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=SEED)
    candidates = train_boostings(rng, X_train, y_train, X_test, y_test)
    _, _, kept = keep_equally_accurate(candidates, rng)
    models = [candidates[i][1] for i in kept]
    probas = np.array([candidates[i][2] for i in kept])               # (models, people)
    _, _, _, shap_top = explain_all(models, X_test)                   # main variable by exact SHAP

    decisions = probas >= DECISION_THRESHOLD
    per_person = {name: [] for name in (
        "tree of depth 3 imitating the black box: same yes/no decision",
        "logistic regression imitating the black box: same yes/no decision",
        "LIME-style surrogate: risk on the same side of 0.5 as the black box",
        "LIME-style surrogate: same main variable as exact SHAP",
        "LIME-style surrogate: same main variable with another random sample",
        "black box: predicts a new arrest",
        "LIME-style surrogate: predicts a new arrest",
        "LIME-style surrogate, draws around the person: risk on the same side of 0.5 as the black box",
        "LIME-style surrogate, draws around the person: same main variable as exact SHAP",
        "LIME-style surrogate, draws around the person: predicts a new arrest",
        "LIME-style surrogate, points around the person, kernel three times narrower: risk on the same side of 0.5 as the black box",
        "LIME-style surrogate, points around the person, kernel three times narrower: same main variable as exact SHAP",
        "LIME-style surrogate, points around the person, kernel three times narrower: predicts a new arrest")}
    names = list(per_person)
    for m, model in enumerate(models):
        tree, logistic = global_surrogates(model, X_train, X_test)
        local_risk, weights = lime_style(model, X_train, X_test, seed=SEED + m)
        _, weights_again = lime_style(model, X_train, X_test, seed=SEED + 1000 + m)
        lime_top = np.abs(weights).argmax(axis=1)
        per_person[names[0]].append(tree == decisions[m])
        per_person[names[1]].append(logistic == decisions[m])
        per_person[names[2]].append((local_risk >= DECISION_THRESHOLD) == decisions[m])
        per_person[names[3]].append(lime_top == shap_top[m])
        per_person[names[4]].append(lime_top == np.abs(weights_again).argmax(axis=1))
        per_person[names[5]].append(decisions[m])
        per_person[names[6]].append(local_risk >= DECISION_THRESHOLD)
        around_risk, around_weights = lime_around(model, X_train, X_test, seed=SEED + 2000 + m)
        per_person[names[7]].append((around_risk >= DECISION_THRESHOLD) == decisions[m])
        per_person[names[8]].append(np.abs(around_weights).argmax(axis=1) == shap_top[m])
        per_person[names[9]].append(around_risk >= DECISION_THRESHOLD)
        # Sensitivity to LIME's kernel width (added after review): a third of the default. With draws
        # spread over the data, so narrow a kernel leaves some people with no point nearby, so the
        # draws are centred on the person here.
        narrow_risk, narrow_weights = lime_around(model, X_train, X_test, seed=SEED + 3000 + m, width_factor=0.25)
        per_person[names[10]].append((narrow_risk >= DECISION_THRESHOLD) == decisions[m])
        per_person[names[11]].append(np.abs(narrow_weights).argmax(axis=1) == shap_top[m])
        per_person[names[12]].append(narrow_risk >= DECISION_THRESHOLD)

    # Each share is averaged over the 50 models; its interval resamples the people.
    people = bootstrap_indices(len(X_test), N_BOOTSTRAP, seed=SEED + 3)
    borderline = np.abs(probas.mean(axis=0) - DECISION_THRESHOLD) <= NEAR_THRESHOLD
    rows = []
    for name, values in per_person.items():
        values = np.array(values, dtype=float)                        # (models, people)
        by_person = values.mean(axis=0)
        low, high = central_95(by_person[people].mean(axis=1))
        rows.append({"measure": name, "value": by_person.mean(), "low": low, "high": high,
                     "lowest model": values.mean(axis=1).min(), "highest model": values.mean(axis=1).max(),
                     "value for people with a risk from 0.4 to 0.6": by_person[borderline].mean()})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(OUTPUT_DIR / "e4_fidelity.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(models)} black boxes, {len(X_test)} people, {borderline.mean():.1%} with a risk from 0.4 to 0.6")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
