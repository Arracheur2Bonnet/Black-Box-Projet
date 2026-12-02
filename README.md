# Black boxes, explainable AI, interpretable AI

Code for a course project on the debate opened by Rudin (2019), "Stop explaining
black box machine learning models for high stakes decisions and use interpretable
models instead".

## The question

Does an interpretable model cost accuracy, and can a post-hoc explanation of a
black box be trusted? We measure this on a high-stakes classification problem
and on two forecasting problems.

Two terms are used throughout:

- An **interpretable** model can be read directly, for example a short list of
  rules or a linear model with a few coefficients.
- An **explainable** model is a black box that comes with a second tool (such as
  SHAP) which summarises, after the fact, how much each input moved each of its
  predictions.

In this project a model counts as interpretable if it uses at most 10 variables
(linear model) or has a depth of at most 3 (decision tree). The additive models
of E2b go beyond this criterion; they are reported because Rudin (2019) counts
additive models as interpretable.

## The experiments

| | Question | Data | Models | Script | Run time |
|---|---|---|---|---|---|
| E1 | What does interpretability cost in accuracy? | COMPAS recidivism data (ProPublica) | Sparse logistic regression, small decision tree, gradient boosting | `src/e1_compas.py` | 2 to 3 min |
| E2a | Does the black box win at forecasting unemployment? | US unemployment rate 12 months ahead, FRED-MD panel of monthly macroeconomic series | Naive forecast, autoregressive model, sparse linear model, gradient boosting | `src/e2a_unemployment.py` | 1.5 to 3 min |
| E2b | Does the black box win at forecasting electricity demand? | Half-hourly electricity demand of Victoria (Australia), one day ahead | Naive forecast, linear regression, additive model, the same two fitted per half-hour, gradient boosting | `src/e2b_electricity.py` | 3 to 10 min |
| E3 | Do equally accurate models give the same explanation and the same decision? | Same as E1 | 50 gradient boosting models with nearly the same accuracy; as a control, logistic regressions drawn in two ways | `src/e3_rashomon.py` | 1 min |
| E4 | Do post-hoc explanations say what the black box does? (added after the oral) | Same as E3 | A tree and a logistic regression imitating each of the 50 boostings of E3; LIME without discretisation | `src/e4_fidelity.py` | 5 to 10 min |
| NN | Would a neural network do better than the gradient boosting? (added after the oral) | Same as E1 and E2b | Multilayer perceptron, same protocol | `src/neural_network.py` | 15 min |
| Check | Did the grid of E1 hold the black box back? (added after the oral) | Same as E1 | Gradient boosting with 20 settings, up to 2,000 trees | `src/e1_wider_grid.py` | 15 min |
| Check | Does our implementation of LIME match the `lime` package? (added after review) | Same as E4 | `lime` 0.2.0.1 on 10 black boxes and 300 people | `src/e4_lime_package.py` | 10 to 20 min |
| Check | Did the grid of E2b hold the black box back? (added after the oral) | Same as E2b | Gradient boosting with 16 settings, up to 4,000 trees | `src/e2b_wider_grid.py` | 15 to 30 min |

The protocol of each experiment and its limits are described in
[docs/methodology.md](docs/methodology.md). The result tables are in
[docs/results.md](docs/results.md).

## What we found

- **E1.** On the recidivism data, a logistic regression that uses 5 variables is
  almost as accurate as the gradient boosting: 0.674 against 0.683 of
  accuracy (gap 0.8 point, interval 0.1 to 1.6), 0.005 of AUC and 0.006 of
  Brier score. The two models give a different yes/no prediction to 506 of the
  6,172 people (8.2%), mostly people whose risk is close to 0.5. The rule list published by Rudin (2019)
  is as accurate as the COMPAS score (0.667 against 0.661).
- **E2a.** For unemployment 12 months ahead, the black box does not beat the
  readable models. Outside the Covid period, the lowest error comes from an
  autoregression on unemployment alone, but its lead over the other two models is not significant, and
  with the Covid period included it has the largest error.
- **E2b.** For electricity demand, the black box clearly beats the simplest
  readable models (2.9% of error against 5.1% for a linear regression with 9
  variables). Readable models fitted per half-hour, as in the load forecasting
  literature, come close: 3.2% for one linear regression per half-hour, which
  meets our criterion, and 3.0% for an additive model per half-hour, which goes
  beyond it and whose gap with the black box is not distinguishable from zero.
- **E3.** Fifty equally accurate black boxes agree on which variables matter
  overall. For one person, they sometimes disagree: for 23% of people, at
  least one of the 50 models gives a different yes/no prediction; between two
  models, 4.1%. Equally accurate logistic regressions also disagree: between two
  of them, for 4.2% of people, mostly people whose risk is close to 0.5, and the
  shares stay close for both families when the models must also be well
  calibrated. The instability comes from the multiplicity of good models, which
  readable models share. When the regressions all see every row, their
  explanations are steadier (same main variable in all 50 regressions for 82%
  of people, against 64% for the boostings); when each sees 50 to 90% of the
  rows, as each tree of a boosting does, the share is 65%.

- **E4 (added after the oral).** Post-hoc explanations that approximate a
  black box are not fully faithful to it. A tree of depth 3 trained to imitate
  each of the 50 boostings of E3 gives the same decision for 94% of people, but
  82% near the threshold; LIME puts the risk on the same side of 0.5 for 75%
  (whether its random points are spread over the data or centred on the
  person), almost always erring towards "new arrest", and names the same main
  variable as exact SHAP values for 61%.
- **Neural network (added after the oral).** On the recidivism data, a neural
  network does as well as the gradient boosting, not better. On electricity
  demand, the largest data set, it is the most accurate model (2.66% of error),
  0.56 point ahead of the regression per half-hour.

Taken together, interpretability cost little in our tests once the readable
model was built with the same care as the black box: 0.84 point of accuracy
on recidivism (95% interval 0.08 to 1.57), no detectable cost on unemployment, 0.3 point of error
on electricity (0.6 point, 17% of the readable model's error, against the
neural network); the black box found by
itself a structure that the readable model needed from domain knowledge. It is
for the black box to show its advantage, against a readable model built with
the same effort.

## Running the code

Python 3.11 is required.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS, Linux
pip install -r requirements.txt
python src/run_all.py           # every experiment and check, then the report figures (1 to 1.5 h)
```

Each script downloads its data if needed, prints its result tables and writes
its figure and result files in `outputs/`. Once the experiments have
run, `python src/report_figures.py` draws the figures of the written report
from these result files, in `outputs/report/`. The report uses the Archivo
typeface (free under the SIL Open Font License, from Google Fonts); to draw the
figures with it, pass the folder that contains its font files: `python src/report_figures.py --fonts <folder>`. Without it, the default
font of matplotlib is used and some labels may sit slightly differently. Every
random step uses the seed set in `src/common.py`, so two runs give the same
numbers.

Some models and comparisons were added after a review of the first results:
the two models per half-hour of E2b, the logistic-regression control of E3 and
the share of people whose prediction differs between two of its models, the
Brier score of E1 and its count of people who get a different answer, and the
comparison of the autoregression with the naive forecast in E2a, and the
sensitivity of E3 to the definition of "equally good". A later review found
that the logistic regressions penalised their intercept; they now leave it
almost free, which lowered the accuracy of the E1 regression from 0.683 to
0.674. These changes are marked as such in `docs/`.

## Repository layout

```
requirements.txt    pinned library versions
src/common.py       seed, folders, bootstrap helpers
src/data.py         download and preparation of the data sets
src/e*.py           one script per experiment
src/report_figures.py   figures of the written report
src/neural_network.py   neural network as a second black box (E1, E2b)
src/e4_fidelity.py      fidelity of post-hoc explanations (E4)
src/e4_lime_package.py  check of E4 against the lime package
src/e1_wider_grid.py    check of E1 with a wider grid for the gradient boosting
src/e2b_wider_grid.py   check of E2b with a wider grid for the gradient boosting
src/run_all.py      runs everything and prints the time of each step
docs/               methodology and results
report/             the written report (PDF)
slides/             the slide deck (HTML, open in a browser; PDF)
```

The data are not stored in this repository. The scripts download them into a
local `data/` folder and check each file against its SHA-256 fingerprint, given
in `src/data.py`, so that a moved or changed source is detected. The result
tables of our run are committed in `outputs/` (CSV and text files), so every
number of the report can be checked without running anything; the scripts
overwrite them with identical files. Figures are redrawn locally.

## Data sources

- COMPAS: file `compas-scores-two-years.csv` published by ProPublica with
  "How We Analyzed the COMPAS Recidivism Algorithm" (2016), read at a fixed
  commit of their repository.
- FRED-MD: monthly database of the Federal Reserve Bank of St. Louis (McCracken
  and Ng, 2016), release of September 2026.
- Electricity demand of Victoria: data set `vic_elec` of the R package
  tsibbledata, used in Hyndman and Athanasopoulos, "Forecasting: Principles and
  Practice" (3rd edition), read from the CSV copy of the skforecast project.
