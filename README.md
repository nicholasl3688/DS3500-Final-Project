# Treasury Yield Predictor

Predicts the probability that a US Treasury yield (2-year, 5-year or 10-year) will be **higher next month than this month**, using monthly macroeconomic data from FRED. A Streamlit app talks to a FastAPI server, which reads data from SQLite and runs scikit-learn models.

**Not financial advice.** On test months (2015 onward), the models beat a coin flip only modestly. See Results and limitations.

## How it works

```
FRED CSVs → SQLite (bond_yields, macro_monthly) → features → model
Streamlit  ⇄  FastAPI  ⇄  SQLite + models/*.joblib
```

1. `scripts/download_fred.py` downloads the FRED series into `raw_data/` (no API key needed).
2. `scripts/load_db.py` cleans them with our MP1 functions and loads them into `data/app.db`.
3. `src/features.py` builds one row per month. Macro data is shifted one month for publication lag. The target is 1 if next month's yield is higher.
4. `scripts/train.py` trains the 3 default models (one per bond), saves them to `models/`, and stores their scores and test-month predictions in SQLite.

**Default model:** scaled logistic regression on 6 features: last month's yield change, payroll change, 3-month unemployment change, 3-month Fed funds change, 3-month inflation change, and the curve slope (10-yr minus 2-yr). It trains on 1976–2014 and is tested on 2015 onward. During the test period it retrains every month on only earlier data (walk-forward). Months where the yield moved less than 0.10 are left out of training.

## Setup

Requires Python 3.14.

```bash
pip install -r requirements.txt
python -m scripts.download_fred   # download the data
python -m scripts.load_db         # load it into SQLite
python -m scripts.train           # train the 3 default models
```

## Run

Use two terminals:

```bash
uvicorn main:app --reload
streamlit run streamlit_app/Bond_Insights.py
```

The API runs at http://127.0.0.1:8000 (docs at `/docs`). To point Streamlit somewhere else, set `API_URL`.

## Tests

```bash
python -m pytest
```

## App pages

| Page | What you can do |
|---|---|
| Predict | Pick a saved model and month, and get the probability the yield rises |
| Model Lab | Choose a bond, model type, features, training years, tiny-move cutoff and retraining, then train, score and save a model |
| Compare Models | Compare saved models month by month |
| Track Record | See a model's test-month predictions vs. what happened, and its error over time |
| Saved Models | List every saved model with its scores and weights, and delete ones you don't need |

## Team contributions

| Member | Feature | Test |
|---|---|---|
| Nick | Model Lab and Saved Models | `tests/test_model_lab.py`: delete removes the model and its predictions; unknown id → 404; default model → 403 |
| Paul | Data pipeline (FRED download + SQLite load), Track Record, Compare Models | `tests/test_fred_pipeline.py`, `tests/test_track_record.py`, `tests/test_compare.py`: loading twice doesn't duplicate rows; bad model ids/dates return errors |
| Esteban | Predict: pick a saved model, bond and month, get the probability the yield rises, try what-if sliders, and save the result to `predictions` | `tests/test_predict.py`: good input returns a probability and saves it; unknown model → 404; bad month or bad slider name → 422 |

## Database tables

| Table | Holds |
|---|---|
| `bond_yields` | Monthly yields: GS2, GS5, GS10, BAA, AAA |
| `macro_monthly` | CPI, unemployment, Fed funds, industrial production, payrolls |
| `saved_models` | Settings, scores and weights for every model (ids 1–3 are the defaults) |
| `model_predictions` | One row per model per test month: probability, actual outcome, Brier |
| `predictions` | Predictions made on the Predict page |

## Results and limitations

| Bond | Test accuracy | Brier (coin flip = 0.25) |
|---|---|---|
| 2-year | 60.0% | 0.247 |
| 5-year | 56.4% | 0.248 |
| 10-year | 62.9% | 0.250 |

- About 140 test months is a small sample, so the gains over a coin flip are suggestive, not proven.
- The final features were chosen after seeing test results, so the test period isn't fully unseen.
- Shocks like COVID and surprise Fed moves aren't in the data.
- We also tested the 3-month and 30-year. The 30-year did worse than guessing, and the 3-month lost to a simple "same as last month" rule, so we left them out.
