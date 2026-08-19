# HDB Resale Price Prediction — Cataria Property Solutions

Machine learning system for predicting HDB resale flat prices in Singapore, built end-to-end: data
cleaning through a deployed valuation web app. Built for Cataria Property Solutions, a (fictional)
HDB resale specialist firm, as a project brief exercise.

## What's in this repo

```
├── notebook/
│   └── 01_hdb_resale_price_prediction.ipynb   Full pipeline: EDA → cleaning → modeling →
│                                                tuning → evaluation → deployment → monitoring
├── scripts/
│   ├── fetch_hdb_data.py       Live data.gov.sg API fetcher (see below)
│   └── test_fetch_hdb_data.py   Logic tests for the fetcher (mocked, no network needed)
└── app/
    ├── backend/     FastAPI service serving the trained model
    ├── frontend/     Single-page valuation tool (index.html, no build step)
    └── README.md     App-specific setup & deployment instructions
```

## The pipeline (notebook)

Source data: ~984K HDB resale transactions (1990–2026), merged from 5 files published on
[data.gov.sg](https://data.gov.sg/collections/189/view). Not included in this repo (see below) —
download separately and place under `notebook/data/`.

1. **EDA** — price trends, categorical/numeric distributions, correlation checks
2. **Cleaning & feature engineering** — standardizes inconsistent category labels across the 5 source
   files, parses `storey_range`/`remaining_lease` into numeric features, derives `flat_age`, and splits
   train/test **by time** (not randomly) so evaluation reflects real deployment conditions
3. **Modeling** — Linear Regression baseline vs. Random Forest, XGBoost, LightGBM
4. **Hyperparameter tuning** — RandomizedSearchCV on the top two candidates
5. **Evaluation** — feature importance, SHAP, segment-level error analysis
6. **Deployment** — versioned model registry + a validated inference wrapper (`HDBPricePredictor`)
7. **Monitoring** — PSI-based drift detection and concrete retraining triggers

**Headline finding:** hyperparameter tuning barely moved accuracy. The dominant error source is
**temporal drift** — test-period MAPE climbs from ~4% to ~19% the further a transaction falls past the
training cutoff, driven by Singapore's 2023–2026 price run-up. This is why Section 8 recommends a
6-month retraining cadence rather than chasing further model tuning.

## The app

A working valuation tool built on top of the notebook's final model — see [`app/README.md`](app/README.md)
for setup and deployment instructions. Quick start:

```bash
# backend
cd app/backend && pip install -r requirements.txt && uvicorn app:app --reload --port 8000

# frontend (separate terminal)
cd app/frontend && python3 -m http.server 8080
```

Then open `http://127.0.0.1:8080`.

## Getting the data

The notebook fetches data.gov.sg **live via their API** by default (`scripts/fetch_hdb_data.py`) —
no manual CSV download needed. The four pre-2017 datasets are historical/frozen (HDB doesn't revise
them), so they're cached locally under `notebook/data/` after the first fetch; the 2017-onwards
dataset is fetched fresh every run, since HDB updates it continuously.

If the API is unreachable (offline, data.gov.sg down, or a network that blocks the domain — this
happens in some sandboxed/corporate environments), the notebook automatically falls back to reading
whatever CSVs are already present in `notebook/data/`. To fetch manually instead:

```bash
cd scripts && pip install -r requirements.txt
python fetch_hdb_data.py --data-dir ../notebook/data
```

Run `python fetch_hdb_data.py --help` for options (e.g. `--force-refresh` to ignore the cache).
The underlying API is documented at
[guide.data.gov.sg](https://guide.data.gov.sg/developer-guide/dataset-apis/search-and-filter-within-dataset).

## Model artifacts & Git LFS

The trained model bundle (`app/backend/model/hdb_resale_model.pkl`, ~28MB) is tracked via
[Git LFS](https://git-lfs.com). Run `git lfs install` once after cloning, before pulling, so the actual
binary comes down instead of a pointer file.

## Tech stack

Python, pandas, scikit-learn, XGBoost, LightGBM, SHAP · FastAPI · vanilla HTML/CSS/JS
