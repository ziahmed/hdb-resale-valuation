# Cataria HDB Resale Valuation — Web App

A full-stack valuation tool wrapping the trained XGBoost model from `01_hdb_resale_price_prediction.ipynb`
(Section 7: Deployment). Agents/clients enter a flat's specs and get an instant price estimate with a
90% confidence interval, backed by ~883K historical resale transactions.

```
app/
├── backend/
│   ├── app.py            FastAPI service — /api/predict, /api/meta, /api/health
│   ├── predictor.py       HDBPricePredictor class (same logic as the notebook)
│   ├── requirements.txt
│   └── model/
│       └── hdb_resale_model.pkl   trained model bundle (copied from the notebook's model registry)
└── frontend/
    └── index.html          single-file app, no build step required
```

## Run locally

**1. Start the backend** (serves the model on port 8000):

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Confirm it's up: `curl http://127.0.0.1:8000/api/health` should return `{"status":"ok", ...}`.

**2. Serve the frontend** (any static file server works — it's a single HTML file):

```bash
cd frontend
python3 -m http.server 8080
```

Open `http://127.0.0.1:8080` in a browser. The frontend calls the backend at `http://127.0.0.1:8000`
by default (see `API_BASE` near the top of the `<script>` tag in `index.html`).

## How it works

- On load, the frontend calls `GET /api/meta` to populate the Town / Flat Type / Flat Model dropdowns
  directly from the categories the model was actually trained on — so the UI can never submit a value
  the model doesn't recognize.
- The user enters lease commencement year + valuation date instead of remaining lease directly; the
  frontend derives `flat_age` and `remaining_lease_years` client-side (same formula as Section 3 of the
  notebook) before calling `POST /api/predict`.
- The backend validates every field server-side too (via `HDBPricePredictor._validate`), so a request
  from anywhere — not just this frontend — gets the same input guardrails.
- The lease-decay gauge is the one visual specific to HDB flats: it shows remaining lease as a fraction
  of the full 99-year term, color-coded (green → amber → rust as lease runs down), since that's the
  factor that makes HDB valuation different from freehold private property.

## Updating the model

When you retrain in the notebook (Section 8 recommends a 6-month cadence), a new versioned bundle is
saved to `artifacts/model_registry/hdb_resale_xgb_v1_<date>.pkl`. To deploy a refresh:

```bash
cp artifacts/model_registry/hdb_resale_xgb_v1_<new-date>.pkl app/backend/model/hdb_resale_model.pkl
```

Restart the backend. No frontend changes needed — dropdowns and ranges refresh automatically from
`/api/meta` since they're read from the new bundle's stored metadata, not hardcoded.

## Deploying to the cloud (Render)

### Option A — Blueprint (recommended, one click)

This repo includes a `render.yaml` at its root that defines both services together, wires the
frontend to call the backend's actual deployed URL automatically, and restricts the backend's CORS
to that frontend origin — no manual URL copying required.

1. Push this repo to GitHub (if you haven't already).
2. In the [Render Dashboard](https://dashboard.render.com), click **New > Blueprint**.
3. Select this repo. Render reads `render.yaml` and shows both services (`cataria-hdb-backend`,
   `cataria-hdb-frontend`) for you to review, then **Apply**.
4. Wait for both to finish deploying (the backend build runs `git lfs pull` defensively before
   installing dependencies, in case Render's clone only fetched the LFS pointer file — worth
   checking the build logs the first time to confirm the actual 29MB model came through, not
   just a pointer).

Both are on Render's **free** tier by default (set explicitly in `render.yaml`, since Render
defaults to a paid `starter` plan otherwise). The backend will spin down after 15 minutes of
inactivity and take ~30-60s to wake on the next request — fine for internal/occasional use; upgrade
its plan in the Render Dashboard if that cold start becomes a problem.

### Option B — Manual (two separate services)

If you'd rather configure things by hand or don't want to use Blueprints:

- **Backend** → Render Web Service. Root directory: `app/backend`. Build command:
  `pip install -r requirements.txt`. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`.
- **Frontend** → Render Static Site. Root directory: `app/frontend`. Publish directory: `.`

With this path, you'll need to manually: set `API_BASE_PLACEHOLDER` in `index.html` to your
deployed backend's actual URL before/after deploying (or replace it with a hardcoded value), and
set `allow_origins` in `backend/app.py` to your frontend's actual domain instead of relying on the
`FRONTEND_ORIGIN` env var (which only gets populated automatically via the Blueprint's
`fromService` reference).

## Known limitations (carried over from the notebook)

- **Model accuracy degrades with time since training** (Section 6 found MAPE climbing from ~4% to ~19%
  over 4 years post-cutoff) — the `/api/meta` MAPE figure shown in the UI reflects test-set performance
  at time of training, not a live/current accuracy number. Retrain on the recommended cadence.
- **Prediction intervals use a constant residual spread**, not per-prediction uncertainty. Treat the
  interval as a rough band, not a statistically tight confidence interval.
- **No geocoding** — the model uses `town` only, not exact address/proximity to MRT. Two flats in the
  same town with very different locations get the same location-based adjustment.
- This tool has no authentication or rate-limiting — fine for internal/local use, but add both before
  exposing the backend publicly.
