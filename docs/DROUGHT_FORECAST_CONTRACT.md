# Experimental SPEI Drought Forecast HTTP Contract & Promotion Criteria

**Service:** [`backend/services/drought_forecast_service.py`](../backend/services/drought_forecast_service.py)
**Model selection status:** **Model-agnostic deployer-supplied contract** (`license to be confirmed by deployer`)
**Current production status:** `not_configured` (endpoint unset; current SPEI/soil-moisture rule check remains `primary_predictor.drought`)

---

## 1. Hugging Face Model Discovery Finding (Read-Only, Dec 2026)

No verified, well-documented global SPEI-3 / SPEI-6 meteorological forecaster was found on Hugging Face:

| Model ID | License | Gated / Inference | Weights | Assessment |
|---|---|---|---|---|
| `Nebiyu7/beetle-drought-prediction` | `mit` | `False` / `None` | `best_beetle_model.keras` (`111 MB`) | **Rejected** — Imageomics HDR-SMood Challenge model that predicts SPEI from **anatomical beetle specimen images + ecological metadata**, not meteorological/satellite forecasts at `(lat, lon)`. |
| `Vikctor/Drought_Prediction_Model` | `mit` | `False` / `None` | `drought_occurrence_model.joblib` (`56.5 MB`), `drought_severity_model.joblib` (`66.3 MB`) | **Rejected** — `24`-byte README; zero feature schema, target horizon, region, or validation metrics documented. |
| `antra04/agri-drought-ai-models` | `None` | `False` / `None` | RF/Ridge `.pkl`/`.joblib` (~`231 MB`) | **Rejected** — missing license and missing README. |
| `hbui/Drought_Vulnerability_Assessment` | `afl-3.0` | `False` / `None` | `final_model.joblib` (`262 KB`) | **Rejected** — classifies public water system vulnerability, not SPEI drought forecasting. |
| `abitesfa/Drought-prediction-using-satellite-imagery` | `None` | `False` / `None` | none | **Rejected** — no license, no weights, stub README. |
| `zzcyy/DroughtRank-weights` | `mit` | `False` / `None` | `true_esm_bagging_eq_final.pt` (`9.9 MB`) | **Rejected** — undocumented `21`-byte README. |
| `mehmetalicelikk01/Drought` | `openrail` | `False` / `None` | none | **Rejected** — no weights, `29`-byte README. |

Accordingly, ORION keeps `source: "drought_forecaster_experimental"` decoupled behind an Option A HTTP contract. Any deployer connecting a seasonal SPEI-3/SPEI-6 service must confirm and document the backing model's license (**license to be confirmed by deployer**).

---

## 2. Optional Environment Variables

| Variable | Required? | Purpose |
|---|---|---|
| `DROUGHT_FORECAST_ENDPOINT` | No | HTTPS URL of the external SPEI drought forecast inference endpoint. When unset or blank, ORION returns `status="not_configured"` immediately with zero network calls. |
| `DROUGHT_FORECAST_TOKEN` | No | Optional bearer token sent as `Authorization: Bearer <token>`. Never logged or echoed. |

Neither variable is required for startup, CI, or Render deployment.

---

## 3. HTTP Request Contract

- **Method:** `POST`
- **URL:** `${DROUGHT_FORECAST_ENDPOINT}`
- **Headers:**
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `Authorization: Bearer ${DROUGHT_FORECAST_TOKEN}` *(only when `DROUGHT_FORECAST_TOKEN` is set)*
- **Timeout:** capped at `<= 6.0` seconds (`DROUGHT_FORECAST_MAX_TIMEOUT_SECONDS = 6.0`).
- **Body:**
  ```json
  {
    "lat": 20.2961,
    "lon": 85.8245,
    "horizon_days": 90
  }
  ```
  *(`horizon_days` is optional, valid range `1..180` covering SPEI-1 / SPEI-3 / SPEI-6 lead times.)*

---

## 4. Upstream HTTP 200 Response Schema & Honesty Rules

Upstream returns a JSON object (`dict`). Example response:

```json
{
  "status": "ok",
  "confidence": "high",
  "forecast_horizon_days": 90,
  "probability": 0.68,
  "data": {
    "spei_3_forecast": -1.35,
    "drought_class": "MODERATE"
  }
}
```

### Normalized Output Returned by ORION

```json
{
  "source": "drought_forecaster_experimental",
  "experimental": true,
  "status": "ok",
  "confidence": "low",
  "has_probability": true,
  "forecast_horizon_days": 90,
  "data": {
    "spei_3_forecast": -1.35,
    "drought_class": "MODERATE"
  },
  "note": "Experimental SPEI drought forecast — not a replacement for the current SPEI/soil-moisture rule check."
}
```

### Honesty Rules
- **No uncalibrated probabilities exposed:** `has_probability` records whether upstream sent a finite numeric `probability`, while raw `probability` keys are stripped from normalized output until promotion criteria pass.
- **No fabricated SPEI values:** ORION never synthesizes point `spei_3_forecast` / `spei_6_forecast` values that were not returned by the upstream endpoint.
- **Confidence cap:** while `experimental: true`, upstream `"high"` or `"medium"` confidence is capped at `"low"`. Valid values stay inside `{"high", "medium", "low", "unavailable"}`.
- **Additive only:** attached as top-level sibling `predictions["drought_forecast"]` so `primary_predictor.drought` (`SPEI (Open-Meteo) / soil-moisture rule (experimental)`), all existing siblings, and the 8-hazard contract tests remain completely untouched.

---

## 5. Status Semantics, Caching & Circuit Breaker

| `status` | Meaning |
|---|---|
| `not_configured` | `DROUGHT_FORECAST_ENDPOINT` is unset/empty. Immediate return; no HTTP call; breaker untouched. |
| `ok` | HTTP 200 JSON object normalized. Cached **15 min** (`OrderedDict` LRU, max 200, keyed by `(lat, lon, horizon_days)`). |
| `unavailable` | Non-`"ok"` status, timeout, network error, HTTP 4xx/5xx, malformed/non-dict JSON, or open breaker. Negative-cached **5 min**. |

- **Circuit breaker:** `"drought_forecast"` (`failure_threshold=2`, `cooldown_seconds=180s`). Never propagates exceptions to `/api/predict` or `/api/watchman`.
- **Standalone endpoint:** `GET /api/drought-forecast?lat=&lon=&horizon_days=` (rate-limited `20/minute`, validates `lat`/`lon` and `horizon_days` in `1..180` → `422`, scrubbed `503` on unexpected error).
- **Watchman `data_health.drought_forecast`:** maps `ok` → `"ok"`, `not_configured` → `"not_configured"`, anything else → `"unavailable"`.

---

## 6. Offline Validation & Promotion Criteria

Run [`scripts/validate_drought_forecast.py`](../scripts/validate_drought_forecast.py) against chronologically ordered, real SPEI-3 / SPEI-6 hindcasts before ever removing `experimental: true`:

```bash
python scripts/validate_drought_forecast.py --fixtures path/to/real_events.json --strict
```

| Criterion | Threshold |
|---|---|
| `real_historical_data` | Must use real labeled hindcasts (synthetic smoke fixtures always FAIL promotion) |
| `min_test_positives` | `>= 30` (temporal test split, later dates only) |
| `max_mae` | `<= 0.65` (when SPEI pairs provided) |
| `max_rmse` | `<= 0.85` (when SPEI pairs provided) |
| `min_anomaly_corr` | `>= 0.55` (Pearson correlation when SPEI pairs provided) |
| `min_f1` | `>= 0.65` (drought class `SPEI <= -1.0`) |
| `min_precision` | `>= 0.55` |
| `min_recall` | `>= 0.65` |
| `max_false_alarm_rate` | `<= 0.15` |
| `max_brier_score` | `<= 0.18` (when `probability` provided) |
