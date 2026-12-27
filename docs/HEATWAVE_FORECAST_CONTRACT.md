# Multi-Horizon Heatwave Forecast HTTP Contract & Promotion Criteria

**Service:** [`backend/services/heatwave_forecast_service.py`](../backend/services/heatwave_forecast_service.py)
**Model reference chosen:** `hsilvosa/climate-spatiotemporal-forecaster` (verified via Hugging Face API: `gated: false`, `license: apache-2.0`, `inference: None`; `model.safetensors` `2,223,912` B / `climate_forecaster.onnx` `2,316,201` B / `pytorch_model.bin` `2,240,424` B; trained on NOAA GHCN-Daily, 1–14 day multi-horizon)
**Author-reported global benchmark (from HF model card):**
- `TMAX` 14-day MAE: `2.694 °C` (1-day `2.397 °C`, 7-day `2.734 °C`)
- Heatwave Alert (EHF): **F1 = `0.4099`**, ROC-AUC = `0.7701` *(below ORION's `0.65` F1 promotion bar — stays `experimental: true`)*
**Other HF models assessed:**
- `hamna-ali-khan/heatwave-ai-karachi` (`license: other`, `gated: false`, `inference: None`, regional single-city tabular classifier)
- `leekihye/jeonbuk-heatwave-predictor` (`license: None`, `gated: false`, `inference: None`, regional single-province model)
- `MCTEEKUNG123/Heatwave-AI` (`license: None`, `gated: false`, `inference: None`, undocumented)
- `prithivMLmods/Qwen-Image-2.1-Heatwave` / `John6666/heatwave-v10-sdxl` (unrelated image generation models)
**Current production status:** `not_configured` (endpoint unset; rule-based heat index check remains `primary_predictor.heatwave`)

---

## 1. Architecture & Responsibility Split (Option A)

Although the weights themselves are small (`~2.2 MB`), `ClimateSpatiotemporalNet` requires a continuous 30-day historical daily input window (`TMAX`, `TMIN`, `PRCP`) plus PyTorch/ONNX runtime dependencies. To keep ORION's runtime lean and free of unvalidated regional bundles, ORION calls an optional external inference endpoint over plain HTTP (`requests`, zero new dependencies).

- **ORION (in-repo):** sends `{"lat", "lon"}` (plus optional `horizon_days` in `1..14`), enforces timeout/cache/circuit-breaker, strips uncalibrated `probability` keys, caps experimental confidence at `"low"`, and surfaces `predictions["heatwave_forecast"]` + `GET /api/heatwave-forecast` + Watchman `data_health.heatwave_forecast`.
- **External endpoint (deployer-hosted):** owns 30-day input history assembly and multi-horizon inference.

---

## 2. Optional Environment Variables

| Variable | Required? | Purpose |
|---|---|---|
| `HEATWAVE_FORECAST_ENDPOINT` | No | HTTPS URL of the external heatwave forecast inference endpoint. When unset or blank, ORION returns `status="not_configured"` immediately with zero network calls. |
| `HEATWAVE_FORECAST_TOKEN` | No | Optional bearer token sent as `Authorization: Bearer <token>`. Never logged or echoed. |

Neither variable is required for startup, CI, or Render deployment.

---

## 3. HTTP Request Contract

- **Method:** `POST`
- **URL:** `${HEATWAVE_FORECAST_ENDPOINT}`
- **Headers:**
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `Authorization: Bearer ${HEATWAVE_FORECAST_TOKEN}` *(only when `HEATWAVE_FORECAST_TOKEN` is set)*
- **Timeout:** capped at `<= 6.0` seconds (`HEATWAVE_FORECAST_MAX_TIMEOUT_SECONDS = 6.0`).
- **Body:**
  ```json
  {
    "lat": 20.2961,
    "lon": 85.8245,
    "horizon_days": 7
  }
  ```
  *(`horizon_days` is omitted when not requested.)*

---

## 4. Upstream HTTP 200 Response Schema & Honesty Rules

Upstream returns a JSON object (`dict`). Example response:

```json
{
  "status": "ok",
  "confidence": "high",
  "forecast_horizon_days": 7,
  "probability": 0.72,
  "data": {
    "tmax_p50_c": 42.3,
    "tmax_p90_c": 45.1,
    "ehf_alert": true
  }
}
```

### Normalized Output Returned by ORION

```json
{
  "source": "heatwave_forecaster_experimental",
  "experimental": true,
  "status": "ok",
  "confidence": "low",
  "has_probability": true,
  "forecast_horizon_days": 7,
  "data": {
    "tmax_p50_c": 42.3,
    "tmax_p90_c": 45.1,
    "ehf_alert": true
  },
  "note": "Experimental heatwave forecast — not a replacement for the rule-based heat index check."
}
```

### Honesty Rules
- **No uncalibrated probabilities exposed:** `has_probability` records whether upstream sent a finite numeric `probability`, while raw `probability` keys are stripped from normalized output until promotion criteria pass.
- **Confidence cap:** while `experimental: true`, upstream `"high"` or `"medium"` confidence is capped at `"low"`. Valid values stay inside `{"high", "medium", "low", "unavailable"}`.
- **Additive only:** attached as top-level sibling `predictions["heatwave_forecast"]` so `primary_predictor.heatwave` (`Rule engine — heat index (experimental)`), existing flood/fire/landslide siblings, and the 8-hazard contract tests remain completely untouched.

---

## 5. Status Semantics, Caching & Circuit Breaker

| `status` | Meaning |
|---|---|
| `not_configured` | `HEATWAVE_FORECAST_ENDPOINT` is unset/empty. Immediate return; no HTTP call; breaker untouched. |
| `ok` | HTTP 200 JSON object normalized. Cached **15 min** (`OrderedDict` LRU, max 200, keyed by `(lat, lon, horizon_days)`). |
| `unavailable` | Non-`"ok"` status, timeout, network error, HTTP 4xx/5xx, malformed/non-dict JSON, or open breaker. Negative-cached **5 min**. |

- **Circuit breaker:** `"heatwave_forecast"` (`failure_threshold=2`, `cooldown_seconds=180s`). Never propagates exceptions to `/api/predict` or `/api/watchman`.
- **Standalone endpoint:** `GET /api/heatwave-forecast?lat=&lon=&horizon_days=` (rate-limited `20/minute`, validates `lat`/`lon` and `horizon_days` in `1..14` → `422`, scrubbed `503` on unexpected error).
- **Watchman `data_health.heatwave_forecast`:** maps `ok` → `"ok"`, `not_configured` → `"not_configured"`, anything else → `"unavailable"`.

---

## 6. Offline Validation & Promotion Criteria

Run [`scripts/validate_heatwave_forecast.py`](../scripts/validate_heatwave_forecast.py) against chronologically ordered, real labeled heatwave events before ever removing `experimental: true`:

```bash
python scripts/validate_heatwave_forecast.py --fixtures path/to/real_events.json --strict
```

| Criterion | Threshold |
|---|---|
| `real_historical_data` | Must use real labeled events (synthetic smoke fixtures always FAIL promotion) |
| `min_test_positives` | `>= 30` (temporal test split, later dates only) |
| `min_f1` | `>= 0.65` |
| `min_pr_auc` | `>= 0.60` (when `probability` provided) |
| `min_recall` | `>= 0.65` |
| `min_precision` | `>= 0.55` |
| `max_false_alarm_rate` | `<= 0.15` |
| `max_brier_score` | `<= 0.18` (when `probability` provided) |
| `min_mean_lead_time_days` | `>= 2.0` (when `lead_time_days` provided on true positives) |
