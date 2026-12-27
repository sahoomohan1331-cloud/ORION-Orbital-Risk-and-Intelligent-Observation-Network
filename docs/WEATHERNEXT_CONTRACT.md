# WeatherNext Cyclones HTTP Contract & Promotion Criteria

**Service:** [`backend/services/weathernext_service.py`](../backend/services/weathernext_service.py)
**Model reference:** `weathernext-community/weathernext-cyclones` (WeatherNext 2 variant, `cc-by-4.0`, ~`899.6 MB` safetensors, 13 pressure levels on a global `0.25°` grid)
**Current production status:** `not_configured` (endpoint unset; `GDACS` remains the primary cyclone and storm-surge source)

---

## 1. Environment Configuration (Optional)

| Variable | Required? | Purpose |
|---|---|---|
| `WEATHERNEXT_ENDPOINT` | No | HTTPS URL of an external WeatherNext inference service. When unset or blank, ORION returns `status="not_configured"` immediately with zero network calls. |
| `WEATHERNEXT_TOKEN` | No | Optional bearer token sent as `Authorization: Bearer <token>`. Never logged or echoed. |

Neither variable is required for startup, CI, or Render deployment.

---

## 2. HTTP Request Contract

- **Method:** `POST`
- **URL:** `${WEATHERNEXT_ENDPOINT}`
- **Headers:**
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `Authorization: Bearer ${WEATHERNEXT_TOKEN}` *(only when `WEATHERNEXT_TOKEN` is set)*
- **Timeout:** capped at `<= 6.0` seconds (`WEATHERNEXT_MAX_TIMEOUT_SECONDS = 6.0`).
- **Body:**
  ```json
  {
    "lat": 20.2961,
    "lon": 85.8245
  }
  ```

---

## 3. Upstream HTTP 200 Response Schema

The upstream service must return a JSON object (`dict`). Both `diagnostics` and `nearest_storm` are optional objects; any non-object payload or invalid JSON is treated as `status="unavailable"`.

```json
{
  "diagnostics": {
    "max_wind_kt": 55,
    "central_pressure_hpa": 988,
    "radius_max_wind_km": 35
  },
  "nearest_storm": {
    "name": "EXAMPLE-STORM",
    "distance_km": 240.5
  },
  "probability": 0.72
}
```

### Normalized Output Returned by ORION

```json
{
  "available": true,
  "status": "ok",
  "source": "weathernext_cyclones_experimental",
  "experimental": true,
  "has_probability": true,
  "diagnostics": {
    "max_wind_kt": 55,
    "central_pressure_hpa": 988,
    "radius_max_wind_km": 35
  },
  "nearest_storm": {
    "name": "EXAMPLE-STORM",
    "distance_km": 240.5
  },
  "note": "Experimental HF cyclone model feed — not a replacement for GDACS."
}
```

### Honesty Rules
- **No uncalibrated probabilities exposed:** `has_probability` honestly records whether the upstream JSON payload included a finite numeric `probability`, while raw `probability` keys are stripped from top-level, `diagnostics`, and `nearest_storm` until promotion criteria pass.
- **Additive only:** `primary_predictor.cyclone.source` always remains `"GDACS"`. When `available` is `true`, `"weathernext_cyclones_experimental"` is appended to `primary_predictor.cyclone.sources`, and the normalized summary lives under `primary_predictor.cyclone.additional_sources.weathernext_cyclones`.
- **Always experimental:** `experimental` remains `true` until real historical backtest criteria pass.

---

## 4. Status Semantics, Caching & Circuit Breaker

| `status` | `available` | Meaning |
|---|---|---|
| `not_configured` | `false` | `WEATHERNEXT_ENDPOINT` is unset/empty. Immediate return; no HTTP call; breaker untouched. |
| `ok` | `true` | Valid HTTP 200 JSON object received and normalized. Cached for **15 minutes** (`OrderedDict` LRU, max 200 entries). |
| `unavailable` | `false` | Timeout, connection error, HTTP 4xx/5xx, malformed/non-dict JSON, or open circuit breaker. Negative-cached for **5 minutes**. |

- **Circuit breaker:** `"weathernext_cyclones"` (`failure_threshold=2`, `cooldown_seconds=180s`). Never propagates exceptions to `/api/predict` or `/api/watchman`.
- **Watchman `data_health.weathernext_cyclones`:** maps `ok` → `"ok"`, `not_configured` → `"not_configured"`, anything else → `"unavailable"`.

---

## 5. Offline Validation & Promotion Criteria

Run [`scripts/validate_weathernext.py`](../scripts/validate_weathernext.py) against a chronological historical fixture before ever removing `experimental: true`:

```bash
python scripts/validate_weathernext.py --fixtures path/to/real_events.json --strict
```

| Criterion | Threshold |
|---|---|
| `real_historical_data` | Must use real historical events (synthetic smoke fixtures always FAIL promotion) |
| `min_test_positives` | `>= 30` (temporal test split, later years only) |
| `min_pr_auc` | `>= 0.45` (when probabilities provided) |
| `min_recall` | `>= 0.65` |
| `min_precision` | `>= 0.40` |
| `max_false_alarm_rate` | `<= 0.15` |
| `max_brier_score` | `<= 0.18` (when probabilities provided) |
