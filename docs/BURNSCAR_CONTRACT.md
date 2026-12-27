# Prithvi-EO-2.0 Burn-Scar Mask HTTP Contract & Promotion Criteria

**Service:** [`backend/services/burnscar_service.py`](../backend/services/burnscar_service.py)
**Model reference:** `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars` (verified via Hugging Face API: `gated: false`, `license: apache-2.0`; `Prithvi_EO_V2_300M_BurnScars.pt` = `1,297,798,380` bytes / ~`1.30 GB`; `inference=None`)
**Current production status:** `not_configured` (endpoint unset; `NASA FIRMS` remains `primary_predictor.fire`)

---

## 1. Architecture & Responsibility Split (Option A)

Because Render free tier (~512 MB RAM) cannot run `~1.30 GB` weights + PyTorch/TerraTorch in-process, ORION calls an optional external inference endpoint over plain HTTP (`requests`, zero new dependencies).

- **ORION (in-repo):** sends `{"lat", "lon"}`, enforces timeout/cache/circuit-breaker, strips uncalibrated `probability` keys, and surfaces `predictions["fire_burn_scar"]` + `GET /api/fire-burn-scar` + Watchman `data_health.fire_burn_scar`.
- **External endpoint (deployer-hosted):** owns Sentinel-2 / HLS STAC tile discovery and chip fetching, cloud masking, band normalization, and Prithvi-EO-2.0 burn-scar segmentation inference.

---

## 2. Optional Environment Variables

| Variable | Required? | Purpose |
|---|---|---|
| `BURNSCAR_ENDPOINT` | No | HTTPS URL of the external Prithvi burn-scar inference endpoint. When unset or blank, ORION returns `status="not_configured"` immediately with zero network calls. |
| `BURNSCAR_TOKEN` | No | Optional bearer token sent as `Authorization: Bearer <token>`. Never logged or echoed. |

Neither variable is required for startup, CI, or Render deployment.

---

## 3. HTTP Request Contract

- **Method:** `POST`
- **URL:** `${BURNSCAR_ENDPOINT}`
- **Headers:**
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `Authorization: Bearer ${BURNSCAR_TOKEN}` *(only when `BURNSCAR_TOKEN` is set)*
- **Timeout:** capped at `<= 6.0` seconds (`BURNSCAR_MAX_TIMEOUT_SECONDS = 6.0`).
- **Body:**
  ```json
  {
    "lat": 20.2961,
    "lon": 85.8245
  }
  ```

---

## 4. Upstream HTTP 200 Response Schema & Honesty Rules

Upstream returns a JSON object (`dict`). Example clear-sky response:

```json
{
  "status": "ok",
  "confidence": "low",
  "data": {
    "scene_date": "2026-12-22",
    "cloud_cover_pct": 11.4,
    "burn_fraction": 0.14,
    "mask_url": "https://example.org/masks/burnscar.png"
  },
  "probability": 0.76
}
```

### Normalized Output Returned by ORION

```json
{
  "source": "prithvi_eo_2_0_burnscar_experimental",
  "experimental": true,
  "status": "ok",
  "confidence": "low",
  "has_probability": true,
  "data": {
    "scene_date": "2026-12-22",
    "cloud_cover_pct": 11.4,
    "burn_fraction": 0.14,
    "mask_url": "https://example.org/masks/burnscar.png",
    "sensor": "Sentinel-2/HLS (optical)"
  },
  "note": "Experimental Prithvi-EO-2.0 optical burn-scar mask — not a replacement for NASA FIRMS active thermal hotspots. Sentinel-2 optical imagery is cloud-blind and smoke-obscured during active plumes and monsoon cover."
}
```

### Cloud/Smoke & Honesty Rules
- **Cloud-blind & smoke-obscured optical warning:** Sentinel-2 / HLS optical bands cannot penetrate dense active wildfire smoke plumes or monsoon cloud cover. If upstream returns `status: "cloud_masked"` OR `cloud_cover_pct > 50.0`, ORION normalizes to `status: "cloud_masked"`, `confidence: "unavailable"`, `burn_fraction: null`, `mask_url: null`. `NASA FIRMS` active thermal hotspots remain the primary fire feed.
- **No uncalibrated probabilities exposed:** `has_probability` records whether upstream sent a finite numeric `probability`, while raw `probability` keys are stripped from normalized output until promotion criteria pass.
- **Conservative confidence:** while `experimental: true`, `"high"` from upstream is downgraded to `"low"` until validated on real regional data. Valid values stay inside `{"high", "medium", "low", "unavailable"}`.
- **Additive only:** attached as top-level sibling `predictions["fire_burn_scar"]` so `primary_predictor.fire` (`NASA FIRMS`), `predictions["flood_extent"]` (`Copernicus GFM`), `predictions["flood_water_mask"]` (`Prithvi flood`), and the 8-hazard contract tests remain completely untouched.

---

## 5. Status Semantics, Caching & Circuit Breaker

| `status` | Meaning |
|---|---|
| `not_configured` | `BURNSCAR_ENDPOINT` is unset/empty. Immediate return; no HTTP call; breaker untouched. |
| `ok` | Clear-sky (`<= 50%` cloud) HTTP 200 JSON object normalized. Cached **15 min** (`OrderedDict` LRU, max 200). |
| `cloud_masked` | Upstream reported `cloud_masked` or `cloud_cover_pct > 50%`. `confidence="unavailable"`; no mask fabricated. |
| `unavailable` | Timeout, network error, HTTP 4xx/5xx, malformed/non-dict JSON, or open breaker. Negative-cached **5 min**. |

- **Circuit breaker:** `"prithvi_burnscar"` (`failure_threshold=2`, `cooldown_seconds=180s`). Never propagates exceptions to `/api/predict` or `/api/watchman`.
- **Standalone endpoint:** `GET /api/fire-burn-scar?lat=&lon=` (rate-limited `20/minute`, validates `lat`/`lon` → `422`, scrubbed `503` on unexpected error).
- **Watchman `data_health.fire_burn_scar`:** maps `ok` → `"ok"`, `not_configured` → `"not_configured"`, anything else (including `cloud_masked`) → `"unavailable"`.

---

## 6. Offline Validation & Promotion Criteria

Run [`scripts/validate_burnscar.py`](../scripts/validate_burnscar.py) against chronologically ordered, real labeled burn-scar chips before ever removing `experimental: true`:

```bash
python scripts/validate_burnscar.py --fixtures path/to/real_chips.json --strict
```

| Criterion | Threshold |
|---|---|
| `real_historical_data` | Must use real labeled chips (synthetic smoke fixtures always FAIL promotion) |
| `min_test_positives` | `>= 30` (temporal test split, later dates only) |
| `min_iou` | `>= 0.55` (when `iou` provided) |
| `min_f1` | `>= 0.65` |
| `min_pr_auc` | `>= 0.60` (when `probability` provided) |
| `min_recall` | `>= 0.65` |
| `min_precision` | `>= 0.55` |
| `max_false_alarm_rate` | `<= 0.15` |
| `max_brier_score` | `<= 0.18` (when `probability` provided) |
