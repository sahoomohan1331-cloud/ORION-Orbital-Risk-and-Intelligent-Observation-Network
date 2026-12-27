# Prithvi-EO-2.0 Flood-Water Mask HTTP Contract & Promotion Criteria

**Service:** [`backend/services/prithvi_service.py`](../backend/services/prithvi_service.py)
**Model reference:** `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11` (verified via Hugging Face API: `gated: false`, `license: apache-2.0`; `1.28 GB` `.pt` weights; `inference=None`)
**Current production status:** `not_configured` (endpoint unset; `GloFAS` remains `primary_predictor.flood` and `Copernicus GFM` remains top-level `flood_extent`)

---

## 1. Architecture & Responsibility Split (Option A)

Because Render free tier (~512 MB RAM) cannot run `1.28 GB` weights + PyTorch/TerraTorch in-process, ORION calls an optional external inference endpoint over plain HTTP (`requests`, zero new dependencies).

- **ORION (in-repo):** sends `{"lat", "lon"}`, enforces timeout/cache/circuit-breaker, strips uncalibrated `probability` keys, and surfaces `predictions["flood_water_mask"]` + `GET /api/flood-water-mask` + Watchman `data_health.prithvi_flood`.
- **External endpoint (deployer-hosted):** owns Sentinel-2 / HLS STAC tile discovery and chip fetching, cloud masking, band normalization, and Prithvi-EO-2.0 segmentation inference. *(No `PRITHVI_STAC_URL` env var is required or read by ORION.)*

---

## 2. Optional Environment Variables

| Variable | Required? | Purpose |
|---|---|---|
| `PRITHVI_ENDPOINT` | No | HTTPS URL of the external Prithvi flood-mask inference endpoint. When unset or blank, ORION returns `status="not_configured"` immediately with zero network calls. |
| `PRITHVI_TOKEN` | No | Optional bearer token sent as `Authorization: Bearer <token>`. Never logged or echoed. |

Neither variable is required for startup, CI, or Render deployment.

---

## 3. HTTP Request Contract

- **Method:** `POST`
- **URL:** `${PRITHVI_ENDPOINT}`
- **Headers:**
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `Authorization: Bearer ${PRITHVI_TOKEN}` *(only when `PRITHVI_TOKEN` is set)*
- **Timeout:** capped at `<= 6.0` seconds (`PRITHVI_MAX_TIMEOUT_SECONDS = 6.0`).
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
    "cloud_cover_pct": 14.2,
    "water_fraction": 0.18,
    "mask_url": "https://example.org/masks/chip.png"
  },
  "probability": 0.72
}
```

### Normalized Output Returned by ORION

```json
{
  "source": "prithvi_eo_2_0_sen1floods11_experimental",
  "experimental": true,
  "status": "ok",
  "confidence": "low",
  "has_probability": true,
  "data": {
    "scene_date": "2026-12-22",
    "cloud_cover_pct": 14.2,
    "water_fraction": 0.18,
    "mask_url": "https://example.org/masks/chip.png",
    "sensor": "Sentinel-2/HLS (optical)"
  },
  "note": "Experimental Prithvi-EO-2.0 optical flood mask — not a replacement for GloFAS or Copernicus GFM SAR. Sentinel-2 optical imagery is cloud-blind during monsoon and cyclone events."
}
```

### Cloud-Cover & Honesty Rules
- **Cloud-blind optical warning:** Sentinel-2 / HLS optical bands cannot see through monsoon or cyclone clouds. If upstream returns `status: "cloud_masked"` OR `cloud_cover_pct > 50.0`, ORION normalizes to `status: "cloud_masked"`, `confidence: "unavailable"`, `water_fraction: null`, `mask_url: null`. Copernicus GFM (Sentinel-1 SAR) remains the all-weather flood-extent layer.
- **No uncalibrated probabilities exposed:** `has_probability` records whether upstream sent a finite numeric `probability`, while raw `probability` keys are stripped from normalized output until promotion criteria pass.
- **Conservative confidence:** while `experimental: true`, `"high"` from upstream is downgraded to `"low"` until validated on real regional data. Valid values stay inside `{"high", "medium", "low", "unavailable"}`.
- **Additive only:** attached as top-level sibling `predictions["flood_water_mask"]` so `primary_predictor.flood` (`GloFAS`), `predictions["flood_extent"]` (`Copernicus GFM`), and the 8-hazard contract tests remain completely untouched.

---

## 5. Status Semantics, Caching & Circuit Breaker

| `status` | Meaning |
|---|---|
| `not_configured` | `PRITHVI_ENDPOINT` is unset/empty. Immediate return; no HTTP call; breaker untouched. |
| `ok` | Clear-sky (`<= 50%` cloud) HTTP 200 JSON object normalized. Cached **15 min** (`OrderedDict` LRU, max 200). |
| `cloud_masked` | Upstream reported `cloud_masked` or `cloud_cover_pct > 50%`. `confidence="unavailable"`; no mask fabricated. |
| `unavailable` | Timeout, network error, HTTP 4xx/5xx, malformed/non-dict JSON, or open breaker. Negative-cached **5 min**. |

- **Circuit breaker:** `"prithvi_flood"` (`failure_threshold=2`, `cooldown_seconds=180s`). Never propagates exceptions to `/api/predict` or `/api/watchman`.
- **Standalone endpoint:** `GET /api/flood-water-mask?lat=&lon=` (rate-limited `20/minute`, validates `lat`/`lon` → `422`, scrubbed `503` on unexpected error).
- **Watchman `data_health.prithvi_flood`:** maps `ok` → `"ok"`, `not_configured` → `"not_configured"`, anything else (including `cloud_masked`) → `"unavailable"`.

---

## 6. Offline Validation & Promotion Criteria

Run [`scripts/validate_prithvi.py`](../scripts/validate_prithvi.py) against chronologically ordered, real labeled flood-mask chips before ever removing `experimental: true`:

```bash
python scripts/validate_prithvi.py --fixtures path/to/real_chips.json --strict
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
