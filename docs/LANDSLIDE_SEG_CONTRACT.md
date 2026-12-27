# Optical Landslide Segmentation Check HTTP Contract & Promotion Criteria

**Service:** [`backend/services/landslide_seg_service.py`](../backend/services/landslide_seg_service.py)
**Model reference chosen:** `harshinde/DeepSlide_Models` (verified via Hugging Face API: `gated: false`, `license: mit`, `inference: None`; trained on `ibm-nasa-geospatial/Landslide4sense`; `deeplabv3.pth` = `107,211,834` B + alternate backbones; paper `2507.01123` / DOI `10.2139/ssrn.5225437`)
**Other HF models assessed:**
- `srivassid/prithvi-landslide` (`license: mit`, `gated: false`, `inference: None`, `last.ckpt` `3.78 GB`; personal fine-tune of Prithvi-EO-2.0 on Landslide4Sense, not an official IBM/NASA release)
- `vinukatashidu/landslide-detection-multimodal` (`license: mit`, `gated: false`, `inference: None`, `multimodal_stage2.pth` `100.7 MB`; multimodal late-fusion forecasting, not segmentation-first)
- `Sen12Landslides` / `Landslide4Sense` / `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Landslide`: no public HF model weights found (`401` / empty search).
**Current production status:** `not_configured` (endpoint unset; `NASA LHASA v2 (XGBoost NRT)` remains `primary_predictor.landslide`)

---

## 1. Architecture & Responsibility Split (Option A)

Render free tier (~512 MB RAM) cannot bundle PyTorch + geospatial segmentation dependencies in-process. ORION calls an optional external inference endpoint over plain HTTP (`requests`, zero new dependencies).

- **ORION (in-repo):** sends `{"lat", "lon"}`, enforces timeout/cache/circuit-breaker, strips uncalibrated `probability` keys, caps experimental confidence at `"low"`, and surfaces `predictions["landslide_image_check"]` + `GET /api/landslide-image-check` + Watchman `data_health.landslide_image_check`.
- **External endpoint (deployer-hosted):** owns Sentinel-2 / HLS STAC tile discovery and chip fetching, cloud masking, band normalization, and landslide segmentation inference.

---

## 2. Optional Environment Variables

| Variable | Required? | Purpose |
|---|---|---|
| `LANDSLIDE_SEG_ENDPOINT` | No | HTTPS URL of the external landslide segmentation inference endpoint. When unset or blank, ORION returns `status="not_configured"` immediately with zero network calls. |
| `LANDSLIDE_SEG_TOKEN` | No | Optional bearer token sent as `Authorization: Bearer <token>`. Never logged or echoed. |

Neither variable is required for startup, CI, or Render deployment.

---

## 3. HTTP Request Contract

- **Method:** `POST`
- **URL:** `${LANDSLIDE_SEG_ENDPOINT}`
- **Headers:**
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `Authorization: Bearer ${LANDSLIDE_SEG_TOKEN}` *(only when `LANDSLIDE_SEG_TOKEN` is set)*
- **Timeout:** capped at `<= 6.0` seconds (`LANDSLIDE_SEG_MAX_TIMEOUT_SECONDS = 6.0`).
- **Body:**
  ```json
  {
    "lat": 11.554,
    "lon": 76.1265
  }
  ```

---

## 4. Upstream HTTP 200 Response Schema & Honesty Rules

Upstream returns a JSON object (`dict`). Example clear-sky response:

```json
{
  "status": "ok",
  "confidence": "medium",
  "data": {
    "scene_date": "2026-12-22",
    "cloud_cover_pct": 12.0,
    "landslide_fraction": 0.09,
    "mask_url": "https://example.org/masks/landslide.png"
  },
  "probability": 0.74
}
```

### Normalized Output Returned by ORION

```json
{
  "source": "deepslide_landslide4sense_experimental",
  "experimental": true,
  "status": "ok",
  "confidence": "low",
  "has_probability": true,
  "data": {
    "scene_date": "2026-12-22",
    "cloud_cover_pct": 12.0,
    "landslide_fraction": 0.09,
    "mask_url": "https://example.org/masks/landslide.png",
    "sensor": "Sentinel-2/HLS (optical)"
  },
  "note": "Experimental optical landslide segmentation check — not a replacement for NASA LHASA v2 point feed. Sentinel-2/HLS optical imagery is cloud-blind during monsoon and heavy-rainfall landslide events."
}
```

### Cloud-Cover & Honesty Rules
- **Cloud-blind optical warning:** Sentinel-2 / HLS optical bands cannot see through heavy monsoon rainfall clouds that trigger landslides. If upstream returns `status: "cloud_masked"` OR `cloud_cover_pct > 50.0`, ORION normalizes to `status: "cloud_masked"`, `confidence: "unavailable"`, `landslide_fraction: null`, `mask_url: null`. `NASA LHASA v2` remains the primary landslide point feed.
- **No uncalibrated probabilities exposed:** `has_probability` records whether upstream sent a finite numeric `probability`, while raw `probability` keys are stripped from normalized output until promotion criteria pass.
- **Confidence cap:** while `experimental: true`, upstream `"high"` or `"medium"` confidence is capped at `"low"`. Valid values stay inside `{"high", "medium", "low", "unavailable"}`.
- **Additive only:** attached as top-level sibling `predictions["landslide_image_check"]` so `primary_predictor.landslide` (`NASA LHASA v2 (XGBoost NRT)`), `flood_extent`, `flood_water_mask`, `fire_burn_scar`, and the 8-hazard contract tests remain completely untouched.

---

## 5. Status Semantics, Caching & Circuit Breaker

| `status` | Meaning |
|---|---|
| `not_configured` | `LANDSLIDE_SEG_ENDPOINT` is unset/empty. Immediate return; no HTTP call; breaker untouched. |
| `ok` | Clear-sky (`<= 50%` cloud) HTTP 200 JSON object normalized. Cached **15 min** (`OrderedDict` LRU, max 200). |
| `cloud_masked` | Upstream reported `cloud_masked` or `cloud_cover_pct > 50%`. `confidence="unavailable"`; no mask fabricated. |
| `unavailable` | Timeout, network error, HTTP 4xx/5xx, malformed/non-dict JSON, or open breaker. Negative-cached **5 min**. |

- **Circuit breaker:** `"landslide_seg"` (`failure_threshold=2`, `cooldown_seconds=180s`). Never propagates exceptions to `/api/predict` or `/api/watchman`.
- **Standalone endpoint:** `GET /api/landslide-image-check?lat=&lon=` (rate-limited `20/minute`, validates `lat`/`lon` → `422`, scrubbed `503` on unexpected error).
- **Watchman `data_health.landslide_image_check`:** maps `ok` → `"ok"`, `not_configured` → `"not_configured"`, anything else (including `cloud_masked`) → `"unavailable"`.

---

## 6. Offline Validation & Promotion Criteria

Run [`scripts/validate_landslide_seg.py`](../scripts/validate_landslide_seg.py) against chronologically ordered, real labeled landslide chips before ever removing `experimental: true`:

```bash
python scripts/validate_landslide_seg.py --fixtures path/to/real_chips.json --strict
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
