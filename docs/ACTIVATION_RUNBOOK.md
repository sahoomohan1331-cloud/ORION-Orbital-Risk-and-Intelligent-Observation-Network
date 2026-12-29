# ORION Experimental Endpoint Activation Runbook

**Baseline tag:** `v1.2.2` (`4de2bdc`) — all 6 optional external endpoint contracts implemented, loopback wire-tested (`309 passed, 2 skipped`), and guarded by configured-only UI rendering (`v1.2.1`).
**Current production state:** **`not_configured` for all 6 endpoints** (all 12 env vars are declared `sync: false` in [`render.yaml`](../render.yaml) and intentionally unset on Render).

All 6 endpoints are **Option A external HTTP services**: ORION sends `POST` with JSON `{"lat", "lon"}` (plus optional `horizon_days` for heatwave/drought) over plain `requests` (`<= 6.0s` timeout, `15-min` LRU cache / `200` max, `5-min` negative cache, circuit breaker `threshold=2` / `cooldown=180s`). Zero heavy ML/GIS weights run inside Render free tier.

---

## 1. Quick-Reference Matrix

| Endpoint | Env Vars (`render.yaml` `sync: false`) | Contract Doc | `/api/predict` Path | Standalone Route | `/api/watchman` `data_health` Key | Primary Feed (Never Replaced) |
|---|---|---|---|---|---|---|
| WeatherNext Cyclones | `WEATHERNEXT_ENDPOINT`, `WEATHERNEXT_TOKEN` | [`WEATHERNEXT_CONTRACT.md`](WEATHERNEXT_CONTRACT.md) | `primary_predictor.cyclone.additional_sources.weathernext_cyclones` | *(none)* | `weathernext_cyclones` | `GDACS` (`cyclone` & `storm_surge`) |
| Prithvi Flood-Water Mask | `PRITHVI_ENDPOINT`, `PRITHVI_TOKEN` | [`PRITHVI_CONTRACT.md`](PRITHVI_CONTRACT.md) | `flood_water_mask` | `GET /api/flood-water-mask` | `prithvi_flood` | `GloFAS` + `Copernicus GFM` (SAR) |
| Prithvi Burn-Scar Mask | `BURNSCAR_ENDPOINT`, `BURNSCAR_TOKEN` | [`BURNSCAR_CONTRACT.md`](BURNSCAR_CONTRACT.md) | `fire_burn_scar` | `GET /api/fire-burn-scar` | `fire_burn_scar` | `NASA FIRMS` (active hotspots) |
| Landslide Image Check | `LANDSLIDE_SEG_ENDPOINT`, `LANDSLIDE_SEG_TOKEN` | [`LANDSLIDE_SEG_CONTRACT.md`](LANDSLIDE_SEG_CONTRACT.md) | `landslide_image_check` | `GET /api/landslide-image-check` | `landslide_image_check` | `NASA LHASA v2 (XGBoost NRT)` |
| Heatwave Forecast | `HEATWAVE_FORECAST_ENDPOINT`, `HEATWAVE_FORECAST_TOKEN` | [`HEATWAVE_FORECAST_CONTRACT.md`](HEATWAVE_FORECAST_CONTRACT.md) | `heatwave_forecast` | `GET /api/heatwave-forecast` | `heatwave_forecast` | Rule engine — heat index |
| SPEI Drought Forecast | `DROUGHT_FORECAST_ENDPOINT`, `DROUGHT_FORECAST_TOKEN` | [`DROUGHT_FORECAST_CONTRACT.md`](DROUGHT_FORECAST_CONTRACT.md) | `drought_forecast` | `GET /api/drought-forecast` | `drought_forecast` | SPEI (Open-Meteo) / soil-moisture rule |

> Note: Watchman `data_health` currently exposes **15** keys total. The experimental UI panel ([`frontend/js/prediction.js`](../frontend/js/prediction.js) and [`frontend/mobile_app.html`](../frontend/mobile_app.html)) stays hidden until at least one endpoint returns `status: "ok"` or `"cloud_masked"`.

---

## 2. Per-Endpoint Activation Details

### 2.1 WeatherNext Cyclones (`weathernext`)
- **Env vars:** `WEATHERNEXT_ENDPOINT`, `WEATHERNEXT_TOKEN` (`sync: false` in `render.yaml`; unset in prod → `not_configured`).
- **Contract:** [`docs/WEATHERNEXT_CONTRACT.md`](WEATHERNEXT_CONTRACT.md) — `POST` `{"lat", "lon"}` with optional `Authorization: Bearer <token>`; returns JSON object with optional `diagnostics`, `nearest_storm`, and optional `status`.
- **Status semantics:** `not_configured` (env unset) | `ok` (`available: true`, omitted status or `"ok"`) | `unavailable` (`available: false`, non-`"ok"` status such as `"warming_up"` preserved in `diagnostics.upstream_status`, HTTP error, timeout, malformed JSON, or open breaker). No `cloud_masked` state.
- **Honesty rules:** `experimental: true` always; recursive case-insensitive stripping of `probability` keys across dicts/lists (`v1.2.2`); `has_probability` tracks whether a finite numeric `probability` was sent; `primary_predictor.cyclone.source` always stays `"GDACS"`.
- **Paths:** `/api/predict` → `primary_predictor.cyclone.additional_sources.weathernext_cyclones` (and appends `weathernext_cyclones_experimental` to `primary_predictor.cyclone.sources` only when `available: true`); `/api/watchman` → `data_health.weathernext_cyclones`.
- **Validation harness & promotion gate:**
  ```bash
  python scripts/validate_weathernext.py --fixtures path/to/real_events.json --strict
  ```
  Requires real historical events, `min_test_positives >= 30`, `min_pr_auc >= 0.45`, `min_recall >= 0.65`, `min_precision >= 0.40`, `max_false_alarm_rate <= 0.15`, `max_brier_score <= 0.18`.

### 2.2 Prithvi-EO-2.0 Flood-Water Mask (`prithvi_flood`)
- **Env vars:** `PRITHVI_ENDPOINT`, `PRITHVI_TOKEN` (`sync: false` in `render.yaml`; unset in prod → `not_configured`).
- **Contract:** [`docs/PRITHVI_CONTRACT.md`](PRITHVI_CONTRACT.md) — `POST` `{"lat", "lon"}`; external worker owns Sentinel-2/HLS STAC chip fetch, cloud mask, and `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11` (`apache-2.0`, `gated: false`) inference.
- **Status semantics:** `not_configured` | `ok` (clear-sky `<= 50%` cloud) | `cloud_masked` (upstream `cloud_masked` or `cloud_cover_pct > 50%`; `confidence="unavailable"`, `water_fraction`/`mask_url` nulled) | `unavailable`. Watchman maps `cloud_masked` → `"unavailable"`.
- **Honesty rules:** `experimental: true` always; raw `probability` stripped recursively; `has_probability` boolean; upstream `"high"` confidence downgraded to `"low"`; optical Sentinel-2 is cloud-blind during monsoon/cyclone cover; `GloFAS` and `Copernicus GFM` SAR remain unchanged.
- **Paths:** `/api/predict` → `flood_water_mask`; standalone `GET /api/flood-water-mask?lat=&lon=` (`20/minute`); `/api/watchman` → `data_health.prithvi_flood`.
- **Validation harness & promotion gate:**
  ```bash
  python scripts/validate_prithvi.py --fixtures path/to/real_chips.json --strict
  ```
  Requires real labeled chips, `min_test_positives >= 30`, `min_iou >= 0.55`, `min_f1 >= 0.65`, `min_pr_auc >= 0.60`, `min_recall >= 0.65`, `min_precision >= 0.55`, `max_false_alarm_rate <= 0.15`, `max_brier_score <= 0.18`.

### 2.3 Prithvi-EO-2.0 Burn-Scar Mask (`prithvi_burnscar`)
- **Env vars:** `BURNSCAR_ENDPOINT`, `BURNSCAR_TOKEN` (`sync: false` in `render.yaml`; unset in prod → `not_configured`).
- **Contract:** [`docs/BURNSCAR_CONTRACT.md`](BURNSCAR_CONTRACT.md) — `POST` `{"lat", "lon"}`; external worker owns Sentinel-2/HLS chip fetch, cloud mask, and `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars` (`apache-2.0`, `gated: false`) inference.
- **Status semantics:** `not_configured` | `ok` (`<= 50%` cloud) | `cloud_masked` (`> 50%` cloud; `confidence="unavailable"`, `burn_fraction`/`mask_url` nulled) | `unavailable`. Watchman maps `cloud_masked` → `"unavailable"`.
- **Honesty rules:** `experimental: true` always; raw `probability` stripped recursively; `has_probability` boolean; `"high"` confidence downgraded to `"low"`; smoke/cloud-obscured limitation noted explicitly; `NASA FIRMS` remains primary fire feed.
- **Paths:** `/api/predict` → `fire_burn_scar`; standalone `GET /api/fire-burn-scar?lat=&lon=` (`20/minute`); `/api/watchman` → `data_health.fire_burn_scar`.
- **Validation harness & promotion gate:**
  ```bash
  python scripts/validate_burnscar.py --fixtures path/to/real_chips.json --strict
  ```
  Requires real labeled chips, `min_test_positives >= 30`, `min_iou >= 0.55`, `min_f1 >= 0.65`, `min_pr_auc >= 0.60`, `min_recall >= 0.65`, `min_precision >= 0.55`, `max_false_alarm_rate <= 0.15`, `max_brier_score <= 0.18`.

### 2.4 Optical Landslide Segmentation Check (`landslide_seg`)
- **Env vars:** `LANDSLIDE_SEG_ENDPOINT`, `LANDSLIDE_SEG_TOKEN` (`sync: false` in `render.yaml`; unset in prod → `not_configured`).
- **Contract:** [`docs/LANDSLIDE_SEG_CONTRACT.md`](LANDSLIDE_SEG_CONTRACT.md) — `POST` `{"lat", "lon"}`; external worker owns Sentinel-2/HLS chip fetch, cloud mask, and inference (reference: `harshinde/DeepSlide_Models`, `mit`, `gated: false`, Landslide4Sense).
- **Status semantics:** `not_configured` | `ok` (`<= 50%` cloud) | `cloud_masked` (`> 50%` cloud; `confidence="unavailable"`, `landslide_fraction`/`mask_url` nulled) | `unavailable`. Watchman maps `cloud_masked` → `"unavailable"`.
- **Honesty rules:** `experimental: true` always; raw `probability` stripped recursively; `has_probability` boolean; confidence capped at `"low"`; optical imagery is cloud-blind during heavy monsoon triggers; `NASA LHASA v2 (XGBoost NRT)` remains primary landslide feed.
- **Paths:** `/api/predict` → `landslide_image_check`; standalone `GET /api/landslide-image-check?lat=&lon=` (`20/minute`); `/api/watchman` → `data_health.landslide_image_check`.
- **Validation harness & promotion gate:**
  ```bash
  python scripts/validate_landslide_seg.py --fixtures path/to/real_chips.json --strict
  ```
  Requires real labeled chips, `min_test_positives >= 30`, `min_iou >= 0.55`, `min_f1 >= 0.65`, `min_pr_auc >= 0.60`, `min_recall >= 0.65`, `min_precision >= 0.55`, `max_false_alarm_rate <= 0.15`, `max_brier_score <= 0.18`.

### 2.5 Multi-Horizon Heatwave Forecast (`heatwave_forecast`)
- **Env vars:** `HEATWAVE_FORECAST_ENDPOINT`, `HEATWAVE_FORECAST_TOKEN` (`sync: false` in `render.yaml`; unset in prod → `not_configured`).
- **Contract:** [`docs/HEATWAVE_FORECAST_CONTRACT.md`](HEATWAVE_FORECAST_CONTRACT.md) — `POST` `{"lat", "lon"}` plus optional `horizon_days` (`1..14`); external worker owns 30-day history window and inference (reference: `hsilvosa/climate-spatiotemporal-forecaster`, `apache-2.0`, `gated: false`, author-reported Heatwave EHF F1=`0.4099`).
- **Status semantics:** `not_configured` | `ok` | `unavailable`. No `cloud_masked` state.
- **Honesty rules:** `experimental: true` always; raw `probability` stripped recursively; `has_probability` boolean; confidence capped at `"low"`; `primary_predictor.heatwave` rule-based heat index check remains unchanged.
- **Paths:** `/api/predict` → `heatwave_forecast`; standalone `GET /api/heatwave-forecast?lat=&lon=&horizon_days=` (`20/minute`); `/api/watchman` → `data_health.heatwave_forecast`.
- **Validation harness & promotion gate:**
  ```bash
  python scripts/validate_heatwave_forecast.py --fixtures path/to/real_events.json --strict
  ```
  Requires real labeled events, `min_test_positives >= 30`, `min_f1 >= 0.65`, `min_pr_auc >= 0.60`, `min_recall >= 0.65`, `min_precision >= 0.55`, `max_false_alarm_rate <= 0.15`, `max_brier_score <= 0.18`, `min_mean_lead_time_days >= 2.0`.

### 2.6 SPEI Drought Forecast (`drought_forecast`)
- **Env vars:** `DROUGHT_FORECAST_ENDPOINT`, `DROUGHT_FORECAST_TOKEN` (`sync: false` in `render.yaml`; unset in prod → `not_configured`).
- **Contract:** [`docs/DROUGHT_FORECAST_CONTRACT.md`](DROUGHT_FORECAST_CONTRACT.md) — model-agnostic (`license to be confirmed by deployer`); `POST` `{"lat", "lon"}` plus optional `horizon_days` (`1..180`).
- **Status semantics:** `not_configured` | `ok` | `unavailable`. No `cloud_masked` state.
- **Honesty rules:** `experimental: true` always; raw `probability` stripped recursively; `has_probability` boolean; confidence capped at `"low"`; never fabricates point SPEI values not returned upstream; `primary_predictor.drought` SPEI/soil-moisture rule check remains unchanged.
- **Paths:** `/api/predict` → `drought_forecast`; standalone `GET /api/drought-forecast?lat=&lon=&horizon_days=` (`20/minute`); `/api/watchman` → `data_health.drought_forecast`.
- **Validation harness & promotion gate:**
  ```bash
  python scripts/validate_drought_forecast.py --fixtures path/to/real_events.json --strict
  ```
  Requires real labeled hindcasts, `min_test_positives >= 30`, `max_mae <= 0.65`, `max_rmse <= 0.85`, `min_anomaly_corr >= 0.55`, `min_f1 >= 0.65`, `min_precision >= 0.55`, `min_recall >= 0.65`, `max_false_alarm_rate <= 0.15`, `max_brier_score <= 0.18`.

---

## 3. Deployer Activation Checklist

1. **Provision external inference endpoint** (HTTPS, `<= 6.0s` p95 latency, handles its own tile/STAC/history fetching, cloud masking, and model license compliance).
2. **Validate wire contract** against the matching `docs/*_CONTRACT.md` (request body, `Authorization: Bearer` header if enabled, JSON object response, explicit `status` field, `cloud_cover_pct` for optical models).
3. **Run the offline validation harness on real, chronologically ordered regional events** with `--strict` (`scripts/validate_*.py`). Keep synthetic smoke fixtures strictly out of promotion decisions.
4. **Configure env vars on Render** (the matching `*_ENDPOINT` and optional `*_TOKEN` only — never commit tokens or real URLs with credentials to git).
5. **Verify live endpoints** after Render deploys:
   - `POST /api/predict` (`{"name": "Bhubaneswar", "lat": 20.2961, "lon": 85.8245}`): confirm `status` is `"ok"` (or `"cloud_masked"` for optical), `experimental` is `true`, no raw `probability` key is exposed, and `primary_predictor` remains 8 hazards with primary feeds unchanged.
   - `GET /api/watchman?lat=20.2961&lon=85.8245&years=5`: confirm `data_health` still has **15** keys and the activated feed reports `"ok"` (or `"unavailable"` when cloud-masked/down).
   - Confirm the configured-only UI extensions panel displays only active/`cloud_masked` rows with amber `EXPERIMENTAL` badges.
6. **Only after `--strict` passes on real regional data**, open a separate follow-up PR to consider removing `experimental: true` or promoting the source.

---

## 4. What NOT To Do

- **Do NOT claim validated ML performance** before passing `--strict` on real, temporally split regional events.
- **Do NOT expose raw uncalibrated `probability` keys** or bypass `_strip_probability_keys` / confidence caps.
- **Do NOT replace or weaken primary feeds** (`GDACS`, `GloFAS`, `Copernicus GFM`, `NASA FIRMS`, `NASA LHASA v2`, or the existing `SPEI`/heat-index/CAPE rule checks).
- **Do NOT bundle heavy ML/GIS stacks (`torch`, `rasterio`, `transformers`, `pystac`) into Render free tier.**
- **Do NOT commit secrets, bearer tokens, or `.env` values** to the repository or PR logs.
