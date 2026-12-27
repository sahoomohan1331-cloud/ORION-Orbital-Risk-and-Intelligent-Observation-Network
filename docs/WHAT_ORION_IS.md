# What ORION Is — and Is Not

**Version:** `v1.0.0`

## What ORION Is

ORION (Orbital Risk and Intelligent Observation Network) is a multi-hazard early-warning and last-mile delivery platform focused on India and coastal regions. Its architecture is **prediction via integration**: surfacing authoritative external systems alongside transparent local checks and operational tools.

- **Validated external hazard feeds:**
  - **GDACS** — tropical cyclone tracks and storm surge proximity/severity (`primary_predictor.cyclone`, `primary_predictor.storm_surge`).
  - **GloFAS** — river discharge forecasts and flood ratios (`primary_predictor.flood`).
  - **NASA FIRMS** — near-real-time thermal fire hotspots (`primary_predictor.fire`).
  - **NASA LHASA v2 (XGBoost NRT)** — external landslide susceptibility grid (`primary_predictor.landslide`, `/api/landslide/lhasa`).
  - **Copernicus GFM (Sentinel-1 SAR, 20 m)** — observed flood-extent tiles and previews (`flood_extent`, `/api/flood-extent`). Note: point-level GeoTIFF advisory mask boolean is returned as `null` honestly rather than fabricated.
  - **NDMA SACHET (CAP v1.2)** — official Indian regional disaster alerts.
  - **Open-Meteo** — weather forecasts, historical archive baselines, and FAO-56 SPEI drought indices (`/api/drought/spei`).
- **Experimental local physics & rule engine:** deterministic threshold checks for hazards without a single authoritative point feed (and fallback context when an external feed is unavailable or masked).
- **Watchman anomaly & feed-health monitor (`/api/watchman`):** compares live/forecast signals against 5-year seasonal baselines (±15 day-of-year window) and outputs `NORMAL`, `ELEVATED`, `EXTREME`, or `UNAVAILABLE` plus per-feed `data_health`. It never outputs disaster probabilities.
- **Operational last-mile layer:** exposure and vulnerability overlays, evacuation routing and shelter lookup, geofenced SMTP email alerts, role-gated operator endpoints, and web + mobile WebView interfaces.

## What ORION Is Not

- **Not an own-trained global XGBoost or LLM disaster predictor.** The original 4 local ML models (cyclone, flood, heatwave, drought) relied on proxy/circular labels and are retired (`predictor.models == {}`; see `AUDIT.md` Sections 1.a–1.e and `backend/models/RETIRED.md`).
- **Not a validated probability forecast for rule-based or Watchman outputs.** All 8 hazards remain marked `experimental: true` in code. Watchman statuses and rule scores are situational heuristics and seasonal anomalies, not calibrated event probabilities.
- **Not a replacement for official national warning agencies.** Authoritative evacuation and emergency orders come from NDMA/IMD/state authorities; ORION aggregates and delivers operational context.

## Data & Automation

- **LHASA v2 daily refresh:** `.github/workflows/refresh-lhasa.yml` runs daily (`10 15 * * *` UTC) and on manual `workflow_dispatch`, slices the India grid, and force-pushes a single-commit orphan branch (`data-lhasa`) containing only `data/processed/lhasa_latest.npz` and `data/processed/lhasa_meta.json`.
- **Runtime fetch & freshness:** `backend/services/lhasa_service.py` fetches from `data-lhasa` at startup and on `/api/landslide/lhasa` with a 24-hour TTL (atomic `.tmp` + `os.replace()`), keeping `main` free of the binary grid. `MAX_AGE_HOURS` is set to `168.0` (7 days) to accommodate NASA's ~39-hour publication lag without false staleness.
- **Local archive:** `backend/data_pipeline/fetch_lhasa.py` keeps a local, gitignored 7-day rolling archive in `data/processed/lhasa_archive/`.

## Honesty Rule

Every number, status, and alert surfaced in the API and UI must trace directly to a validated external feed, a documented computation, or an explicit `unavailable` / `not_synced` / `stale` state. Metrics are never fabricated, estimated, or hardcoded, and every hazard carries provenance metadata (`source`, `technology`, `upstream_chain`, `experimental`).
