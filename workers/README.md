# ORION Modal Reference Workers (Option A External Endpoints)

These standalone Modal apps implement the external HTTPS endpoints referenced by ORION's Lean Render deployment (`render.yaml`). They live completely outside root `requirements.txt` so Render stays under its free-tier memory ceiling (~512 MB RAM).

| Worker Directory | HF Model Reference | License / Gated | Default Compute | Render Env Vars | ORION Contract Doc |
|---|---|---|---|---|---|
| [`heatwave_forecast/`](heatwave_forecast/README.md) | `hsilvosa/climate-spatiotemporal-forecaster` | `apache-2.0` / not gated | CPU (`2.32 MB` ONNX) | `HEATWAVE_FORECAST_ENDPOINT`, `HEATWAVE_FORECAST_TOKEN` | [`docs/HEATWAVE_FORECAST_CONTRACT.md`](../docs/HEATWAVE_FORECAST_CONTRACT.md) |
| [`landslide_seg/`](landslide_seg/README.md) | `harshinde/DeepSlide_Models` (`deeplabv3.pth`) | `mit` / not gated | CPU or `T4` (`107 MB` weights) | `LANDSLIDE_SEG_ENDPOINT`, `LANDSLIDE_SEG_TOKEN` | [`docs/LANDSLIDE_SEG_CONTRACT.md`](../docs/LANDSLIDE_SEG_CONTRACT.md) |
| [`weathernext/`](weathernext/README.md) | `weathernext-community/weathernext-cyclones` | `cc-by-4.0` / not gated | Precompute `L4` (`24 GB` VRAM, ~`2.17 GB` download) + CPU web | `WEATHERNEXT_ENDPOINT`, `WEATHERNEXT_TOKEN` | [`docs/WEATHERNEXT_CONTRACT.md`](../docs/WEATHERNEXT_CONTRACT.md) |

---

## Spending Cap Warning (Do This Before Deploying)

Before running `modal deploy`, configure a hard monthly spending limit in your Modal dashboard (**Settings → Billing → Spending Limit**, e.g. **`$30`** on starter free credits) so an unexpected traffic spike or scheduled cron loop cannot exhaust billing beyond your allowance. All three web endpoints set `min_containers=0` to scale to zero when idle.

---

## One-Time Modal Setup

```bash
pip install modal
modal setup         # or: modal token new
```

Create optional Modal Secrets for Bearer auth (matching the token you later put on Render):

```bash
modal secret create orion-heatwave-secret HEATWAVE_FORECAST_TOKEN=<random-token>
modal secret create orion-landslide-secret LANDSLIDE_SEG_TOKEN=<random-token>
modal secret create orion-weathernext-secret WEATHERNEXT_TOKEN=<random-token>
```

*(Never commit tokens to git or paste them into logs.)*

---

## Wire Format Notes (All 3 Workers)

- ORION's backend services (`backend/services/*_service.py`) send **`POST`** directly to the **exact full URL** in `*_ENDPOINT` (no path is appended). Every worker therefore exposes **`POST /`** returning raw contract JSON directly (no wrapper envelope).
- Optional Bearer check runs when the worker's `*_TOKEN` env var is set (`Authorization: Bearer <token>`, constant-time compare).
- **No worker emits raw uncalibrated `probability` keys.** ORION keeps `experimental: true` until regional temporal validation passes (`scripts/validate_*.py --strict`).

---

## Offline Smoke Tests (Zero Network, Zero Weights)

```bash
python workers/heatwave_forecast/smoke_test.py
python workers/landslide_seg/smoke_test.py
python workers/weathernext/smoke_test.py
```

---

## Plugging Deployed URLs Into Render

After `modal deploy workers/<name>/modal_app.py`, copy the printed HTTPS endpoint URL (root URL, no trailing slash issues) into Render → **Environment**:

1. `HEATWAVE_FORECAST_ENDPOINT` (+ optional `HEATWAVE_FORECAST_TOKEN`)
2. `LANDSLIDE_SEG_ENDPOINT` (+ optional `LANDSLIDE_SEG_TOKEN`)
3. `WEATHERNEXT_ENDPOINT` (+ optional `WEATHERNEXT_TOKEN`)

Then follow [`docs/ACTIVATION_RUNBOOK.md`](../docs/ACTIVATION_RUNBOOK.md) to verify `POST /api/predict` and `GET /api/watchman`.
