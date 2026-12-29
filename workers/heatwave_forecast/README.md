# Heatwave Forecast Modal Worker (`hsilvosa/climate-spatiotemporal-forecaster`)

- **Model:** `hsilvosa/climate-spatiotemporal-forecaster` (`apache-2.0`, `gated: false`)
- **Runtime:** **CPU-only** ONNX Runtime (`climate_forecaster.onnx` = `2.32 MB` + `scaler.json` = `284 B`, cached in Modal Volume `orion-heatwave-models`). No GPU needed.
- **Scale-to-zero:** `min_containers=0`, `startup_timeout=300`.
- **Honesty:** Author-reported global Heatwave Alert (EHF) F1 is `0.4099` (below ORION's `0.65` promotion gate). This worker **discards** the model's `hazard_probs` head and returns quantile summaries only with `confidence: "low"`.

## Deploy

```bash
# Optional Bearer secret (omit if you want an unauthenticated test endpoint)
modal secret create orion-heatwave-secret HEATWAVE_FORECAST_TOKEN=<random-token>

modal deploy workers/heatwave_forecast/modal_app.py
```

Copy the printed root HTTPS URL into Render:
- `HEATWAVE_FORECAST_ENDPOINT=<modal-url>`
- `HEATWAVE_FORECAST_TOKEN=<same-random-token>` *(if secret created)*

## Test with curl

```bash
curl -s -X POST "<modal-url>" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"lat": 20.2961, "lon": 85.8245, "horizon_days": 7}'
```

## Offline Smoke Test

```bash
python workers/heatwave_forecast/smoke_test.py
```
