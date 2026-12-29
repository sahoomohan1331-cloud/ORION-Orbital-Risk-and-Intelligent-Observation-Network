# WeatherNext Cyclones Modal Worker (`weathernext-community/weathernext-cyclones`)

- **Model:** `weathernext-community/weathernext-cyclones` (`cc-by-4.0`, `gated: false`, `183.8M` params)
- **Total checkpoint download:** **~`2.17 GB`** (`model.safetensors` = `899.6 MB` + `attention_mask.safetensors` = `1.266 GB`).
- **Inputs required:** Two chronological global `0.25°` HRES analysis frames **6h apart** across 13 pressure levels + static fields + calendar forcings (`transformers>=5.26.0`).
- **Architecture:** **Precompute + Cache** (since ORION's HTTP timeout is `6.0s`):
  1. `precompute_cyclones` runs every 6 hours (`modal.Cron("0 */6 * * *")`) on **`WEATHERNEXT_GPU`** (default **`L4`**, 24 GB VRAM) and stores the latest summary in Modal Dict `orion-weathernext-cache`.
  2. Lightweight CPU `POST /` reads the cache (`< 50 ms` warm, `min_containers=0`) and returns the nearest storm within `1000 km`.
- **Why `L4` (24 GB) default instead of `T4` (16 GB)?** The HF model card states memory depends on resolution, dtype, attention implementation, and ensemble size — it does **not** guarantee full `0.25°` global rollout fits in 16 GB T4 VRAM alongside the `1.266 GB` shared attention mask and activation buffers. Set `WEATHERNEXT_GPU=T4` to test lower VRAM or `A10G`/`A100` for larger ensembles.
- **Important honesty notice:** Until live 6h HRES analysis frame ingestion is wired into `precompute_cyclones`, `run_precompute_stub()` writes `status: "unavailable"` (`hres_ingestion_unconfigured`) so ORION receives an honest `unavailable` instead of fabricated storms. `GDACS` always remains primary.

## Deploy

```bash
modal secret create orion-weathernext-secret WEATHERNEXT_TOKEN=<random-token>

WEATHERNEXT_GPU=L4 modal deploy workers/weathernext/modal_app.py
```

Copy the printed root HTTPS URL into Render:
- `WEATHERNEXT_ENDPOINT=<modal-url>`
- `WEATHERNEXT_TOKEN=<same-random-token>` *(if secret created)*

## Test with curl

```bash
curl -s -X POST "<modal-url>" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"lat": 20.2961, "lon": 85.8245}'
```

## Offline Smoke Test

```bash
python workers/weathernext/smoke_test.py
```
