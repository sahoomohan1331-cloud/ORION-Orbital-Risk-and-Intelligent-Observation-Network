# Landslide Segmentation Modal Worker (`harshinde/DeepSlide_Models`)

- **Model:** `harshinde/DeepSlide_Models` (`mit`, `gated: false`, `deeplabv3.pth` = `107.2 MB`, cached in Modal Volume `orion-landslide-models`).
- **STAC source:** Element84 Earth Search (`sentinel-2-l2a`), cloud gate `> 50%` → `status: "cloud_masked"`.
- **Compute:** CPU default (`LANDSLIDE_SEG_GPU=T4` optional). `min_containers=0`, `startup_timeout=600`.
- **Important honesty notice:** `harshinde/DeepSlide_Models` publishes raw PyTorch `.pth` checkpoints without a `config.json` defining the encoder class constructor or exact 14-band Landslide4Sense channel ordering (12 Sentinel-2 bands + ALOS PALSAR slope + DEM). The reference worker's `default_predict_chip` therefore fails honestly (`status: "unavailable"`) rather than feeding mismatched bands into wrong weights. Before enabling production inference, wire your verified encoder constructor + DEM/slope windowed COG reader into `predict_fn`.

## Deploy

```bash
modal secret create orion-landslide-secret LANDSLIDE_SEG_TOKEN=<random-token>

modal deploy workers/landslide_seg/modal_app.py
```

Copy the printed root HTTPS URL into Render:
- `LANDSLIDE_SEG_ENDPOINT=<modal-url>`
- `LANDSLIDE_SEG_TOKEN=<same-random-token>` *(if secret created)*

## Test with curl

```bash
curl -s -X POST "<modal-url>" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"lat": 11.554, "lon": 76.1265}'
```

## Offline Smoke Test

```bash
python workers/landslide_seg/smoke_test.py
```
