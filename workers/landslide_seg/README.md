# Landslide Segmentation Modal Worker (`harshinde/DeepSlide_Models`)

- **Model:** `harshinde/DeepSlide_Models` (`mit`, `gated: false`, `deeplabv3.pth` = `107.2 MB`, cached in Modal Volume `orion-landslide-models`).
- **Verified architecture (inspected directly from `deeplabv3.pth`, 380 keys):**
  - Class: `segmentation_models_pytorch.DeepLabV3Plus`
  - Encoder: `resnet50` (`layer3`: 6 blocks, `layer4`: 3 blocks, ASPP `2048` ch)
  - Input: `14` channels (`encoder.conv1.weight (64, 14, 7, 7)`)
  - Output: `1` binary logit (`segmentation_head.0.weight (1, 256, 1, 1)`)
  - Checkpoint loading strips the Lightning `model.model.` prefix and drops `wce.weight`.
- **Landslide4Sense 14-band order:** `B1–B12` (Sentinel-2, `B8A` omitted) + `B13` (ALOS PALSAR slope, deg) + `B14` (ALOS PALSAR DEM, m).
- **Normalization assumption:** The HF model card omits training mean/std. This worker divides by the published Landslide4Sense 14-element baseline mean vector and flags every response with `normalization: "landslide4sense_mean_vector_assumed"`. Confirm against your training run before promoting out of `experimental: true`.
- **Why Option B (chip input + honest STAC fallback)?** Element84 Earth Search `sentinel-2-l2a` provides only 11 of the 14 Landslide4Sense bands — **`B10` (SWIR cirrus)** is L1C-only, and **ALOS PALSAR slope/DEM** are absent (only `cop-dem-glo-30` is served). Therefore:
  - Passing `chip_14band` (nested `(14, H, W)` array) or `chip_path` (`.npy` file under `/models` or `/chips`) runs real `DeepLabV3Plus/resnet50` inference and returns `status: "ok"`.
  - Coordinate-only calls query Element84 `sentinel-2-l2a`: `> 50%` cloud cover returns `status: "cloud_masked"`; clear-sky scenes return honest `status: "unavailable"` naming the 3 missing bands instead of silently substituting mismatched channels.
- **Compute:** CPU default (`LANDSLIDE_SEG_GPU=T4` optional). `min_containers=0`, `startup_timeout=600`.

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
# Coordinate-only call (returns cloud_masked or honest unavailable naming missing bands)
curl -s -X POST "<modal-url>" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"lat": 11.554, "lon": 76.1265}'

# Chip-backed call (runs DeepLabV3Plus/resnet50 inference on deployer-staged .npy chip)
curl -s -X POST "<modal-url>" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"lat": 11.554, "lon": 76.1265, "chip_path": "/models/chips/wayanad_14band.npy", "cloud_cover_pct": 12.0}'
```

## Offline Smoke Test

```bash
python workers/landslide_seg/smoke_test.py
```
