"""Offline, network-free smoke test for workers/landslide_seg/modal_app.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    path = Path(__file__).resolve().parent / "modal_app.py"
    spec = importlib.util.spec_from_file_location("landslide_seg_modal_app", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load landslide_seg modal_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_dummy_chip(channels: int = 14, h: int = 4, w: int = 4):
    return [[[float(c + 1) * 100.0 for _ in range(w)] for _ in range(h)] for c in range(channels)]


def main() -> int:
    mod = _load_module()

    # 1) Lightning prefix stripping & wce.weight drop
    stripped = mod.strip_lightning_prefix(
        {
            "model.model.encoder.conv1.weight": "w0",
            "model.model.segmentation_head.0.bias": "b0",
            "wce.weight": "loss_w",
        }
    )
    if stripped != {"encoder.conv1.weight": "w0", "segmentation_head.0.bias": "b0"}:
        raise SystemExit(f"Unexpected stripped keys: {stripped}")

    # 2) Preprocessing validates 14 channels & normalizes using official mean vector
    chip = _make_dummy_chip(14, 4, 4)
    norm_chip, prep_meta = mod.preprocess_chip_to_tensor(chip)
    if len(norm_chip) != 14 or len(norm_chip[0]) != 4 or len(norm_chip[0][0]) != 4:
        raise SystemExit("Unexpected normalized chip shape")
    expected_b0 = 100.0 / mod.LANDSLIDE4SENSE_MEAN_VECTOR[0]
    if abs(norm_chip[0][0][0] - expected_b0) > 1e-9:
        raise SystemExit("Unexpected B1 normalization value")
    if prep_meta["normalization"] != "landslide4sense_mean_vector_assumed":
        raise SystemExit(f"Unexpected normalization meta: {prep_meta}")

    # 3) Option B1: deployer-supplied 14-band chip -> ok/low, probability stripped
    ok_resp = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265, "cloud_cover_pct": 12.0, "chip_14band": chip},
        predict_chip_fn=lambda norm: {
            "landslide_fraction": 0.08,
            "mask_url": None,
            "probability": 0.91,  # must be stripped
        },
    )
    if ok_resp.get("status") != "ok" or ok_resp.get("confidence") != "low":
        raise SystemExit(f"Expected ok/low, got {ok_resp}")
    if "probability" in (ok_resp.get("data") or {}):
        raise SystemExit("Worker leaked raw probability key")
    if ok_resp["data"]["model_architecture"] != "DeepLabV3Plus/resnet50":
        raise SystemExit("Missing verified architecture tag")

    # 4) Wrong band count -> honest unavailable
    bad_chip_resp = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265, "chip_14band": _make_dummy_chip(12, 4, 4)},
        predict_chip_fn=lambda norm: {"landslide_fraction": 0.5},
    )
    if bad_chip_resp.get("status") != "unavailable":
        raise SystemExit(f"Expected unavailable for 12-band chip, got {bad_chip_resp}")

    # 5) High cloud cover -> cloud_masked
    cm_resp = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265},
        stac_search=lambda lat, lon: {"id": "S2_CLOUD", "scene_date": "2026-12-21", "cloud_cover_pct": 74.2},
    )
    if cm_resp.get("status") != "cloud_masked":
        raise SystemExit(f"Expected cloud_masked, got {cm_resp}")
    if cm_resp.get("data", {}).get("landslide_fraction") is not None:
        raise SystemExit("cloud_masked response must null landslide_fraction")

    # 6) Clear-sky coordinate-only STAC -> honest unavailable naming missing bands
    stac_miss = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265},
        stac_search=lambda lat, lon: {"id": "S2_CLEAR", "scene_date": "2026-12-22", "cloud_cover_pct": 4.6},
    )
    if stac_miss.get("status") != "unavailable":
        raise SystemExit(f"Expected unavailable on incomplete L2A STAC, got {stac_miss}")
    if len(stac_miss.get("data", {}).get("missing_bands", [])) != 3:
        raise SystemExit(f"Expected 3 missing bands reported, got {stac_miss}")

    # 7) Bearer check
    if not mod._verify_bearer("Bearer tok1", "tok1") or mod._verify_bearer("Bearer tok2", "tok1"):
        raise SystemExit("Bearer auth check failed")

    print("landslide_seg smoke test PASSED:", ok_resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
