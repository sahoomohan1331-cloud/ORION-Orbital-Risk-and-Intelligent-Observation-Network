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


def main() -> int:
    mod = _load_module()

    # 1) Clear-sky mocked STAC + predictor -> ok, probability stripped
    ok_resp = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265},
        stac_search=lambda lat, lon: {"id": "S2_MOCK", "scene_date": "2026-12-20", "cloud_cover_pct": 12.4},
        predict_fn=lambda scene, lat, lon: {
            "landslide_fraction": 0.08,
            "mask_url": "https://example.org/mask.png",
            "probability": 0.91,  # must be stripped
        },
    )
    if ok_resp.get("status") != "ok" or ok_resp.get("confidence") != "low":
        raise SystemExit(f"Expected ok/low, got {ok_resp}")
    if "probability" in (ok_resp.get("data") or {}):
        raise SystemExit("Worker leaked raw probability key")

    # 2) High cloud cover -> cloud_masked
    cm_resp = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265},
        stac_search=lambda lat, lon: {"id": "S2_CLOUD", "scene_date": "2026-12-21", "cloud_cover_pct": 74.2},
        predict_fn=lambda scene, lat, lon: {"landslide_fraction": 0.9},
    )
    if cm_resp.get("status") != "cloud_masked":
        raise SystemExit(f"Expected cloud_masked, got {cm_resp}")
    if cm_resp.get("data", {}).get("landslide_fraction") is not None:
        raise SystemExit("cloud_masked response must null landslide_fraction")

    # 3) No scene found -> unavailable
    no_scene = mod.handle_landslide_check(
        {"lat": 11.554, "lon": 76.1265},
        stac_search=lambda lat, lon: None,
    )
    if no_scene.get("status") != "unavailable":
        raise SystemExit(f"Expected unavailable for missing scene, got {no_scene}")

    # 4) Bearer check
    if not mod._verify_bearer("Bearer tok1", "tok1") or mod._verify_bearer("Bearer tok2", "tok1"):
        raise SystemExit("Bearer auth check failed")

    print("landslide_seg smoke test PASSED:", ok_resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
