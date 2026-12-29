"""Offline, network-free smoke test for workers/weathernext/modal_app.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    path = Path(__file__).resolve().parent / "modal_app.py"
    spec = importlib.util.spec_from_file_location("weathernext_modal_app", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load weathernext modal_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    mod = _load_module()

    # 1) Empty cache -> honest unavailable with upstream_status
    empty = mod.handle_weathernext_request(
        {"lat": 20.2961, "lon": 85.8245},
        read_cache=lambda: None,
    )
    if empty.get("status") != "unavailable":
        raise SystemExit(f"Expected unavailable on empty cache, got {empty}")
    if empty.get("diagnostics", {}).get("upstream_status") != "cache_empty_or_warming":
        raise SystemExit(f"Unexpected upstream_status: {empty}")

    # 2) Cached summary with storm within 1000 km -> ok, probability stripped
    fake_cache = {
        "status": "ok",
        "valid_time": "2026-12-29T06:00:00Z",
        "diagnostics": {"ensemble_members": 1, "probability": 0.77},
        "storms": [
            {"name": "FAR-TC", "lat": -10.0, "lon": 140.0, "max_wind_kt": 40},
            {"name": "BAY-MOCK", "lat": 18.8, "lon": 86.2, "max_wind_kt": 65, "probability": 0.88},
        ],
    }
    ok_resp = mod.handle_weathernext_request(
        {"lat": 20.2961, "lon": 85.8245},
        read_cache=lambda: fake_cache,
    )
    if ok_resp.get("status") != "ok":
        raise SystemExit(f"Expected ok, got {ok_resp}")
    if (ok_resp.get("nearest_storm") or {}).get("name") != "BAY-MOCK":
        raise SystemExit(f"Expected nearest storm BAY-MOCK, got {ok_resp}")
    if "probability" in (ok_resp.get("diagnostics") or {}):
        raise SystemExit("Leaked probability in diagnostics")
    if "probability" in (ok_resp.get("nearest_storm") or {}):
        raise SystemExit("Leaked probability in nearest_storm")

    # 3) Bearer check
    if not mod._verify_bearer("Bearer wn-tok", "wn-tok") or mod._verify_bearer("Bearer nope", "wn-tok"):
        raise SystemExit("Bearer auth check failed")

    print("weathernext smoke test PASSED:", ok_resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
