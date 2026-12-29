"""Offline, network-free smoke test for workers/heatwave_forecast/modal_app.py."""

from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path


def _load_module():
    path = Path(__file__).resolve().parent / "modal_app.py"
    spec = importlib.util.spec_from_file_location("heatwave_modal_app", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load heatwave modal_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    mod = _load_module()
    base_day = date(2026, 4, 1)
    fake_window = {
        "elevation_m": 45.0,
        "daily_dates": [base_day + timedelta(days=i) for i in range(30)],
        "tmax_c": [38.0 + (i % 4) for i in range(30)],
        "tmin_c": [26.0 + (i % 3) for i in range(30)],
        "prcp_mm": [0.0 if i % 5 else 2.5 for i in range(30)],
    }

    def _fake_infer(tensors, scaler, horizon_days):
        if len(tensors["x_seq"][0]) != 30 or len(tensors["x_seq"][0][0]) != 7:
            raise ValueError("Unexpected x_seq shape")
        if len(tensors["x_future_time"][0]) != 14:
            raise ValueError("Unexpected x_future_time shape")
        return {
            "tmax_p50_c": 41.2,
            "tmax_p90_c": 43.8,
            "ehf_alert": True,
            "probability": 0.99,  # must be stripped by worker handler
        }

    resp = mod.handle_forecast_request(
        {"lat": 20.2961, "lon": 85.8245, "horizon_days": 7},
        fetch_window=lambda lat, lon: fake_window,
        infer_fn=_fake_infer,
        scaler={"tmax_mean": 15.0, "tmax_std": 17.0},
    )
    if resp.get("status") != "ok":
        raise SystemExit(f"Expected status=ok, got {resp}")
    if resp.get("forecast_horizon_days") != 7:
        raise SystemExit(f"Expected horizon_days=7, got {resp}")
    if "probability" in (resp.get("data") or {}):
        raise SystemExit("Worker leaked raw probability key")

    bad = mod.handle_forecast_request({"lat": 999.0, "lon": 85.0})
    if bad.get("status") != "unavailable":
        raise SystemExit(f"Expected unavailable for bad lat, got {bad}")

    if not mod._verify_bearer("Bearer abc123", "abc123"):
        raise SystemExit("Bearer check failed for valid token")
    if mod._verify_bearer("Bearer wrong", "abc123"):
        raise SystemExit("Bearer check accepted invalid token")

    print("heatwave_forecast smoke test PASSED:", resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
