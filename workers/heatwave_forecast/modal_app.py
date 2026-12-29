"""
Modal reference worker for ORION's heatwave_forecast contract.

Model: hsilvosa/climate-spatiotemporal-forecaster (apache-2.0, gated=False)
Weights: climate_forecaster.onnx (2.32 MB) + scaler.json (284 B)
Contract: docs/HEATWAVE_FORECAST_CONTRACT.md (POST / -> raw contract JSON)
Backend client: backend/services/heatwave_forecast_service.py

Pure-Python handler helpers stay importable without Modal, onnxruntime, or
network access so ``smoke_test.py`` runs fully offline in CI.
"""

from __future__ import annotations

import hmac
import json
import math
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HF_REPO_ID = "hsilvosa/climate-spatiotemporal-forecaster"
ONNX_FILENAME = "climate_forecaster.onnx"
SCALER_FILENAME = "scaler.json"
CONTEXT_DAYS = 30
MAX_HORIZON_DAYS = 14
VOLUME_MODEL_DIR = "/models/heatwave_forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _verify_bearer(auth_header: Optional[str], expected_token: str) -> bool:
    """Constant-time Bearer check when expected_token is configured."""
    token = expected_token.strip()
    if not token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, token)


def _clamp_horizon(raw_horizon: Any) -> int:
    if isinstance(raw_horizon, bool) or not isinstance(raw_horizon, (int, float)):
        return 7
    if not math.isfinite(float(raw_horizon)):
        return 7
    return max(1, min(MAX_HORIZON_DAYS, int(raw_horizon)))


def _doy_sincos(d: date) -> Tuple[float, float]:
    doy = d.timetuple().tm_yday
    angle = 2.0 * math.pi * doy / 365.25
    return math.sin(angle), math.cos(angle)


def build_feature_tensors(
    lat: float,
    lon: float,
    elevation_m: float,
    daily_dates: List[date],
    tmax_c: List[float],
    tmin_c: List[float],
    prcp_mm: List[float],
    scaler: Dict[str, float],
) -> Dict[str, List[Any]]:
    """Build [1, 30, 7] x_seq, [1, 3] x_spatial, and [1, 14, 2] x_future_time.

    Uses plain Python lists (no numpy required at import time) matching
    ``hsilvosa/climate-spatiotemporal-forecaster`` config.json & README.md.
    """
    if len(daily_dates) < CONTEXT_DAYS:
        raise ValueError(f"Need at least {CONTEXT_DAYS} daily observations, got {len(daily_dates)}")

    dates_30 = daily_dates[-CONTEXT_DAYS:]
    tmax_30 = [float(x) for x in tmax_c[-CONTEXT_DAYS:]]
    tmin_30 = [float(x) for x in tmin_c[-CONTEXT_DAYS:]]
    prcp_30 = [float(x) for x in prcp_mm[-CONTEXT_DAYS:]]

    tmax_mean_win = sum(tmax_30) / CONTEXT_DAYS
    tmin_mean_win = sum(tmin_30) / CONTEXT_DAYS

    tmax_m = float(scaler.get("tmax_mean", 15.159))
    tmax_s = max(1e-6, float(scaler.get("tmax_std", 17.282)))
    tmin_m = float(scaler.get("tmin_mean", 5.886))
    tmin_s = max(1e-6, float(scaler.get("tmin_std", 16.537)))
    prcp_m = float(scaler.get("prcp_mean", 0.600))
    prcp_s = max(1e-6, float(scaler.get("prcp_std", 0.957)))
    elev_m = float(scaler.get("elev_mean", 292.359))
    elev_s = max(1e-6, float(scaler.get("elev_std", 578.390)))

    seq_rows: List[List[float]] = []
    for d, tx, tn, pr in zip(dates_30, tmax_30, tmin_30, prcp_30):
        s_doy, c_doy = _doy_sincos(d)
        seq_rows.append(
            [
                (tx - tmax_m) / tmax_s,
                (tn - tmin_m) / tmin_s,
                (pr - prcp_m) / prcp_s,
                s_doy,
                c_doy,
                (tx - tmax_mean_win) / tmax_s,
                (tn - tmin_mean_win) / tmin_s,
            ]
        )

    last_date = dates_30[-1]
    future_rows: List[List[float]] = []
    for step in range(1, MAX_HORIZON_DAYS + 1):
        s_doy, c_doy = _doy_sincos(last_date + timedelta(days=step))
        future_rows.append([s_doy, c_doy])

    norm_elev = (float(elevation_m) - elev_m) / elev_s
    return {
        "x_seq": [seq_rows],
        "x_spatial": [[float(lat) / 90.0, float(lon) / 180.0, norm_elev]],
        "x_future_time": [future_rows],
    }


def fetch_open_meteo_30d(lat: float, lon: float, timeout: float = 8.0) -> Dict[str, Any]:
    """Fetch the most recent 30 daily TMAX/TMIN/PRCP records from Open-Meteo."""
    import requests

    end_day = date.today() - timedelta(days=1)
    start_day = end_day - timedelta(days=CONTEXT_DAYS + 4)
    params = {
        "latitude": float(lat),
        "longitude": float(lon),
        "start_date": start_day.isoformat(),
        "end_date": end_day.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "UTC",
    }
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    prcp = daily.get("precipitation_sum") or []

    rows: List[Tuple[date, float, float, float]] = []
    for t_str, tx, tn, pr in zip(times, tmax, tmin, prcp):
        if tx is None or tn is None:
            continue
        rows.append((date.fromisoformat(t_str), float(tx), float(tn), float(pr or 0.0)))

    if len(rows) < CONTEXT_DAYS:
        raise ValueError(f"Open-Meteo returned only {len(rows)} valid daily rows")

    recent = rows[-CONTEXT_DAYS:]
    return {
        "elevation_m": float(payload.get("elevation") or 0.0),
        "daily_dates": [r[0] for r in recent],
        "tmax_c": [r[1] for r in recent],
        "tmin_c": [r[2] for r in recent],
        "prcp_mm": [r[3] for r in recent],
    }


def load_model_artifacts(model_dir: str = VOLUME_MODEL_DIR) -> Tuple[Path, Dict[str, float]]:
    """Lazily download ONNX weights + scaler.json into Modal Volume cache."""
    base = Path(model_dir)
    base.mkdir(parents=True, exist_ok=True)
    onnx_path = base / ONNX_FILENAME
    scaler_path = base / SCALER_FILENAME

    if not onnx_path.exists() or not scaler_path.exists():
        from huggingface_hub import hf_hub_download

        if not onnx_path.exists():
            hf_hub_download(repo_id=HF_REPO_ID, filename=ONNX_FILENAME, local_dir=str(base))
        if not scaler_path.exists():
            hf_hub_download(repo_id=HF_REPO_ID, filename=SCALER_FILENAME, local_dir=str(base))

    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    return onnx_path, scaler


def run_onnx_inference(
    onnx_path: Path,
    tensors: Dict[str, List[Any]],
    scaler: Dict[str, float],
    horizon_days: int,
) -> Dict[str, Any]:
    """Run ONNX Runtime CPU inference and denormalize quantile summary.

    Deliberately discards the model's ``hazard_probs`` head so no uncalibrated
    point probability leaves the worker.
    """
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in sess.get_inputs()]
    feed: Dict[str, Any] = {}
    for name in input_names:
        if name in tensors:
            feed[name] = np.asarray(tensors[name], dtype=np.float32)

    if len(feed) < 3:
        # Fallback to positional matching for exported ONNX graphs with generic names
        ordered = [tensors["x_seq"], tensors["x_spatial"], tensors["x_future_time"]]
        feed = {name: np.asarray(arr, dtype=np.float32) for name, arr in zip(input_names, ordered)}

    outputs = sess.run(None, feed)
    quantiles = outputs[0]  # expected [1, 14, 3 (TMAX, TMIN, PRCP), 3 (P10, P50, P90)]

    tmax_m = float(scaler.get("tmax_mean", 15.159))
    tmax_s = float(scaler.get("tmax_std", 17.282))
    tmin_m = float(scaler.get("tmin_mean", 5.886))
    tmin_s = float(scaler.get("tmin_std", 16.537))
    prcp_m = float(scaler.get("prcp_mean", 0.600))
    prcp_s = float(scaler.get("prcp_std", 0.957))

    h_idx = slice(0, horizon_days)
    tmax_p10 = [round(float(v) * tmax_s + tmax_m, 2) for v in quantiles[0, h_idx, 0, 0]]
    tmax_p50 = [round(float(v) * tmax_s + tmax_m, 2) for v in quantiles[0, h_idx, 0, 1]]
    tmax_p90 = [round(float(v) * tmax_s + tmax_m, 2) for v in quantiles[0, h_idx, 0, 2]]
    tmin_p50 = [round(float(v) * tmin_s + tmin_m, 2) for v in quantiles[0, h_idx, 1, 1]]
    prcp_p50 = [round(max(0.0, float(v) * prcp_s + prcp_m), 2) for v in quantiles[0, h_idx, 2, 1]]

    # Simple transparent rule flag from forecast P50 (never emits raw hazard_probs)
    hot_days = sum(1 for t in tmax_p50 if t >= 40.0)
    return {
        "tmax_p10_c": max(tmax_p10),
        "tmax_p50_c": max(tmax_p50),
        "tmax_p90_c": max(tmax_p90),
        "tmin_p50_c": round(sum(tmin_p50) / len(tmin_p50), 2),
        "prcp_p50_mm_total": round(sum(prcp_p50), 2),
        "hot_days_ge_40c": hot_days,
        "ehf_alert": hot_days >= 3,
        "model_repo": HF_REPO_ID,
        "input_source": "Open-Meteo archive 30-day daily window",
    }


def handle_forecast_request(
    payload: Dict[str, Any],
    fetch_window: Callable[[float, float], Dict[str, Any]] = fetch_open_meteo_30d,
    infer_fn: Optional[Callable[[Dict[str, List[Any]], Dict[str, float], int], Dict[str, Any]]] = None,
    scaler: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Pure contract handler matching ``backend/services/heatwave_forecast_service.py``."""
    lat = payload.get("lat")
    lon = payload.get("lon")
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not (-90.0 <= float(lat) <= 90.0):
        return {"status": "unavailable", "confidence": "unavailable", "note": "Invalid latitude"}
    if isinstance(lon, bool) or not isinstance(lon, (int, float)) or not (-180.0 <= float(lon) <= 180.0):
        return {"status": "unavailable", "confidence": "unavailable", "note": "Invalid longitude"}

    horizon_days = _clamp_horizon(payload.get("horizon_days"))
    try:
        window = fetch_window(float(lat), float(lon))
        active_scaler = scaler if scaler is not None else {}
        if infer_fn is None:
            onnx_path, active_scaler = load_model_artifacts()
            tensors = build_feature_tensors(
                float(lat),
                float(lon),
                window["elevation_m"],
                window["daily_dates"],
                window["tmax_c"],
                window["tmin_c"],
                window["prcp_mm"],
                active_scaler,
            )
            data = run_onnx_inference(onnx_path, tensors, active_scaler, horizon_days)
        else:
            tensors = build_feature_tensors(
                float(lat),
                float(lon),
                window["elevation_m"],
                window["daily_dates"],
                window["tmax_c"],
                window["tmin_c"],
                window["prcp_mm"],
                active_scaler,
            )
            data = infer_fn(tensors, active_scaler, horizon_days)

        # Strip any accidental probability key before leaving the worker
        cleaned_data = {k: v for k, v in data.items() if str(k).lower() != "probability"}
        return {
            "status": "ok",
            "confidence": "low",
            "forecast_horizon_days": horizon_days,
            "data": cleaned_data,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "confidence": "unavailable",
            "forecast_horizon_days": horizon_days,
            "note": f"Heatwave worker error ({type(exc).__name__})",
        }


def build_fastapi_app() -> Any:
    """Create FastAPI app exposing POST / (and /predict alias) + GET /health."""
    from fastapi import FastAPI, Header, HTTPException, Request

    api = FastAPI(title="ORION Heatwave Forecast Worker", docs_url=None, redoc_url=None)

    @api.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "model": HF_REPO_ID}

    @api.post("/")
    @api.post("/predict")
    async def predict(request: Request, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        expected = os.environ.get("HEATWAVE_FORECAST_TOKEN", "")
        if not _verify_bearer(authorization, expected):
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        return handle_forecast_request(body)

    return api


# --- Modal deployment entrypoint (skipped cleanly when modal is not installed) ---
try:
    import modal

    app = modal.App("orion-heatwave-forecast")
    model_volume = modal.Volume.from_name("orion-heatwave-models", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "fastapi>=0.110.0",
            "huggingface-hub>=0.24.0",
            "numpy>=1.26.0",
            "onnxruntime>=1.18.0",
            "requests>=2.32.0",
        )
    )

    @app.function(
        image=image,
        volumes={"/models": model_volume},
        secrets=[modal.Secret.from_name("orion-heatwave-secret", required=False)],
        min_containers=0,
        timeout=60,
        startup_timeout=300,
    )
    @modal.asgi_app()
    def web() -> Any:
        return build_fastapi_app()
except ImportError:
    app = None
