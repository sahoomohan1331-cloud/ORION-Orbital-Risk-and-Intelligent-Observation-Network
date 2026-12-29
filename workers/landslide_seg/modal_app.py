"""
Modal reference worker for ORION's landslide_image_check contract.

Model: harshinde/DeepSlide_Models (mit, gated=False, deeplabv3.pth = 107.2 MB)
Dataset: ibm-nasa-geospatial/Landslide4sense (14-band 128x128 10m chips:
         12 Sentinel-2 bands + ALOS PALSAR slope + DEM)
Contract: docs/LANDSLIDE_SEG_CONTRACT.md (POST / -> raw contract JSON)
Backend client: backend/services/landslide_seg_service.py

Pure-Python handler helpers stay importable without Modal, rasterio, torch,
or network access so ``smoke_test.py`` runs fully offline in CI.
"""

from __future__ import annotations

import hmac
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

HF_REPO_ID = "harshinde/DeepSlide_Models"
WEIGHTS_FILENAME = "deeplabv3.pth"
VOLUME_MODEL_DIR = "/models/landslide_seg"
EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
MAX_CLOUD_COVER_PCT = 50.0


def _verify_bearer(auth_header: Optional[str], expected_token: str) -> bool:
    """Constant-time Bearer check when expected_token is configured."""
    token = expected_token.strip()
    if not token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, token)


def search_latest_sentinel2_scene(
    lat: float,
    lon: float,
    lookback_days: int = 20,
    timeout: float = 10.0,
) -> Optional[Dict[str, Any]]:
    """Query Element84 Earth Search STAC for the latest Sentinel-2 L2A item."""
    import requests

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=lookback_days)
    delta = 0.02
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [lon - delta, lat - delta, lon + delta, lat + delta],
        "datetime": f"{start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}/{end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "limit": 5,
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    resp = requests.post(EARTH_SEARCH_STAC_URL, json=body, timeout=timeout)
    resp.raise_for_status()
    features = (resp.json() or {}).get("features") or []
    if not features:
        return None
    item = features[0]
    props = item.get("properties") or {}
    return {
        "id": item.get("id"),
        "scene_date": str(props.get("datetime") or "")[:10] or None,
        "cloud_cover_pct": props.get("eo:cloud_cover"),
        "assets": item.get("assets") or {},
    }


def download_weights_lazy(model_dir: str = VOLUME_MODEL_DIR) -> Path:
    """Lazily download deeplabv3.pth into Modal Volume cache."""
    base = Path(model_dir)
    base.mkdir(parents=True, exist_ok=True)
    weights_path = base / WEIGHTS_FILENAME
    if not weights_path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=HF_REPO_ID, filename=WEIGHTS_FILENAME, local_dir=str(base))
    return weights_path


def default_predict_chip(scene: Dict[str, Any], lat: float, lon: float) -> Dict[str, Any]:
    """Fail-honest placeholder until deployer wires exact 14-band Landslide4Sense adapter.

    ``harshinde/DeepSlide_Models`` distributes raw PyTorch ``.pth`` weights without
    a ``config.json`` specifying the encoder library/backbone constructor or exact
    14-band channel ordering (12 Sentinel-2 bands + ALOS PALSAR slope + DEM).
    Rather than silently feeding mismatched bands into wrong weights, this default
    adapter ensures the weights file is cached and raises ``NotImplementedError``
    so the endpoint returns honest ``status: "unavailable"`` until configured.
    """
    download_weights_lazy()
    raise NotImplementedError(
        "Deployer must confirm segmentation encoder architecture and wire 14-band "
        "Sentinel-2 + ALOS PALSAR DEM/slope windowed COG read for deeplabv3.pth"
    )


def handle_landslide_check(
    payload: Dict[str, Any],
    stac_search: Callable[[float, float], Optional[Dict[str, Any]]] = search_latest_sentinel2_scene,
    predict_fn: Callable[[Dict[str, Any], float, float], Dict[str, Any]] = default_predict_chip,
) -> Dict[str, Any]:
    """Pure contract handler matching ``backend/services/landslide_seg_service.py``."""
    lat = payload.get("lat")
    lon = payload.get("lon")
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not (-90.0 <= float(lat) <= 90.0):
        return {"status": "unavailable", "confidence": "unavailable", "note": "Invalid latitude"}
    if isinstance(lon, bool) or not isinstance(lon, (int, float)) or not (-180.0 <= float(lon) <= 180.0):
        return {"status": "unavailable", "confidence": "unavailable", "note": "Invalid longitude"}

    try:
        scene = stac_search(float(lat), float(lon))
        if not scene:
            return {
                "status": "unavailable",
                "confidence": "unavailable",
                "note": "No recent Sentinel-2 L2A scene found for coordinate",
            }

        cloud_raw = scene.get("cloud_cover_pct")
        cloud_pct: Optional[float] = None
        if cloud_raw is not None and not isinstance(cloud_raw, bool) and isinstance(cloud_raw, (int, float)):
            if math.isfinite(float(cloud_raw)):
                cloud_pct = round(float(cloud_raw), 1)

        if cloud_pct is not None and cloud_pct > MAX_CLOUD_COVER_PCT:
            return {
                "status": "cloud_masked",
                "confidence": "unavailable",
                "data": {
                    "cloud_cover_pct": cloud_pct,
                    "scene_date": scene.get("scene_date"),
                    "landslide_fraction": None,
                    "mask_url": None,
                    "sensor": "Sentinel-2/HLS (optical)",
                },
            }

        pred = predict_fn(scene, float(lat), float(lon))
        cleaned = {k: v for k, v in pred.items() if str(k).lower() != "probability"}
        cleaned.setdefault("scene_date", scene.get("scene_date"))
        cleaned.setdefault("cloud_cover_pct", cloud_pct)
        cleaned.setdefault("sensor", "Sentinel-2/HLS (optical)")
        cleaned.setdefault("model_repo", HF_REPO_ID)
        return {
            "status": "ok",
            "confidence": "low",
            "data": cleaned,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "confidence": "unavailable",
            "note": f"Landslide seg worker unavailable ({type(exc).__name__})",
        }


def build_fastapi_app() -> Any:
    """Create FastAPI app exposing POST / + GET /health."""
    from fastapi import FastAPI, Header, HTTPException, Request

    api = FastAPI(title="ORION Landslide Segmentation Worker", docs_url=None, redoc_url=None)

    @api.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "model": HF_REPO_ID}

    @api.post("/")
    async def check(request: Request, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        expected = os.environ.get("LANDSLIDE_SEG_TOKEN", "")
        if not _verify_bearer(authorization, expected):
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        return handle_landslide_check(body)

    return api


# --- Modal deployment entrypoint (skipped cleanly when modal is not installed) ---
try:
    import modal

    app = modal.App("orion-landslide-seg")
    model_volume = modal.Volume.from_name("orion-landslide-models", create_if_missing=True)
    gpu_choice = os.environ.get("LANDSLIDE_SEG_GPU", "").strip() or None
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "fastapi>=0.110.0",
            "huggingface-hub>=0.24.0",
            "numpy>=1.26.0",
            "pystac-client>=0.8.0",
            "rasterio>=1.3.10",
            "requests>=2.32.0",
            "torch>=2.3.0",
        )
    )

    @app.function(
        image=image,
        gpu=gpu_choice,
        volumes={"/models": model_volume},
        secrets=[modal.Secret.from_name("orion-landslide-secret", required=False)],
        min_containers=0,
        timeout=120,
        startup_timeout=600,
    )
    @modal.asgi_app()
    def web() -> Any:
        return build_fastapi_app()
except ImportError:
    app = None
