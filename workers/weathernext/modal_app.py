"""
Modal reference worker for ORION's WeatherNext Cyclones contract.

Model: weathernext-community/weathernext-cyclones (cc-by-4.0, gated=False)
Weights: model.safetensors (899.6 MB, 183.8M params)
       + attention_mask.safetensors (1.266 GB) => ~2.17 GB total checkpoint!
Contract: docs/WEATHERNEXT_CONTRACT.md (POST / -> raw contract JSON)
Backend client: backend/services/weathernext_service.py (6.0s HTTP timeout)

Because full 0.25 deg global rollouts are far too slow for a 6.0s HTTP request
and require two chronological 13-pressure-level HRES analysis frames 6h apart,
this worker implements a **precompute + cache** architecture:
  1. Scheduled cron function runs on ``WEATHERNEXT_GPU`` (default ``L4`` 24 GB
     VRAM; T4 16 GB is not guaranteed to fit full 0.25 deg rollout activations)
     and writes the latest global tropical-cyclone track summary to Modal Dict.
  2. Fast CPU ASGI ``POST /`` endpoint reads the cache (<50ms warm), finds the
     nearest storm to ``{lat, lon}``, and returns contract JSON without raw
     ``probability`` keys. If cache is empty/warming, returns honest
     ``status="unavailable"`` with ``diagnostics.upstream_status``.

Pure-Python handler helpers stay importable without Modal, torch, transformers,
or network access so ``smoke_test.py`` runs fully offline in CI.
"""

from __future__ import annotations

import hmac
import math
import os
from typing import Any, Callable, Dict, List, Optional

HF_REPO_ID = "weathernext-community/weathernext-cyclones"
DEFAULT_GPU = os.environ.get("WEATHERNEXT_GPU", "L4").strip() or "L4"
CACHE_DICT_NAME = "orion-weathernext-cache"
CACHE_KEY_LATEST = "latest_summary"
MAX_DISTANCE_KM = 1000.0


def _verify_bearer(auth_header: Optional[str], expected_token: str) -> bool:
    """Constant-time Bearer check when expected_token is configured."""
    token = expected_token.strip()
    if not token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, token)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _strip_probability(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {k: _strip_probability(v) for k, v in payload.items() if str(k).lower() != "probability"}
    if isinstance(payload, list):
        return [_strip_probability(item) for item in payload]
    return payload


def extract_nearest_storm(
    cached_summary: Optional[Dict[str, Any]],
    lat: float,
    lon: float,
    max_distance_km: float = MAX_DISTANCE_KM,
) -> Dict[str, Any]:
    """Build WeatherNext contract JSON from a precomputed global summary dict."""
    if not isinstance(cached_summary, dict) or cached_summary.get("status") != "ok":
        return {
            "status": "unavailable",
            "diagnostics": {"upstream_status": "cache_empty_or_warming"},
            "nearest_storm": None,
            "note": "WeatherNext precompute cache not populated yet — GDACS remains primary.",
        }

    storms: List[Dict[str, Any]] = cached_summary.get("storms") or []
    nearest: Optional[Dict[str, Any]] = None
    best_dist: Optional[float] = None
    for st in storms:
        if not isinstance(st, dict):
            continue
        s_lat = st.get("lat")
        s_lon = st.get("lon")
        if not isinstance(s_lat, (int, float)) or not isinstance(s_lon, (int, float)):
            continue
        dist = _haversine_km(lat, lon, float(s_lat), float(s_lon))
        if dist <= max_distance_km and (best_dist is None or dist < best_dist):
            best_dist = dist
            nearest = _strip_probability({**st, "distance_km": round(dist, 1)})

    diagnostics = _strip_probability(
        {
            **(cached_summary.get("diagnostics") or {}),
            "model_repo": HF_REPO_ID,
            "run_valid_time": cached_summary.get("valid_time"),
            "active_storms_within_range": 1 if nearest is not None else 0,
        }
    )
    return {
        "status": "ok",
        "diagnostics": diagnostics,
        "nearest_storm": nearest,
    }


def handle_weathernext_request(
    payload: Dict[str, Any],
    read_cache: Callable[[], Optional[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Pure contract handler matching ``backend/services/weathernext_service.py``."""
    lat = payload.get("lat")
    lon = payload.get("lon")
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not (-90.0 <= float(lat) <= 90.0):
        return {
            "status": "unavailable",
            "diagnostics": {"upstream_status": "invalid_latitude"},
            "nearest_storm": None,
        }
    if isinstance(lon, bool) or not isinstance(lon, (int, float)) or not (-180.0 <= float(lon) <= 180.0):
        return {
            "status": "unavailable",
            "diagnostics": {"upstream_status": "invalid_longitude"},
            "nearest_storm": None,
        }
    try:
        cached = read_cache()
        return extract_nearest_storm(cached, float(lat), float(lon))
    except Exception as exc:
        return {
            "status": "unavailable",
            "diagnostics": {"upstream_status": f"cache_read_error_{type(exc).__name__}"},
            "nearest_storm": None,
        }


def run_precompute_stub() -> Dict[str, Any]:
    """Fail-honest placeholder until deployer wires live 13-level HRES input feed.

    Requires two chronological global 0.25 deg HRES analysis frames 6h apart
    (temperature, geopotential, wind, humidity across 13 pressure levels + static
    fields) fed into ``WeatherNext2ForWeatherForecasting``. Do not fabricate storms
    when HRES analysis frames are absent.
    """
    return {
        "status": "unavailable",
        "upstream_status": "hres_ingestion_unconfigured",
        "model_repo": HF_REPO_ID,
        "storms": [],
    }


def build_fastapi_app(read_cache: Callable[[], Optional[Dict[str, Any]]]) -> Any:
    """Create fast CPU FastAPI app exposing POST / + GET /health."""
    from fastapi import FastAPI, Header, HTTPException, Request

    api = FastAPI(title="ORION WeatherNext Cyclones Worker", docs_url=None, redoc_url=None)

    @api.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "model": HF_REPO_ID, "gpu_tier": DEFAULT_GPU}

    @api.post("/")
    async def predict(request: Request, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        expected = os.environ.get("WEATHERNEXT_TOKEN", "")
        if not _verify_bearer(authorization, expected):
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        return handle_weathernext_request(body, read_cache=read_cache)

    return api


# --- Modal deployment entrypoint (skipped cleanly when modal is not installed) ---
try:
    import modal

    app = modal.App("orion-weathernext-cyclones")
    cache_dict = modal.Dict.from_name(CACHE_DICT_NAME, create_if_missing=True)
    model_volume = modal.Volume.from_name("orion-weathernext-models", create_if_missing=True)

    web_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi>=0.110.0")
    gpu_image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "accelerate>=0.34.0",
        "huggingface-hub>=0.24.0",
        "numpy>=1.26.0",
        "safetensors>=0.4.5",
        "torch>=2.3.0",
        "transformers>=5.26.0",
    )

    @app.function(
        image=gpu_image,
        gpu=DEFAULT_GPU,
        volumes={"/models": model_volume},
        schedule=modal.Cron("0 */6 * * *"),
        timeout=900,
        startup_timeout=600,
    )
    def precompute_cyclones() -> Dict[str, Any]:
        # Replace run_precompute_stub() once two chronological 6h HRES frames are wired.
        summary = run_precompute_stub()
        cache_dict[CACHE_KEY_LATEST] = summary
        return summary

    @app.function(
        image=web_image,
        secrets=[modal.Secret.from_name("orion-weathernext-secret", required=False)],
        min_containers=0,
        timeout=30,
        startup_timeout=120,
    )
    @modal.asgi_app()
    def web() -> Any:
        return build_fastapi_app(read_cache=lambda: cache_dict.get(CACHE_KEY_LATEST))
except ImportError:
    app = None
