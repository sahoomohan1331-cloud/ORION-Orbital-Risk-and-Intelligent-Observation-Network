"""
DeepSlide / Landslide4Sense Experimental Optical Landslide Segmentation Service.

Optional additive landslide imagery-check source alongside NASA LHASA v2
(XGBoost NRT point hazard index). Targets an externally hosted inference
endpoint (``LANDSLIDE_SEG_ENDPOINT`` + optional ``LANDSLIDE_SEG_TOKEN``) that
owns Sentinel-2 / HLS chip fetching, cloud masking, and segmentation inference.

Model reference verified on Hugging Face: ``harshinde/DeepSlide_Models``
(``license: mit``, ``gated: false``, ``inference: None``, trained on
``ibm-nasa-geospatial/Landslide4sense``; ``deeplabv3.pth`` ~107 MB plus
alternate backbones). Because Render free tier (~512 MB RAM) cannot bundle
PyTorch + segmentation stacks in-process, and optical Sentinel-2 is cloud-blind
during heavy monsoon rainfall that triggers landslides, this service uses plain
``requests`` (zero new dependencies), returns honest ``not_configured`` /
``cloud_masked`` / ``unavailable`` states, strips uncalibrated ``probability``
keys, caps experimental confidence at ``"low"``, and never replaces NASA LHASA v2.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import requests

from services.circuit_breaker import breakers

logger = logging.getLogger("orion.landslide_seg")

LANDSLIDE_SEG_SOURCE_ID = "deepslide_landslide4sense_experimental"
LANDSLIDE_SEG_NOTE = (
    "Experimental optical landslide segmentation check — not a replacement for "
    "NASA LHASA v2 point feed. Sentinel-2/HLS optical imagery is cloud-blind "
    "during monsoon and heavy-rainfall landslide events."
)

LANDSLIDE_SEG_CACHE_TTL_SECONDS = 900.0   # 15 minutes
LANDSLIDE_SEG_ERROR_TTL_SECONDS = 300.0   # 5 minutes negative cache
LANDSLIDE_SEG_CACHE_MAX_ENTRIES = 200
LANDSLIDE_SEG_BREAKER_NAME = "landslide_seg"
LANDSLIDE_SEG_BREAKER_COOLDOWN_SECONDS = 180.0
LANDSLIDE_SEG_MAX_TIMEOUT_SECONDS = 6.0
LANDSLIDE_SEG_MAX_CLOUD_COVER_PCT = 50.0

_VALID_CONFIDENCE = {"high", "medium", "low", "unavailable"}

_CACHE: "OrderedDict[Tuple[float, float], Dict[str, Any]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_landslide_seg_cache() -> None:
    """Clear in-memory landslide segmentation response cache (useful in tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _cache_get(key: Tuple[float, float]) -> Tuple[bool, Optional[Dict[str, Any]]]:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if entry is None:
            return False, None
        if (now - float(entry["ts"])) >= float(entry["ttl"]):
            _CACHE.pop(key, None)
            return False, None
        _CACHE.move_to_end(key)
        return True, entry["value"]


def _cache_set(key: Tuple[float, float], value: Dict[str, Any], ttl: float) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = {"ts": time.monotonic(), "ttl": ttl, "value": value}
        _CACHE.move_to_end(key)
        while len(_CACHE) > LANDSLIDE_SEG_CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)


def _base_response(status: str, confidence: str = "unavailable") -> Dict[str, Any]:
    return {
        "source": LANDSLIDE_SEG_SOURCE_ID,
        "experimental": True,
        "status": status,
        "confidence": confidence if confidence in _VALID_CONFIDENCE else "unavailable",
        "has_probability": False,
        "data": None,
        "note": LANDSLIDE_SEG_NOTE,
    }


def _has_numeric_probability(payload: Any) -> bool:
    if not isinstance(payload, dict) or "probability" not in payload:
        return False
    val = payload.get("probability")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _strip_probability_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Strip uncalibrated probability fields recursively at top/nested dict level."""
    cleaned: Dict[str, Any] = {}
    for key, val in payload.items():
        if key == "probability":
            continue
        cleaned[key] = _strip_probability_keys(val) if isinstance(val, dict) else val
    return cleaned


def _normalize_payload(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Landslide segmentation response payload must be a JSON object")

    has_prob = _has_numeric_probability(raw) or _has_numeric_probability(raw.get("data"))
    raw_status = str(raw.get("status") or "ok").strip().lower()
    raw_data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    cloud_raw = raw.get("cloud_cover_pct", raw_data.get("cloud_cover_pct"))
    cloud_pct: Optional[float] = None
    if cloud_raw is not None and not isinstance(cloud_raw, bool) and isinstance(cloud_raw, (int, float)):
        if math.isfinite(float(cloud_raw)):
            cloud_pct = round(float(cloud_raw), 1)

    if raw_status == "cloud_masked" or (cloud_pct is not None and cloud_pct > LANDSLIDE_SEG_MAX_CLOUD_COVER_PCT):
        resp = _base_response(status="cloud_masked", confidence="unavailable")
        resp["has_probability"] = has_prob
        resp["data"] = {
            "cloud_cover_pct": cloud_pct,
            "scene_date": raw.get("scene_date", raw_data.get("scene_date")),
            "landslide_fraction": None,
            "mask_url": None,
            "sensor": "Sentinel-2/HLS (optical)",
        }
        return resp

    if raw_status != "ok":
        resp = _base_response(status="unavailable", confidence="unavailable")
        resp["has_probability"] = has_prob
        return resp

    cleaned_meta = _strip_probability_keys(
        {
            k: v
            for k, v in raw.items()
            if k not in {"source", "experimental", "status", "confidence", "has_probability", "note", "data"}
        }
    )
    cleaned_data = _strip_probability_keys(raw_data)
    merged_data: Dict[str, Any] = {
        **cleaned_meta,
        **cleaned_data,
    }
    merged_data.setdefault("cloud_cover_pct", cloud_pct)
    merged_data.setdefault("sensor", "Sentinel-2/HLS (optical)")

    # Optical landslide segmentation stays experimental; cap confidence at "low".
    req_conf = str(raw.get("confidence") or "low").strip().lower()
    conf = "unavailable" if req_conf == "unavailable" else "low"

    resp = _base_response(status="ok", confidence=conf)
    resp["has_probability"] = has_prob
    resp["data"] = merged_data
    return resp


def get_landslide_image_check(
    lat: float,
    lon: float,
    timeout: float = LANDSLIDE_SEG_MAX_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Query optional landslide segmentation inference endpoint for (lat, lon).

    Returns a normalized dict with ``experimental=True`` and never raises.
    When ``LANDSLIDE_SEG_ENDPOINT`` is unset, returns ``status="not_configured"``
    immediately without performing any network call or touching the breaker.
    """
    endpoint = os.environ.get("LANDSLIDE_SEG_ENDPOINT", "").strip()
    if not endpoint:
        return _base_response(status="not_configured", confidence="unavailable")

    cache_key = (round(float(lat), 2), round(float(lon), 2))
    hit, cached = _cache_get(cache_key)
    if hit and cached is not None:
        return cached

    if breakers.is_open(LANDSLIDE_SEG_BREAKER_NAME):
        logger.debug("Landslide segmentation breaker open — fast unavailable")
        return _base_response(status="unavailable", confidence="unavailable")

    token = os.environ.get("LANDSLIDE_SEG_TOKEN", "").strip()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    capped_timeout = max(0.5, min(float(timeout), LANDSLIDE_SEG_MAX_TIMEOUT_SECONDS))
    try:
        resp = requests.post(
            endpoint,
            json={"lat": float(lat), "lon": float(lon)},
            headers=headers,
            timeout=capped_timeout,
        )
        resp.raise_for_status()
        normalized = _normalize_payload(resp.json())
        breakers.record_success(LANDSLIDE_SEG_BREAKER_NAME)
        _cache_set(cache_key, normalized, LANDSLIDE_SEG_CACHE_TTL_SECONDS)
        return normalized
    except Exception as exc:
        logger.warning("Landslide segmentation check failed (%s)", type(exc).__name__)
        breakers.record_failure(
            LANDSLIDE_SEG_BREAKER_NAME,
            cooldown_seconds=LANDSLIDE_SEG_BREAKER_COOLDOWN_SECONDS,
        )
        fallback = _base_response(status="unavailable", confidence="unavailable")
        _cache_set(cache_key, fallback, LANDSLIDE_SEG_ERROR_TTL_SECONDS)
        return fallback
