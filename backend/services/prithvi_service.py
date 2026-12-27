"""
Prithvi-EO-2.0-300M-TL-Sen1Floods11 Experimental Optical Flood-Water Mask Service.

Optional additive flood source alongside GloFAS (river discharge) and
Copernicus GFM (20 m Sentinel-1 SAR). Targets an externally hosted inference
endpoint (``PRITHVI_ENDPOINT`` + optional ``PRITHVI_TOKEN``) that owns
Sentinel-2 / HLS chip fetching, cloud masking, and model inference.

Because Render free-tier memory (~512 MB) cannot host the 1.28 GB weights +
PyTorch/TerraTorch stack in-process, and optical Sentinel-2 is cloud-blind
during monsoon/cyclone events, this service uses plain ``requests`` (zero new
dependencies), returns honest ``not_configured`` / ``cloud_masked`` /
``unavailable`` states, strips any uncalibrated ``probability`` keys, and never
replaces GloFAS or Copernicus GFM SAR.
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

logger = logging.getLogger("orion.prithvi")

PRITHVI_SOURCE_ID = "prithvi_eo_2_0_sen1floods11_experimental"
PRITHVI_NOTE = (
    "Experimental Prithvi-EO-2.0 optical flood mask — not a replacement for "
    "GloFAS or Copernicus GFM SAR. Sentinel-2 optical imagery is cloud-blind "
    "during monsoon and cyclone events."
)

PRITHVI_CACHE_TTL_SECONDS = 900.0   # 15 minutes
PRITHVI_ERROR_TTL_SECONDS = 300.0   # 5 minutes negative cache
PRITHVI_CACHE_MAX_ENTRIES = 200
PRITHVI_BREAKER_NAME = "prithvi_flood"
PRITHVI_BREAKER_COOLDOWN_SECONDS = 180.0
PRITHVI_MAX_TIMEOUT_SECONDS = 6.0
PRITHVI_MAX_CLOUD_COVER_PCT = 50.0

_VALID_CONFIDENCE = {"high", "medium", "low", "unavailable"}

_CACHE: "OrderedDict[Tuple[float, float], Dict[str, Any]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_prithvi_cache() -> None:
    """Clear in-memory Prithvi flood-mask response cache (useful in tests)."""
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
        while len(_CACHE) > PRITHVI_CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)


def _base_response(status: str, confidence: str = "unavailable") -> Dict[str, Any]:
    return {
        "source": PRITHVI_SOURCE_ID,
        "experimental": True,
        "status": status,
        "confidence": confidence if confidence in _VALID_CONFIDENCE else "unavailable",
        "has_probability": False,
        "data": None,
        "note": PRITHVI_NOTE,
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
        raise ValueError("Prithvi response payload must be a JSON object")

    has_prob = _has_numeric_probability(raw) or _has_numeric_probability(raw.get("data"))
    raw_status = str(raw.get("status") or "ok").strip().lower()
    raw_data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    cloud_raw = raw.get("cloud_cover_pct", raw_data.get("cloud_cover_pct"))
    cloud_pct: Optional[float] = None
    if cloud_raw is not None and not isinstance(cloud_raw, bool) and isinstance(cloud_raw, (int, float)):
        if math.isfinite(float(cloud_raw)):
            cloud_pct = round(float(cloud_raw), 1)

    if raw_status == "cloud_masked" or (cloud_pct is not None and cloud_pct > PRITHVI_MAX_CLOUD_COVER_PCT):
        resp = _base_response(status="cloud_masked", confidence="unavailable")
        resp["has_probability"] = has_prob
        resp["data"] = {
            "cloud_cover_pct": cloud_pct,
            "scene_date": raw.get("scene_date", raw_data.get("scene_date")),
            "water_fraction": None,
            "mask_url": None,
            "sensor": "Sentinel-2/HLS (optical)",
        }
        return resp

    if raw_status != "ok":
        resp = _base_response(status="unavailable", confidence="unavailable")
        resp["has_probability"] = has_prob
        return resp

    cleaned_meta = _strip_probability_keys(
        {k: v for k, v in raw.items() if k not in {"source", "experimental", "status", "confidence", "has_probability", "note", "data"}}
    )
    cleaned_data = _strip_probability_keys(raw_data)
    merged_data: Dict[str, Any] = {
        **cleaned_meta,
        **cleaned_data,
    }
    merged_data.setdefault("cloud_cover_pct", cloud_pct)
    merged_data.setdefault("sensor", "Sentinel-2/HLS (optical)")

    # Optical flood masks stay experimental; map confidence conservatively.
    req_conf = str(raw.get("confidence") or "low").strip().lower()
    conf = req_conf if req_conf in _VALID_CONFIDENCE and req_conf != "high" else "low"

    resp = _base_response(status="ok", confidence=conf)
    resp["has_probability"] = has_prob
    resp["data"] = merged_data
    return resp


def get_prithvi_flood_mask(
    lat: float,
    lon: float,
    timeout: float = PRITHVI_MAX_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Query optional Prithvi-EO-2.0 flood-water mask inference endpoint for (lat, lon).

    Returns a normalized dict with ``experimental=True`` and never raises.
    When ``PRITHVI_ENDPOINT`` is unset, returns ``status="not_configured"``
    immediately without performing any network call or touching the breaker.
    """
    endpoint = os.environ.get("PRITHVI_ENDPOINT", "").strip()
    if not endpoint:
        return _base_response(status="not_configured", confidence="unavailable")

    cache_key = (round(float(lat), 2), round(float(lon), 2))
    hit, cached = _cache_get(cache_key)
    if hit and cached is not None:
        return cached

    if breakers.is_open(PRITHVI_BREAKER_NAME):
        logger.debug("Prithvi breaker open — fast unavailable")
        return _base_response(status="unavailable", confidence="unavailable")

    token = os.environ.get("PRITHVI_TOKEN", "").strip()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    capped_timeout = max(0.5, min(float(timeout), PRITHVI_MAX_TIMEOUT_SECONDS))
    try:
        resp = requests.post(
            endpoint,
            json={"lat": float(lat), "lon": float(lon)},
            headers=headers,
            timeout=capped_timeout,
        )
        resp.raise_for_status()
        normalized = _normalize_payload(resp.json())
        breakers.record_success(PRITHVI_BREAKER_NAME)
        _cache_set(cache_key, normalized, PRITHVI_CACHE_TTL_SECONDS)
        return normalized
    except Exception as exc:
        logger.warning("Prithvi flood mask fetch failed (%s)", type(exc).__name__)
        breakers.record_failure(
            PRITHVI_BREAKER_NAME,
            cooldown_seconds=PRITHVI_BREAKER_COOLDOWN_SECONDS,
        )
        fallback = _base_response(status="unavailable", confidence="unavailable")
        _cache_set(cache_key, fallback, PRITHVI_ERROR_TTL_SECONDS)
        return fallback
