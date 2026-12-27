"""
WeatherNext Cyclones Experimental External Feed Service.

Optional second cyclone source alongside GDACS, targeting an externally hosted
inference endpoint for ``weathernext-community/weathernext-cyclones``
(WeatherNext 2 tropical-cyclone variant, ~899.6 MB safetensors, 13 pressure
levels on a global 0.25 deg grid).

Because Render free-tier memory cannot host the 899 MB weights in-process and
ORION does not ingest global 13-level atmospheric state tensors directly, this
service uses a plain HTTP call to an optional user-configured endpoint
(``WEATHERNEXT_ENDPOINT`` + optional ``WEATHERNEXT_TOKEN``).

When unconfigured, upstream errors, or circuit-breaker open, this service
returns an honest ``not_configured`` / ``unavailable`` summary with
``experimental=True`` and never raises or fabricates cyclone probabilities.
GDACS always remains ORION's primary cyclone source.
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

logger = logging.getLogger("orion.weathernext")

WEATHERNEXT_SOURCE_ID = "weathernext_cyclones_experimental"
WEATHERNEXT_NOTE = "Experimental HF cyclone model feed — not a replacement for GDACS."

WEATHERNEXT_CACHE_TTL_SECONDS = 900.0   # 15 minutes
WEATHERNEXT_ERROR_TTL_SECONDS = 300.0   # 5 minutes negative cache
WEATHERNEXT_CACHE_MAX_ENTRIES = 200
WEATHERNEXT_BREAKER_NAME = "weathernext_cyclones"
WEATHERNEXT_BREAKER_COOLDOWN_SECONDS = 180.0
WEATHERNEXT_MAX_TIMEOUT_SECONDS = 6.0

_CACHE: "OrderedDict[Tuple[float, float], Dict[str, Any]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_weathernext_cache() -> None:
    """Clear in-memory WeatherNext response cache (useful in tests)."""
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
        while len(_CACHE) > WEATHERNEXT_CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)


def _base_summary(status: str, available: bool = False) -> Dict[str, Any]:
    return {
        "available": available,
        "status": status,
        "source": WEATHERNEXT_SOURCE_ID,
        "experimental": True,
        "has_probability": False,
        "diagnostics": {},
        "nearest_storm": None,
        "note": WEATHERNEXT_NOTE,
    }


def _has_numeric_probability(payload: Any) -> bool:
    if not isinstance(payload, dict) or "probability" not in payload:
        return False
    val = payload.get("probability")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _strip_probability_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure WeatherNext outputs do not surface uncalibrated probability fields."""
    return {k: v for k, v in payload.items() if k != "probability"}


def _normalize_payload(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("WeatherNext response payload must be a JSON object")

    raw_diag = raw.get("diagnostics")
    raw_storm = raw.get("nearest_storm")
    has_prob = (
        _has_numeric_probability(raw)
        or _has_numeric_probability(raw_diag)
        or _has_numeric_probability(raw_storm)
    )
    diagnostics = _strip_probability_keys(raw_diag) if isinstance(raw_diag, dict) else {}
    nearest_storm: Optional[Dict[str, Any]] = (
        _strip_probability_keys(raw_storm) if isinstance(raw_storm, dict) else None
    )

    summary = _base_summary(status="ok", available=True)
    summary["has_probability"] = has_prob
    summary["diagnostics"] = diagnostics
    summary["nearest_storm"] = nearest_storm
    return summary


def get_weathernext_cyclone_summary(
    lat: float,
    lon: float,
    timeout: float = WEATHERNEXT_MAX_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Query optional WeatherNext Cyclones inference endpoint for (lat, lon).

    Returns a normalized dict with ``experimental=True`` and never raises.
    When ``WEATHERNEXT_ENDPOINT`` is unset, returns ``status="not_configured"``
    immediately without performing any network call or affecting the breaker.
    """
    endpoint = os.environ.get("WEATHERNEXT_ENDPOINT", "").strip()
    if not endpoint:
        return _base_summary(status="not_configured", available=False)

    cache_key = (round(float(lat), 2), round(float(lon), 2))
    hit, cached = _cache_get(cache_key)
    if hit and cached is not None:
        return cached

    if breakers.is_open(WEATHERNEXT_BREAKER_NAME):
        logger.debug("WeatherNext breaker open — fast unavailable")
        return _base_summary(status="unavailable", available=False)

    token = os.environ.get("WEATHERNEXT_TOKEN", "").strip()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    capped_timeout = max(0.5, min(float(timeout), WEATHERNEXT_MAX_TIMEOUT_SECONDS))
    try:
        resp = requests.post(
            endpoint,
            json={"lat": float(lat), "lon": float(lon)},
            headers=headers,
            timeout=capped_timeout,
        )
        resp.raise_for_status()
        summary = _normalize_payload(resp.json())
        breakers.record_success(WEATHERNEXT_BREAKER_NAME)
        _cache_set(cache_key, summary, WEATHERNEXT_CACHE_TTL_SECONDS)
        return summary
    except Exception as exc:
        logger.warning("WeatherNext Cyclones fetch failed (%s)", type(exc).__name__)
        breakers.record_failure(
            WEATHERNEXT_BREAKER_NAME,
            cooldown_seconds=WEATHERNEXT_BREAKER_COOLDOWN_SECONDS,
        )
        fallback = _base_summary(status="unavailable", available=False)
        _cache_set(cache_key, fallback, WEATHERNEXT_ERROR_TTL_SECONDS)
        return fallback
