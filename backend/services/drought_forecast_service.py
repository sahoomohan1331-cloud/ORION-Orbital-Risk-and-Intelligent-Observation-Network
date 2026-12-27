"""
Experimental SPEI Drought Forecast Service (Option A).

Optional additive drought forecasting source alongside the current
SPEI/soil-moisture rule check in ``primary_predictor.drought``. Targets an
externally hosted inference endpoint (``DROUGHT_FORECAST_ENDPOINT`` + optional
``DROUGHT_FORECAST_TOKEN``) that owns historical meteorological/reanalysis
window retrieval and seasonal SPEI-3 / SPEI-6 forecast inference.

HF model discovery (Dec 2026) found no verified, well-documented global
SPEI-3 / SPEI-6 meteorological forecaster on Hugging Face (for example,
``Nebiyu7/beetle-drought-prediction`` predicts SPEI from anatomical beetle
specimen photos + ecological metadata, not weather forecasts at arbitrary
``(lat, lon)`` coordinates). Therefore this contract is model-agnostic:
deployer supplies the endpoint and must confirm the chosen model's license
(``license to be confirmed by deployer``).

Uses plain ``requests`` (zero new dependencies), returns honest
``not_configured`` / ``unavailable`` states, strips uncalibrated
``probability`` keys, caps experimental confidence at ``"low"``, never
fabricates point probability or SPEI values, and never replaces the current
SPEI/soil-moisture rule check.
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

logger = logging.getLogger("orion.drought_forecast")

DROUGHT_FORECAST_SOURCE_ID = "drought_forecaster_experimental"
DROUGHT_FORECAST_NOTE = (
    "Experimental SPEI drought forecast — not a replacement for the current "
    "SPEI/soil-moisture rule check."
)

DROUGHT_FORECAST_CACHE_TTL_SECONDS = 900.0   # 15 minutes
DROUGHT_FORECAST_ERROR_TTL_SECONDS = 300.0   # 5 minutes negative cache
DROUGHT_FORECAST_CACHE_MAX_ENTRIES = 200
DROUGHT_FORECAST_BREAKER_NAME = "drought_forecast"
DROUGHT_FORECAST_BREAKER_COOLDOWN_SECONDS = 180.0
DROUGHT_FORECAST_MAX_TIMEOUT_SECONDS = 6.0

_VALID_CONFIDENCE = {"high", "medium", "low", "unavailable"}

_CACHE: "OrderedDict[Tuple[float, float, Optional[int]], Dict[str, Any]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_drought_forecast_cache() -> None:
    """Clear in-memory drought forecast response cache (useful in tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _cache_get(
    key: Tuple[float, float, Optional[int]],
) -> Tuple[bool, Optional[Dict[str, Any]]]:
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


def _cache_set(
    key: Tuple[float, float, Optional[int]],
    value: Dict[str, Any],
    ttl: float,
) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = {"ts": time.monotonic(), "ttl": ttl, "value": value}
        _CACHE.move_to_end(key)
        while len(_CACHE) > DROUGHT_FORECAST_CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)


def _base_response(
    status: str,
    confidence: str = "unavailable",
    forecast_horizon_days: Optional[int] = None,
) -> Dict[str, Any]:
    resp: Dict[str, Any] = {
        "source": DROUGHT_FORECAST_SOURCE_ID,
        "experimental": True,
        "status": status,
        "confidence": confidence if confidence in _VALID_CONFIDENCE else "unavailable",
        "has_probability": False,
        "data": None,
        "note": DROUGHT_FORECAST_NOTE,
    }
    if forecast_horizon_days is not None:
        resp["forecast_horizon_days"] = int(forecast_horizon_days)
    return resp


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


def _parse_horizon(val: Any) -> Optional[int]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(float(val)):
        return None
    h = int(val)
    if h < 1 or h > 180:
        return None
    return h


def _normalize_payload(raw: Any, requested_horizon: Optional[int] = None) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Drought forecast response payload must be a JSON object")

    has_prob = _has_numeric_probability(raw) or _has_numeric_probability(raw.get("data"))
    raw_status = str(raw.get("status") or "ok").strip().lower()
    raw_data = raw.get("data") if isinstance(raw.get("data"), dict) else {}

    horizon = (
        _parse_horizon(raw.get("forecast_horizon_days"))
        or _parse_horizon(raw_data.get("forecast_horizon_days"))
        or _parse_horizon(requested_horizon)
    )

    if raw_status != "ok":
        resp = _base_response(
            status="unavailable",
            confidence="unavailable",
            forecast_horizon_days=horizon,
        )
        resp["has_probability"] = has_prob
        return resp

    cleaned_meta = _strip_probability_keys(
        {
            k: v
            for k, v in raw.items()
            if k
            not in {
                "source",
                "experimental",
                "status",
                "confidence",
                "has_probability",
                "forecast_horizon_days",
                "note",
                "data",
            }
        }
    )
    cleaned_data = _strip_probability_keys(raw_data)
    merged_data: Dict[str, Any] = {
        **cleaned_meta,
        **cleaned_data,
    }

    # Experimental drought forecast confidence is capped at "low".
    req_conf = str(raw.get("confidence") or "low").strip().lower()
    conf = "unavailable" if req_conf == "unavailable" else "low"

    resp = _base_response(
        status="ok",
        confidence=conf,
        forecast_horizon_days=horizon,
    )
    resp["has_probability"] = has_prob
    resp["data"] = merged_data
    return resp


def get_drought_forecast(
    lat: float,
    lon: float,
    horizon_days: Optional[int] = None,
    timeout: float = DROUGHT_FORECAST_MAX_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Query optional external SPEI drought forecast endpoint for (lat, lon).

    Returns a normalized dict with ``experimental=True`` and never raises.
    When ``DROUGHT_FORECAST_ENDPOINT`` is unset, returns
    ``status="not_configured"`` immediately without making any network call
    or touching the breaker.
    """
    req_horizon = _parse_horizon(horizon_days) if horizon_days is not None else None
    endpoint = os.environ.get("DROUGHT_FORECAST_ENDPOINT", "").strip()
    if not endpoint:
        return _base_response(
            status="not_configured",
            confidence="unavailable",
            forecast_horizon_days=req_horizon,
        )

    cache_key = (round(float(lat), 2), round(float(lon), 2), req_horizon)
    hit, cached = _cache_get(cache_key)
    if hit and cached is not None:
        return cached

    if breakers.is_open(DROUGHT_FORECAST_BREAKER_NAME):
        logger.debug("Drought forecast breaker open — fast unavailable")
        return _base_response(
            status="unavailable",
            confidence="unavailable",
            forecast_horizon_days=req_horizon,
        )

    token = os.environ.get("DROUGHT_FORECAST_TOKEN", "").strip()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    body: Dict[str, Any] = {"lat": float(lat), "lon": float(lon)}
    if req_horizon is not None:
        body["horizon_days"] = req_horizon

    capped_timeout = max(0.5, min(float(timeout), DROUGHT_FORECAST_MAX_TIMEOUT_SECONDS))
    try:
        resp = requests.post(
            endpoint,
            json=body,
            headers=headers,
            timeout=capped_timeout,
        )
        resp.raise_for_status()
        normalized = _normalize_payload(resp.json(), requested_horizon=req_horizon)
        breakers.record_success(DROUGHT_FORECAST_BREAKER_NAME)
        _cache_set(cache_key, normalized, DROUGHT_FORECAST_CACHE_TTL_SECONDS)
        return normalized
    except Exception as exc:
        logger.warning("Drought forecast fetch failed (%s)", type(exc).__name__)
        breakers.record_failure(
            DROUGHT_FORECAST_BREAKER_NAME,
            cooldown_seconds=DROUGHT_FORECAST_BREAKER_COOLDOWN_SECONDS,
        )
        fallback = _base_response(
            status="unavailable",
            confidence="unavailable",
            forecast_horizon_days=req_horizon,
        )
        _cache_set(cache_key, fallback, DROUGHT_FORECAST_ERROR_TTL_SECONDS)
        return fallback
