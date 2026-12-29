"""
Live-wire loopback integration tests for all 6 optional external endpoint services.

Uses stdlib ``http.server.ThreadingHTTPServer`` bound strictly to ``127.0.0.1:0``
(ephemeral port) in a daemon thread — zero external network calls, zero new
dependencies, deterministic cleanup in ``finally`` blocks.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import prediction_routes
from api.rate_limit import limiter
from api.server import app
from services import (
    burnscar_service,
    drought_forecast_service,
    heatwave_forecast_service,
    landslide_seg_service,
    prithvi_service,
    watchman_service,
    weathernext_service,
)
from services.circuit_breaker import breakers

client = TestClient(app)


@dataclass(frozen=True)
class _ServiceSpec:
    name: str
    endpoint_env: str
    auth_env_var: str
    route: str
    call: Callable[[float, float], Dict[str, Any]]
    clear_cache: Callable[[], None]
    supports_cloud_mask: bool
    ok_payload: Dict[str, Any]
    ok_prob_payload: Dict[str, Any]
    expected_source: str


SERVICE_SPECS: List[_ServiceSpec] = [
    _ServiceSpec(
        name="weathernext",
        endpoint_env="WEATHERNEXT_ENDPOINT",
        auth_env_var="WEATHERNEXT_TOKEN",
        route="/weathernext",
        call=lambda lat, lon: weathernext_service.get_weathernext_cyclone_summary(lat, lon),
        clear_cache=weathernext_service.clear_weathernext_cache,
        supports_cloud_mask=False,
        ok_payload={
            "diagnostics": {"max_wind_kt": 45, "central_pressure_hpa": 996},
            "nearest_storm": {"name": "WIRE-STORM", "distance_km": 320.0},
        },
        ok_prob_payload={
            "probability": 0.91,
            "diagnostics": {"max_wind_kt": 55, "probability": 0.82},
            "nearest_storm": {"name": "WIRE-STORM", "distance_km": 210.0, "probability": 0.77},
        },
        expected_source="weathernext_cyclones_experimental",
    ),
    _ServiceSpec(
        name="prithvi_flood",
        endpoint_env="PRITHVI_ENDPOINT",
        auth_env_var="PRITHVI_TOKEN",
        route="/prithvi-flood",
        call=lambda lat, lon: prithvi_service.get_prithvi_flood_mask(lat, lon),
        clear_cache=prithvi_service.clear_prithvi_cache,
        supports_cloud_mask=True,
        ok_payload={"status": "ok", "confidence": "high", "data": {"water_fraction": 0.14, "cloud_cover_pct": 10.0}},
        ok_prob_payload={
            "status": "ok",
            "confidence": "high",
            "probability": 0.83,
            "data": {"water_fraction": 0.22, "cloud_cover_pct": 12.0, "probability": 0.79},
        },
        expected_source="prithvi_eo_2_0_sen1floods11_experimental",
    ),
    _ServiceSpec(
        name="burnscar",
        endpoint_env="BURNSCAR_ENDPOINT",
        auth_env_var="BURNSCAR_TOKEN",
        route="/burnscar",
        call=lambda lat, lon: burnscar_service.get_burnscar_mask(lat, lon),
        clear_cache=burnscar_service.clear_burnscar_cache,
        supports_cloud_mask=True,
        ok_payload={"status": "ok", "confidence": "high", "data": {"burn_fraction": 0.08, "cloud_cover_pct": 9.0}},
        ok_prob_payload={
            "status": "ok",
            "confidence": "high",
            "probability": 0.74,
            "data": {"burn_fraction": 0.19, "cloud_cover_pct": 11.0, "probability": 0.68},
        },
        expected_source="prithvi_eo_2_0_burnscar_experimental",
    ),
    _ServiceSpec(
        name="landslide_seg",
        endpoint_env="LANDSLIDE_SEG_ENDPOINT",
        auth_env_var="LANDSLIDE_SEG_TOKEN",
        route="/landslide-seg",
        call=lambda lat, lon: landslide_seg_service.get_landslide_image_check(lat, lon),
        clear_cache=landslide_seg_service.clear_landslide_seg_cache,
        supports_cloud_mask=True,
        ok_payload={"status": "ok", "confidence": "medium", "data": {"landslide_fraction": 0.05, "cloud_cover_pct": 8.0}},
        ok_prob_payload={
            "status": "ok",
            "confidence": "high",
            "probability": 0.81,
            "data": {"landslide_fraction": 0.11, "cloud_cover_pct": 15.0, "probability": 0.75},
        },
        expected_source="deepslide_landslide4sense_experimental",
    ),
    _ServiceSpec(
        name="heatwave_forecast",
        endpoint_env="HEATWAVE_FORECAST_ENDPOINT",
        auth_env_var="HEATWAVE_FORECAST_TOKEN",
        route="/heatwave-forecast",
        call=lambda lat, lon: heatwave_forecast_service.get_heatwave_forecast(lat, lon, horizon_days=7),
        clear_cache=heatwave_forecast_service.clear_heatwave_forecast_cache,
        supports_cloud_mask=False,
        ok_payload={"status": "ok", "confidence": "high", "forecast_horizon_days": 7, "data": {"tmax_p50_c": 41.2}},
        ok_prob_payload={
            "status": "ok",
            "confidence": "high",
            "forecast_horizon_days": 7,
            "probability": 0.71,
            "data": {"tmax_p50_c": 43.0, "probability": 0.66},
        },
        expected_source="heatwave_forecaster_experimental",
    ),
    _ServiceSpec(
        name="drought_forecast",
        endpoint_env="DROUGHT_FORECAST_ENDPOINT",
        auth_env_var="DROUGHT_FORECAST_TOKEN",
        route="/drought-forecast",
        call=lambda lat, lon: drought_forecast_service.get_drought_forecast(lat, lon, horizon_days=90),
        clear_cache=drought_forecast_service.clear_drought_forecast_cache,
        supports_cloud_mask=False,
        ok_payload={"status": "ok", "confidence": "high", "forecast_horizon_days": 90, "data": {"spei_3_forecast": -1.2}},
        ok_prob_payload={
            "status": "ok",
            "confidence": "high",
            "forecast_horizon_days": 90,
            "probability": 0.67,
            "data": {"spei_3_forecast": -1.45, "probability": 0.62},
        },
        expected_source="drought_forecaster_experimental",
    ),
]


class _LoopbackStub:
    """Thread-safe ephemeral loopback HTTP stub on 127.0.0.1:0."""

    def __init__(self) -> None:
        self.routes: Dict[str, Tuple[int, bytes, str]] = {}
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _make_handler(self):
        stub = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw_body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
                parsed_body: Any = None
                if raw_body:
                    try:
                        parsed_body = json.loads(raw_body)
                    except json.JSONDecodeError:
                        parsed_body = raw_body
                with stub._lock:
                    stub.requests.append(
                        {
                            "method": "POST",
                            "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "body": parsed_body,
                        }
                    )
                    status_code, payload_bytes, content_type = stub.routes.get(
                        self.path,
                        (404, b'{"error":"not found"}', "application/json"),
                    )
                self.send_response(status_code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        return _Handler

    def set_json(self, path: str, payload: Any, status_code: int = 200) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        with self._lock:
            self.routes[path] = (status_code, encoded, "application/json")

    def set_raw(self, path: str, body: bytes, status_code: int = 200, content_type: str = "application/json") -> None:
        with self._lock:
            self.routes[path] = (status_code, body, content_type)

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self._port}{path}"

    def hits_for(self, path: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [r for r in self.requests if r["path"] == path]

    def reset_log(self) -> None:
        with self._lock:
            self.requests.clear()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture()
def loopback_server():
    stub = _LoopbackStub()
    try:
        yield stub
    finally:
        stub.close()


@pytest.fixture(autouse=True)
def _isolate_all_services(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    for spec in SERVICE_SPECS:
        spec.clear_cache()
        monkeypatch.delenv(spec.endpoint_env, raising=False)
        monkeypatch.delenv(spec.auth_env_var, raising=False)
    watchman_service.clear_watchman_caches()
    prediction_routes.PREDICTION_CACHE.clear()
    breakers.reset()
    limiter.reset()
    yield
    for spec in SERVICE_SPECS:
        spec.clear_cache()
    watchman_service.clear_watchman_caches()
    prediction_routes.PREDICTION_CACHE.clear()
    breakers.reset()
    limiter.reset()


def _assert_no_probability_key(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        assert "probability" not in obj, f"probability key leaked at {path}"
        for k, v in obj.items():
            _assert_no_probability_key(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_probability_key(item, f"{path}[{idx}]")


def _mock_predict_offline(monkeypatch):
    monkeypatch.setattr(
        prediction_routes.weather_collector,
        "get_current_weather",
        lambda lat, lon: {
            "temperature": 29.0,
            "humidity": 72.0,
            "pressure": 1009.0,
            "wind_speed": 11.0,
            "wind_gusts": 19.0,
            "elevation": 30.0,
            "location": {"lat": lat, "lon": lon},
            "source": "TestMock",
        },
    )
    monkeypatch.setattr(
        prediction_routes.weather_collector,
        "get_historical_weather",
        lambda lat, lon, days_back=30: pd.DataFrame(),
    )
    monkeypatch.setattr(prediction_routes.weather_collector, "calculate_weather_changes", lambda df: {})
    monkeypatch.setattr(prediction_routes.satellite_collector, "get_nasa_firms_data", lambda *a, **kw: [])
    monkeypatch.setattr(
        prediction_routes.satellite_collector,
        "get_real_satellite_data",
        lambda lat, lon: {
            "source": "TestMock",
            "data_quality": "LIVE_TELEMETRY",
            "indices": {"ndvi": None, "ndwi": None},
            "analysis": {"thermal": {"hotspot_count": 0, "fire_risk": "LOW"}},
        },
    )
    monkeypatch.setattr(prediction_routes.real_shelter_finder, "get_nearest_shelters", lambda *a, **kw: [])
    monkeypatch.setattr(
        prediction_routes.terrain_service,
        "get_terrain_profile",
        lambda *a, **kw: {"elevation_m": 30.0, "slope_deg": 1.0, "slope_available": True, "terrain_source": "TestMock"},
    )

    async def _fake_gdacs(*a, **kw):
        return {
            "active_nearby": False,
            "nearest_storm_name": None,
            "category": None,
            "max_wind_kmh": None,
            "alert_level": None,
            "distance_km": None,
            "landfall_eta_hours": None,
            "cone_includes_location": False,
            "raw_source_url": None,
        }

    async def _fake_sachet(*a, **kw):
        return {
            "source": "NDMA SACHET (CAP v1.2)",
            "coverage": "india",
            "status": "ok",
            "active_alert_count": 0,
            "expired_omitted": 0,
            "matched_alerts": [],
        }

    async def _fake_spei(*a, **kw):
        return None

    monkeypatch.setattr(prediction_routes, "get_cyclone_summary_for_location", _fake_gdacs)
    monkeypatch.setattr(prediction_routes, "get_official_alerts_for_location", _fake_sachet)
    monkeypatch.setattr(prediction_routes, "get_cached_spei_summary", _fake_spei)
    monkeypatch.setattr(
        prediction_routes,
        "get_lhasa_hazard",
        lambda lat, lon: {
            "source": "unavailable",
            "model": "NASA LHASA v2 (XGBoost NRT)",
            "status": "not_synced",
            "probability": None,
            "risk_class": None,
            "data_date": None,
            "location": {"lat": lat, "lon": lon},
        },
    )
    monkeypatch.setattr(
        prediction_routes.gfm_service,
        "get_gfm_flood_extent",
        lambda lat, lon, days=5: {
            "source": prediction_routes.gfm_service.GFM_SOURCE_LABEL,
            "status": "unavailable",
            "confidence": "unavailable",
            "data": None,
        },
    )
    monkeypatch.setattr(
        prediction_routes.exposure_engine,
        "compute_impact_risk",
        lambda score, lat, lon, name: {"impact_score": score, "exposure": {}, "vulnerability": {}},
    )


@pytest.mark.parametrize("spec", SERVICE_SPECS, ids=[s.name for s in SERVICE_SPECS])
def test_wire_not_configured_makes_zero_http_requests(loopback_server, spec: _ServiceSpec):
    res = spec.call(20.2961, 85.8245)
    assert res["source"] == spec.expected_source
    assert res["status"] == "not_configured"
    assert res["experimental"] is True
    assert res["has_probability"] is False
    assert loopback_server.hits_for(spec.route) == []


@pytest.mark.parametrize("spec", SERVICE_SPECS, ids=[s.name for s in SERVICE_SPECS])
def test_wire_ok_roundtrip_auth_header_and_cache(monkeypatch, loopback_server, spec: _ServiceSpec):
    monkeypatch.setenv(spec.endpoint_env, loopback_server.url(spec.route))
    monkeypatch.setenv(spec.auth_env_var, "wire-test-bearer")
    loopback_server.set_json(spec.route, spec.ok_payload)

    res1 = spec.call(20.2961, 85.8245)
    assert res1["source"] == spec.expected_source
    assert res1["status"] == "ok"
    assert res1["experimental"] is True
    assert res1["has_probability"] is False
    _assert_no_probability_key(res1)

    hits = loopback_server.hits_for(spec.route)
    assert len(hits) == 1
    assert hits[0]["method"] == "POST"
    assert hits[0]["auth"] == "Bearer wire-test-bearer"
    assert hits[0]["body"]["lat"] == pytest.approx(20.2961)
    assert hits[0]["body"]["lon"] == pytest.approx(85.8245)

    # Second call must be served from 15-min TTL cache (no second HTTP hit)
    res2 = spec.call(20.2961, 85.8245)
    assert res2 == res1
    assert len(loopback_server.hits_for(spec.route)) == 1


@pytest.mark.parametrize("spec", SERVICE_SPECS, ids=[s.name for s in SERVICE_SPECS])
def test_wire_probability_stripped_and_has_probability_honest(monkeypatch, loopback_server, spec: _ServiceSpec):
    monkeypatch.setenv(spec.endpoint_env, loopback_server.url(spec.route))
    loopback_server.set_json(spec.route, spec.ok_prob_payload)

    res = spec.call(19.8, 85.6)
    assert res["status"] == "ok"
    assert res["experimental"] is True
    assert res["has_probability"] is True
    _assert_no_probability_key(res)


@pytest.mark.parametrize(
    "spec",
    [s for s in SERVICE_SPECS if s.supports_cloud_mask],
    ids=[s.name for s in SERVICE_SPECS if s.supports_cloud_mask],
)
def test_wire_cloud_masked_optical_services(monkeypatch, loopback_server, spec: _ServiceSpec):
    monkeypatch.setenv(spec.endpoint_env, loopback_server.url(spec.route))
    loopback_server.set_json(
        spec.route,
        {"status": "ok", "cloud_cover_pct": 68.4, "scene_date": "2026-12-27"},
    )

    res = spec.call(20.2961, 85.8245)
    assert res["status"] == "cloud_masked"
    assert res["confidence"] == "unavailable"
    assert res["experimental"] is True
    assert res["data"]["cloud_cover_pct"] == pytest.approx(68.4)
    assert res["data"]["mask_url"] is None


@pytest.mark.parametrize("spec", SERVICE_SPECS, ids=[s.name for s in SERVICE_SPECS])
def test_wire_http_500_and_malformed_json_unavailable(monkeypatch, loopback_server, spec: _ServiceSpec):
    monkeypatch.setenv(spec.endpoint_env, loopback_server.url(spec.route))

    # HTTP 500
    loopback_server.set_json(spec.route, {"error": "boom"}, status_code=500)
    res_500 = spec.call(18.5, 84.5)
    assert res_500["status"] == "unavailable"
    assert res_500["experimental"] is True
    assert res_500["has_probability"] is False

    # Malformed non-JSON body on HTTP 200
    spec.clear_cache()
    breakers.reset()
    loopback_server.set_raw(spec.route, b"<html>not json", status_code=200, content_type="text/html")
    res_bad = spec.call(18.5, 84.5)
    assert res_bad["status"] == "unavailable"
    assert res_bad["experimental"] is True

    # JSON array instead of object
    spec.clear_cache()
    breakers.reset()
    loopback_server.set_json(spec.route, ["unexpected-list"], status_code=200)
    res_list = spec.call(18.5, 84.5)
    assert res_list["status"] == "unavailable"
    assert res_list["experimental"] is True


def test_wire_weathernext_nested_probability_and_status_quirks_documented(monkeypatch, loopback_server):
    """Verify WeatherNext recursively strips nested probability keys and maps
    non-ok upstream status strings honestly to unavailable.
    """
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", loopback_server.url("/wn-fixed"))

    # 1) Non-ok status ("warming_up") -> unavailable, raw status preserved, probability flagged not leaked
    loopback_server.set_json(
        "/wn-fixed",
        {"status": "warming_up", "diagnostics": {"nested": {"probability": 0.55}}},
    )
    res_warm = weathernext_service.get_weathernext_cyclone_summary(19.0, 85.0)
    assert res_warm["status"] == "unavailable"
    assert res_warm["available"] is False
    assert res_warm["has_probability"] is True
    assert res_warm["diagnostics"]["upstream_status"] == "warming_up"
    _assert_no_probability_key(res_warm)

    # 2) Explicit status="ok" with deeply nested dict+list probability -> stripped recursively
    weathernext_service.clear_weathernext_cache()
    breakers.reset()
    loopback_server.set_json(
        "/wn-fixed",
        {
            "status": "ok",
            "diagnostics": {
                "nested": {"probability": 0.55, "wind_kt": 48},
                "tracks": [{"lead_h": 24, "Probability": 0.41}],
            },
        },
    )
    res_ok = weathernext_service.get_weathernext_cyclone_summary(19.0, 85.0)
    assert res_ok["status"] == "ok"
    assert res_ok["available"] is True
    assert res_ok["has_probability"] is True
    assert res_ok["diagnostics"]["nested"]["wind_kt"] == 48
    assert res_ok["diagnostics"]["tracks"] == [{"lead_h": 24}]
    _assert_no_probability_key(res_ok)

    # 3) Missing status key (backward compatible) -> status="ok"
    weathernext_service.clear_weathernext_cache()
    breakers.reset()
    loopback_server.set_json(
        "/wn-fixed",
        {"diagnostics": {"nested": {"wind_kt": 35}}},
    )
    res_no_status = weathernext_service.get_weathernext_cyclone_summary(19.0, 85.0)
    assert res_no_status["status"] == "ok"
    assert res_no_status["available"] is True
    assert res_no_status["has_probability"] is False
    _assert_no_probability_key(res_no_status)


def test_wire_route_predict_with_loopback_prithvi(monkeypatch, loopback_server):
    _mock_predict_offline(monkeypatch)
    monkeypatch.setenv("PRITHVI_ENDPOINT", loopback_server.url("/prithvi-route"))
    loopback_server.set_json(
        "/prithvi-route",
        {
            "status": "ok",
            "confidence": "high",
            "probability": 0.88,
            "data": {"scene_date": "2026-12-27", "cloud_cover_pct": 14.0, "water_fraction": 0.17, "probability": 0.77},
        },
    )

    resp = client.post("/api/predict", json={"name": "Wire-Bhubaneswar", "lat": 20.2961, "lon": 85.8245})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["primary_predictor"]) == 8
    assert body["primary_predictor"]["flood"]["source"] == "GloFAS"

    fwm = body["flood_water_mask"]
    assert fwm["source"] == "prithvi_eo_2_0_sen1floods11_experimental"
    assert fwm["status"] == "ok"
    assert fwm["confidence"] == "low"
    assert fwm["experimental"] is True
    assert fwm["has_probability"] is True
    assert fwm["data"]["water_fraction"] == pytest.approx(0.17)
    _assert_no_probability_key(fwm)
    assert len(loopback_server.hits_for("/prithvi-route")) == 1
