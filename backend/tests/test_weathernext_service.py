import pytest

from api import prediction_routes
from services import watchman_service, weathernext_service
from services.circuit_breaker import breakers


@pytest.fixture(autouse=True)
def _isolate_weathernext(monkeypatch):
    weathernext_service.clear_weathernext_cache()
    watchman_service.clear_watchman_caches()
    breakers.reset()
    monkeypatch.delenv("WEATHERNEXT_ENDPOINT", raising=False)
    monkeypatch.delenv("WEATHERNEXT_TOKEN", raising=False)
    yield
    weathernext_service.clear_weathernext_cache()
    watchman_service.clear_watchman_caches()
    breakers.reset()


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_weathernext_not_configured_returns_honest_status(monkeypatch):
    called = []
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: called.append(a),
    )

    res = weathernext_service.get_weathernext_cyclone_summary(19.8, 85.8)
    assert res["available"] is False
    assert res["status"] == "not_configured"
    assert res["source"] == "weathernext_cyclones_experimental"
    assert res["experimental"] is True
    assert res["has_probability"] is False
    assert "probability" not in res
    assert res["note"] == weathernext_service.WEATHERNEXT_NOTE
    assert called == []


def test_weathernext_available_normalized_and_strips_probability(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    monkeypatch.setenv("WEATHERNEXT_TOKEN", "dummy-test-token")

    calls = []

    def _fake_post(url, json=None, headers=None, timeout=6.0):
        calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _FakeResponse(
            {
                "probability": 0.99,  # must be stripped
                "diagnostics": {"max_wind_kt": 55, "central_pressure_hpa": 988, "probability": 0.8},
                "nearest_storm": {"name": "TEST-STORM", "distance_km": 240.5, "probability": 0.7},
            }
        )

    monkeypatch.setattr(weathernext_service.requests, "post", _fake_post)

    res = weathernext_service.get_weathernext_cyclone_summary(19.8, 85.8)
    assert res["available"] is True
    assert res["status"] == "ok"
    assert res["source"] == "weathernext_cyclones_experimental"
    assert res["experimental"] is True
    assert res["has_probability"] is True
    assert "probability" not in res
    assert "probability" not in res["diagnostics"]
    assert "probability" not in res["nearest_storm"]
    assert res["diagnostics"]["max_wind_kt"] == 55
    assert res["nearest_storm"]["name"] == "TEST-STORM"
    assert res["note"] == weathernext_service.WEATHERNEXT_NOTE
    assert len(calls) == 1
    assert calls[0]["headers"]["Authorization"] == "Bearer dummy-test-token"

    # Second call served from TTL cache
    res2 = weathernext_service.get_weathernext_cyclone_summary(19.8, 85.8)
    assert res2 == res
    assert len(calls) == 1


def test_weathernext_upstream_error_returns_unavailable_without_raise(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")

    def _boom(*a, **kw):
        raise TimeoutError("upstream timeout")

    monkeypatch.setattr(weathernext_service.requests, "post", _boom)

    res = weathernext_service.get_weathernext_cyclone_summary(15.0, 82.0)
    assert res["available"] is False
    assert res["status"] == "unavailable"
    assert res["experimental"] is True
    assert "probability" not in res


def test_weathernext_breaker_open_skips_http(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    breakers.record_failure(weathernext_service.WEATHERNEXT_BREAKER_NAME)
    breakers.record_failure(weathernext_service.WEATHERNEXT_BREAKER_NAME)
    assert breakers.is_open(weathernext_service.WEATHERNEXT_BREAKER_NAME)

    called = []
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: called.append(a),
    )

    res = weathernext_service.get_weathernext_cyclone_summary(18.0, 86.0)
    assert res["available"] is False
    assert res["status"] == "unavailable"
    assert called == []


def test_primary_predictor_preserves_gdacs_with_weathernext_additive():
    gdacs_ok = {
        "active_nearby": True,
        "nearest_storm_name": "TEST-CYCLONE",
        "category": 2,
        "max_wind_kmh": 160.0,
        "alert_level": "Red",
        "distance_km": 180.0,
        "landfall_eta_hours": None,
        "cone_includes_location": True,
        "raw_source_url": "https://gdacs.example/test",
    }
    wn_ok = {
        "available": True,
        "status": "ok",
        "source": weathernext_service.WEATHERNEXT_SOURCE_ID,
        "experimental": True,
        "diagnostics": {"max_wind_kt": 85},
        "nearest_storm": {"name": "TEST-CYCLONE", "distance_km": 185.0},
        "note": weathernext_service.WEATHERNEXT_NOTE,
    }

    # Case 1: GDACS ok + WeatherNext available -> GDACS stays primary & storm_surge unchanged
    pp_both = prediction_routes._build_primary_predictor(
        gdacs_ok, {}, None, 19.8, 85.8, 5.0, weathernext_summary=wn_ok
    )
    cyc = pp_both["cyclone"]
    assert cyc["source"] == "GDACS"
    assert cyc["data"]["nearest_storm_name"] == "TEST-CYCLONE"
    assert cyc["sources"] == ["GDACS", "weathernext_cyclones_experimental"]
    assert cyc["additional_sources"]["weathernext_cyclones"]["experimental"] is True
    assert pp_both["storm_surge"]["source"] == "GDACS"
    assert pp_both["storm_surge"]["data"]["nearest_storm_name"] == "TEST-CYCLONE"

    # Case 2: GDACS unavailable + WeatherNext available -> never fakes GDACS confidence
    pp_gdacs_down = prediction_routes._build_primary_predictor(
        None, {}, None, 19.8, 85.8, 5.0, weathernext_summary=wn_ok
    )
    cyc_down = pp_gdacs_down["cyclone"]
    assert cyc_down["source"] == "GDACS"
    assert cyc_down["confidence"] == "unavailable"
    assert cyc_down["data"] is None
    assert cyc_down["sources"] == ["GDACS", "weathernext_cyclones_experimental"]
    assert cyc_down["additional_sources"]["weathernext_cyclones"]["available"] is True
    assert pp_gdacs_down["storm_surge"]["confidence"] == "unavailable"


def test_watchman_data_health_includes_weathernext_states(monkeypatch):
    monkeypatch.setattr(watchman_service, "_get_baseline", lambda lat, lon, years=5: None)

    for wn_summary, expected in [
        ({"available": False, "status": "not_configured", "experimental": True}, "not_configured"),
        ({"available": True, "status": "ok", "experimental": True}, "ok"),
        ({"available": False, "status": "unavailable", "experimental": True}, "unavailable"),
    ]:
        monkeypatch.setattr(
            watchman_service,
            "_get_current_signals",
            lambda lat, lon, _wn=wn_summary: {
                "weather": None,
                "glofas": None,
                "firms_hotspots": None,
                "lhasa": None,
                "spei": None,
                "gdacs": None,
                "sachet": None,
                "weathernext_cyclones": _wn,
            },
        )
        watchman_service.clear_watchman_caches()
        report = watchman_service.get_watchman_report(20.0, 85.0, years=5)
        assert report["data_health"]["weathernext_cyclones"] == expected


def test_weathernext_available_without_probability(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            {
                "diagnostics": {"max_wind_kt": 42, "central_pressure_hpa": 996},
                "nearest_storm": {"name": "NO-PROB-STORM", "distance_km": 310.0},
            }
        ),
    )

    res = weathernext_service.get_weathernext_cyclone_summary(17.5, 83.2)
    assert res["available"] is True
    assert res["status"] == "ok"
    assert res["experimental"] is True
    assert res["has_probability"] is False
    assert "probability" not in res
    assert res["diagnostics"]["max_wind_kt"] == 42


def test_weathernext_http_500_and_malformed_json_unavailable(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")

    # HTTP 500
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse({"error": "boom"}, status_code=500),
    )
    res_500 = weathernext_service.get_weathernext_cyclone_summary(16.0, 81.0)
    assert res_500["available"] is False
    assert res_500["status"] == "unavailable"
    assert res_500["experimental"] is True
    assert res_500["has_probability"] is False

    # Malformed JSON exception
    weathernext_service.clear_weathernext_cache()
    breakers.reset()

    class _BadJsonResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            raise ValueError("Expecting value")

    monkeypatch.setattr(weathernext_service.requests, "post", lambda *a, **kw: _BadJsonResp())
    res_bad = weathernext_service.get_weathernext_cyclone_summary(16.5, 81.5)
    assert res_bad["available"] is False
    assert res_bad["status"] == "unavailable"
    assert res_bad["has_probability"] is False

    # Non-dict JSON payload
    weathernext_service.clear_weathernext_cache()
    breakers.reset()
    monkeypatch.setattr(weathernext_service.requests, "post", lambda *a, **kw: _FakeResponse(["list"]))
    res_list = weathernext_service.get_weathernext_cyclone_summary(16.8, 81.8)
    assert res_list["available"] is False
    assert res_list["status"] == "unavailable"
    assert res_list["has_probability"] is False


def test_predict_route_weathernext_unconfigured_and_failures_preserve_gdacs(monkeypatch):
    import pandas as pd
    from fastapi.testclient import TestClient

    from api.rate_limit import limiter
    from api.server import app

    client = TestClient(app)

    def _setup_mocks():
        prediction_routes.PREDICTION_CACHE.clear()
        limiter.reset()
        weathernext_service.clear_weathernext_cache()
        breakers.reset()
        monkeypatch.setattr(
            prediction_routes.weather_collector,
            "get_current_weather",
            lambda lat, lon: {
                "temperature": 28.0,
                "humidity": 65.0,
                "pressure": 1011.0,
                "wind_speed": 10.0,
                "wind_gusts": 18.0,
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
        monkeypatch.setattr(
            prediction_routes.weather_collector, "calculate_weather_changes", lambda df: {}
        )
        monkeypatch.setattr(
            prediction_routes.satellite_collector, "get_nasa_firms_data", lambda *a, **kw: []
        )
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
        monkeypatch.setattr(
            prediction_routes.real_shelter_finder, "get_nearest_shelters", lambda *a, **kw: []
        )
        monkeypatch.setattr(
            prediction_routes.terrain_service,
            "get_terrain_profile",
            lambda *a, **kw: {
                "elevation_m": 30.0,
                "slope_deg": 1.0,
                "slope_available": True,
                "terrain_source": "TestMock",
            },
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

    # 1) Unconfigured -> not_configured, additive source NOT appended, GDACS primary
    _setup_mocks()
    r1 = client.post("/api/predict", json={"name": "WN-Unset", "lat": 20.1, "lon": 85.1})
    assert r1.status_code == 200
    c1 = r1.json()["primary_predictor"]["cyclone"]
    assert c1["source"] == "GDACS"
    assert c1["sources"] == ["GDACS"]
    wn1 = c1["additional_sources"]["weathernext_cyclones"]
    assert wn1["status"] == "not_configured"
    assert wn1["experimental"] is True
    assert wn1["has_probability"] is False

    # 2) Configured + HTTP 500 -> unavailable, no 500 leak, GDACS primary preserved
    _setup_mocks()
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse({"err": "down"}, status_code=500),
    )
    r2 = client.post("/api/predict", json={"name": "WN-500", "lat": 20.2, "lon": 85.2})
    assert r2.status_code == 200
    c2 = r2.json()["primary_predictor"]["cyclone"]
    assert c2["source"] == "GDACS"
    assert c2["sources"] == ["GDACS"]
    assert c2["additional_sources"]["weathernext_cyclones"]["status"] == "unavailable"

    # 3) Configured + HTTP 200 valid -> additive source appended, GDACS stays primary
    _setup_mocks()
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            {
                "probability": 0.65,
                "diagnostics": {"max_wind_kt": 60},
                "nearest_storm": {"name": "MOCK-TC", "distance_km": 210.0},
            }
        ),
    )
    r3 = client.post("/api/predict", json={"name": "WN-OK", "lat": 20.3, "lon": 85.3})
    assert r3.status_code == 200
    c3 = r3.json()["primary_predictor"]["cyclone"]
    assert c3["source"] == "GDACS"
    assert c3["sources"] == ["GDACS", "weathernext_cyclones_experimental"]
    wn3 = c3["additional_sources"]["weathernext_cyclones"]
    assert wn3["status"] == "ok"
    assert wn3["experimental"] is True
    assert wn3["has_probability"] is True
    assert "probability" not in wn3


def test_weathernext_recursive_probability_strip_and_lists(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            {
                "status": "ok",
                "diagnostics": {
                    "nested": {"deep": {"probability": 0.88, "pressure_hpa": 985}},
                    "ensemble": [{"member": 1, "probability": 0.42}, {"member": 2, "Probability": 0.31}],
                },
                "nearest_storm": {"name": "DEEP-TC", "cones": [{"hour": 12, "probability": 0.65}]},
            }
        ),
    )

    res = weathernext_service.get_weathernext_cyclone_summary(19.8, 85.8)
    assert res["status"] == "ok"
    assert res["available"] is True
    assert res["has_probability"] is True
    assert res["diagnostics"]["nested"]["deep"] == {"pressure_hpa": 985}
    assert res["diagnostics"]["ensemble"] == [{"member": 1}, {"member": 2}]
    assert res["nearest_storm"]["cones"] == [{"hour": 12}]


@pytest.mark.parametrize("bad_status", ["warming_up", "starting", "error"])
def test_weathernext_non_ok_upstream_status_maps_unavailable(monkeypatch, bad_status):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")
    monkeypatch.setattr(
        weathernext_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse({"status": bad_status, "diagnostics": {"max_wind_kt": 40}}),
    )

    res = weathernext_service.get_weathernext_cyclone_summary(19.5, 85.5)
    assert res["status"] == "unavailable"
    assert res["available"] is False
    assert res["experimental"] is True
    assert res["has_probability"] is False
    assert res["diagnostics"] == {"upstream_status": bad_status}


def test_weathernext_ok_and_missing_status_stay_backward_compatible(monkeypatch):
    monkeypatch.setenv("WEATHERNEXT_ENDPOINT", "https://wn.example.com/predict")

    for payload in [
        {"status": "ok", "diagnostics": {"max_wind_kt": 35}},
        {"status": "  OK  ", "diagnostics": {"max_wind_kt": 36}},
        {"diagnostics": {"max_wind_kt": 37}},
    ]:
        weathernext_service.clear_weathernext_cache()
        breakers.reset()
        monkeypatch.setattr(
            weathernext_service.requests,
            "post",
            lambda *a, _p=payload, **kw: _FakeResponse(_p),
        )
        res = weathernext_service.get_weathernext_cyclone_summary(19.2, 85.2)
        assert res["status"] == "ok"
        assert res["available"] is True
