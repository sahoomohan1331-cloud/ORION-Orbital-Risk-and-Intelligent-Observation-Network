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
