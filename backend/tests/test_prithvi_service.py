import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import prediction_routes
from api.rate_limit import limiter
from api.server import app
from services import prithvi_service, watchman_service, weathernext_service
from services.circuit_breaker import breakers

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_prithvi(monkeypatch):
    prithvi_service.clear_prithvi_cache()
    weathernext_service.clear_weathernext_cache()
    watchman_service.clear_watchman_caches()
    prediction_routes.PREDICTION_CACHE.clear()
    breakers.reset()
    limiter.reset()
    monkeypatch.delenv("PRITHVI_ENDPOINT", raising=False)
    monkeypatch.delenv("PRITHVI_TOKEN", raising=False)
    monkeypatch.delenv("WEATHERNEXT_ENDPOINT", raising=False)
    yield
    prithvi_service.clear_prithvi_cache()
    watchman_service.clear_watchman_caches()
    prediction_routes.PREDICTION_CACHE.clear()
    breakers.reset()
    limiter.reset()


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _mock_predict_deps(monkeypatch):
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


def test_prithvi_not_configured_returns_honest_status(monkeypatch):
    called = []
    monkeypatch.setattr(prithvi_service.requests, "post", lambda *a, **kw: called.append(a))

    res = prithvi_service.get_prithvi_flood_mask(20.2961, 85.8245)
    assert res["source"] == "prithvi_eo_2_0_sen1floods11_experimental"
    assert res["experimental"] is True
    assert res["status"] == "not_configured"
    assert res["confidence"] == "unavailable"
    assert res["has_probability"] is False
    assert "probability" not in res
    assert res["data"] is None
    assert "not a replacement for GloFAS or Copernicus GFM SAR" in res["note"]
    assert called == []


def test_prithvi_ok_with_and_without_probability_and_cache(monkeypatch):
    monkeypatch.setenv("PRITHVI_ENDPOINT", "https://prithvi.example.com/mask")
    monkeypatch.setenv("PRITHVI_TOKEN", "dummy-token")
    calls = []

    def _post_with_prob(url, json=None, headers=None, timeout=6.0):
        calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _FakeResponse(
            {
                "status": "ok",
                "confidence": "high",  # downgraded conservatively while experimental
                "probability": 0.88,
                "data": {
                    "scene_date": "2026-12-22",
                    "cloud_cover_pct": 12.0,
                    "water_fraction": 0.21,
                    "mask_url": "https://example.org/mask.png",
                    "probability": 0.77,
                },
            }
        )

    monkeypatch.setattr(prithvi_service.requests, "post", _post_with_prob)

    res = prithvi_service.get_prithvi_flood_mask(20.3, 85.8)
    assert res["status"] == "ok"
    assert res["experimental"] is True
    assert res["confidence"] == "low"
    assert res["has_probability"] is True
    assert "probability" not in res
    assert "probability" not in res["data"]
    assert res["data"]["water_fraction"] == 0.21
    assert calls[0]["headers"]["Authorization"] == "Bearer dummy-token"

    # Cached hit
    assert prithvi_service.get_prithvi_flood_mask(20.3, 85.8) == res
    assert len(calls) == 1

    # Without probability
    prithvi_service.clear_prithvi_cache()
    monkeypatch.setattr(
        prithvi_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            {"status": "ok", "data": {"scene_date": "2026-12-22", "cloud_cover_pct": 5.0, "water_fraction": 0.04}}
        ),
    )
    res_no_prob = prithvi_service.get_prithvi_flood_mask(20.4, 85.9)
    assert res_no_prob["status"] == "ok"
    assert res_no_prob["has_probability"] is False
    assert "probability" not in res_no_prob


def test_prithvi_cloud_masked_returns_honest_unavailable_confidence(monkeypatch):
    monkeypatch.setenv("PRITHVI_ENDPOINT", "https://prithvi.example.com/mask")
    monkeypatch.setattr(
        prithvi_service.requests,
        "post",
        lambda *a, **kw: _FakeResponse(
            {"status": "ok", "cloud_cover_pct": 63.5, "scene_date": "2026-12-22", "water_fraction": 0.9}
        ),
    )

    res = prithvi_service.get_prithvi_flood_mask(20.2961, 85.8245)
    assert res["status"] == "cloud_masked"
    assert res["confidence"] == "unavailable"
    assert res["experimental"] is True
    assert res["data"]["cloud_cover_pct"] == 63.5
    assert res["data"]["water_fraction"] is None
    assert res["data"]["mask_url"] is None


def test_prithvi_errors_and_malformed_json_unavailable(monkeypatch):
    monkeypatch.setenv("PRITHVI_ENDPOINT", "https://prithvi.example.com/mask")

    for bad_post in [
        lambda *a, **kw: _FakeResponse({"err": "boom"}, status_code=500),
        lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("timeout")),
        lambda *a, **kw: _FakeResponse(["not-a-dict"]),
    ]:
        prithvi_service.clear_prithvi_cache()
        breakers.reset()
        monkeypatch.setattr(prithvi_service.requests, "post", bad_post)
        res = prithvi_service.get_prithvi_flood_mask(19.5, 84.5)
        assert res["status"] == "unavailable"
        assert res["confidence"] == "unavailable"
        assert res["experimental"] is True
        assert res["has_probability"] is False


def test_prithvi_breaker_open_skips_http(monkeypatch):
    monkeypatch.setenv("PRITHVI_ENDPOINT", "https://prithvi.example.com/mask")
    breakers.record_failure(prithvi_service.PRITHVI_BREAKER_NAME)
    breakers.record_failure(prithvi_service.PRITHVI_BREAKER_NAME)
    assert breakers.is_open(prithvi_service.PRITHVI_BREAKER_NAME)

    called = []
    monkeypatch.setattr(prithvi_service.requests, "post", lambda *a, **kw: called.append(a))

    res = prithvi_service.get_prithvi_flood_mask(20.1, 85.1)
    assert res["status"] == "unavailable"
    assert res["confidence"] == "unavailable"
    assert called == []


def test_predict_isolation_and_get_flood_water_mask_endpoint(monkeypatch):
    _mock_predict_deps(monkeypatch)

    # /api/predict with unset endpoint -> top-level sibling not_configured; GloFAS + GFM + 8-key contract intact
    r1 = client.post("/api/predict", json={"name": "Prithvi-Unset", "lat": 20.29, "lon": 85.82})
    assert r1.status_code == 200
    body1 = r1.json()
    assert len(body1["primary_predictor"]) == 8
    assert body1["primary_predictor"]["flood"]["source"] == "GloFAS"
    assert set(body1["primary_predictor"]["flood"].keys()) == {"source", "confidence", "data", "technology"}
    assert body1["flood_extent"]["source"] == prediction_routes.gfm_service.GFM_SOURCE_LABEL
    fwm1 = body1["flood_water_mask"]
    assert fwm1["status"] == "not_configured"
    assert fwm1["experimental"] is True
    assert fwm1["has_probability"] is False

    # /api/predict with HTTP 500 -> graceful unavailable, zero 500 leak
    prediction_routes.PREDICTION_CACHE.clear()
    limiter.reset()
    monkeypatch.setenv("PRITHVI_ENDPOINT", "https://prithvi.example.com/mask")
    monkeypatch.setattr(
        prithvi_service.requests, "post", lambda *a, **kw: _FakeResponse({"err": "down"}, status_code=500)
    )
    r2 = client.post("/api/predict", json={"name": "Prithvi-500", "lat": 20.30, "lon": 85.83})
    assert r2.status_code == 200
    assert r2.json()["flood_water_mask"]["status"] == "unavailable"
    assert r2.json()["primary_predictor"]["flood"]["source"] == "GloFAS"

    # Standalone GET endpoint + 422 validation
    g_ok = client.get("/api/flood-water-mask", params={"lat": 20.3, "lon": 85.8})
    assert g_ok.status_code == 200
    assert g_ok.json()["source"] == "prithvi_eo_2_0_sen1floods11_experimental"
    assert g_ok.json()["experimental"] is True

    g_bad = client.get("/api/flood-water-mask", params={"lat": 999, "lon": 85.8})
    assert g_bad.status_code == 422


def test_watchman_data_health_includes_prithvi_11_keys(monkeypatch):
    monkeypatch.setattr(watchman_service, "_get_baseline", lambda lat, lon, years=5: None)

    for pr_summary, expected in [
        ({"status": "not_configured", "experimental": True}, "not_configured"),
        ({"status": "ok", "experimental": True}, "ok"),
        ({"status": "cloud_masked", "experimental": True}, "unavailable"),
        ({"status": "unavailable", "experimental": True}, "unavailable"),
    ]:
        monkeypatch.setattr(
            watchman_service,
            "_get_current_signals",
            lambda lat, lon, _pr=pr_summary: {
                "weather": None,
                "glofas": None,
                "firms_hotspots": None,
                "lhasa": None,
                "spei": None,
                "gdacs": None,
                "sachet": None,
                "weathernext_cyclones": {"status": "not_configured", "experimental": True},
                "prithvi_flood": _pr,
            },
        )
        watchman_service.clear_watchman_caches()
        report = watchman_service.get_watchman_report(20.0, 85.0, years=5)
        dh = report["data_health"]
        assert len(dh) == 15
        assert dh["prithvi_flood"] == expected
        assert dh["fire_burn_scar"] == "not_configured"
        assert dh["landslide_image_check"] == "not_configured"
        assert dh["heatwave_forecast"] == "not_configured"
        assert dh["drought_forecast"] == "not_configured"
        assert dh["weathernext_cyclones"] == "not_configured"
