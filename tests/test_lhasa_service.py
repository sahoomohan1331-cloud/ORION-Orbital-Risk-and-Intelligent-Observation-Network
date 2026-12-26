import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ai_models.multi_modal_predictor import MultiModalPredictor  # noqa: E402
from api import prediction_routes  # noqa: E402
from api.rate_limit import limiter  # noqa: E402
from api.server import app  # noqa: E402
from data_pipeline import fetch_lhasa  # noqa: E402
from services import lhasa_service  # noqa: E402


def _write_test_grid(
    tmp_path: Path,
    data_date: str,
    probs: np.ndarray,
    npz_name: str = "lhasa_latest.npz",
    meta_name: str = "lhasa_meta.json",
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    npz_path = tmp_path / npz_name
    meta_path = tmp_path / meta_name
    lats = np.array([19.0, 20.0, 21.0], dtype=np.float64)
    lons = np.array([85.0, 86.0, 87.0], dtype=np.float64)
    np.savez_compressed(npz_path, lat=lats, lon=lons, probability=probs.astype(np.float32))
    meta_path.write_text(json.dumps({"data_date": data_date, "source": "NASA LHASA v2 (XGBoost NRT)"}), encoding="utf-8")
    return npz_path, meta_path


def test_lhasa_not_synced_returns_honest_none(tmp_path):
    res = lhasa_service.get_lhasa_hazard(
        20.3, 85.8, npz_path=tmp_path / "missing.npz", meta_path=tmp_path / "missing.json"
    )
    assert res["status"] == "not_synced"
    assert res["probability"] is None
    assert res["source"] == "unavailable"


def test_lhasa_ok_outside_stale_and_nodata(tmp_path):
    now = datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc)
    fresh_date = (now - timedelta(hours=24)).strftime("%Y%m%dT%H%M")
    # MAX_AGE_HOURS is 168h (7 days); use 200h to verify stale handling.
    stale_date = (now - timedelta(hours=200)).strftime("%Y%m%dT%H%M")

    probs = np.array([
        [0.02, 0.15, np.nan],
        [0.72, 0.05, 0.91],
        [0.01, 0.03, 0.04],
    ], dtype=np.float32)
    npz_p, meta_p = _write_test_grid(tmp_path, fresh_date, probs)

    ok = lhasa_service.get_lhasa_hazard(20.1, 85.1, npz_path=npz_p, meta_path=meta_p, now_utc=now)
    assert ok["status"] == "ok"
    assert ok["source"] == "nasa_lhasa_nrt_xgboost"
    assert ok["probability"] == 0.72
    assert ok["risk_class"] == "HIGH"

    nodata = lhasa_service.get_lhasa_hazard(19.0, 87.0, npz_path=npz_p, meta_path=meta_p, now_utc=now)
    assert nodata["status"] == "no_data"
    assert nodata["probability"] is None

    outside = lhasa_service.get_lhasa_hazard(51.5, -0.1, npz_path=npz_p, meta_path=meta_p, now_utc=now)
    assert outside["status"] == "outside_coverage"
    assert outside["probability"] is None

    npz_s, meta_s = _write_test_grid(tmp_path, stale_date, probs)
    stale = lhasa_service.get_lhasa_hazard(20.1, 85.1, npz_path=npz_s, meta_path=meta_s, now_utc=now)
    assert stale["status"] == "stale"
    assert stale["probability"] is None


def test_predict_landslide_consumes_fresh_lhasa_and_unavailable():
    predictor = MultiModalPredictor()
    hist = pd.DataFrame()
    sat = {"indices": {"ndvi": None, "ndwi": None}}
    base_weather = {
        "temperature": 26.0,
        "humidity": 75.0,
        "wind_speed": 10.0,
        "pressure": 1010.0,
        "soil_moisture": 0.25,
        "rain_1h": 2.0,
        "forecast_rain_24h": 5.0,
        "elevation": 180.0,
        "slope": 12.0,
        "terrain_source": "SRTM",
    }

    unsynced = predictor.predict_landslide_risk(sat, base_weather, hist, {})
    assert unsynced["lhasa_probability"] is None
    assert unsynced["lhasa_source"] == "unavailable"
    assert unsynced["lhasa_status"] == "not_synced"

    with_lhasa = predictor.predict_landslide_risk(
        sat,
        {
            **base_weather,
            "lhasa": {
                "source": "nasa_lhasa_nrt_xgboost",
                "status": "ok",
                "probability": 0.72,
                "risk_class": "HIGH",
                "data_date": "20261220T0000",
            },
        },
        hist,
        {},
    )
    assert with_lhasa["lhasa_probability"] == 0.72
    assert with_lhasa["lhasa_source"] == "nasa_lhasa_nrt_xgboost"
    assert with_lhasa["confidence"] == 0.72
    assert with_lhasa["risk_level"] == "HIGH"
    assert "NASA LHASA v2" in with_lhasa["reasons"][0]


def test_landslide_lhasa_endpoint(monkeypatch):
    monkeypatch.setattr(prediction_routes, "ensure_lhasa_data", lambda *a, **kw: True)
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
    client = TestClient(app)
    r = client.get("/api/landslide/lhasa", params={"lat": 20.2961, "lon": 85.8245})
    assert r.status_code == 200
    assert r.json()["status"] == "not_synced"
    assert r.json()["probability"] is None


def _mock_predict_dependencies(monkeypatch):
    monkeypatch.setattr(
        prediction_routes.weather_collector,
        "get_current_weather",
        lambda lat, lon: {
            "temperature": 26.0,
            "humidity": 75.0,
            "pressure": 1010.0,
            "wind_speed": 10.0,
            "soil_moisture": 0.25,
            "rain_1h": 2.0,
            "elevation": 180.0,
            "weather_condition": "Cloudy",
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
        prediction_routes.satellite_collector,
        "get_nasa_firms_data",
        lambda lat, lon, radius_km=50: [],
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
        prediction_routes.real_shelter_finder,
        "get_nearest_shelters",
        lambda *a, **kw: [],
    )
    monkeypatch.setattr(
        prediction_routes.terrain_service,
        "get_terrain_profile",
        lambda *a, **kw: {
            "elevation_m": 180.0,
            "slope_deg": 12.0,
            "slope_available": True,
            "terrain_source": "TestMock",
        },
    )

    async def _fake_gdacs(*a, **kw):
        return None

    async def _fake_sachet(*a, **kw):
        return {
            "source": "NDMA SACHET (CAP v1.2)",
            "coverage": "india",
            "status": "ok",
            "active_alert_count": 0,
            "expired_omitted": 0,
            "matched_alerts": [],
        }

    monkeypatch.setattr(prediction_routes, "get_cyclone_summary_for_location", _fake_gdacs)
    monkeypatch.setattr(prediction_routes, "get_official_alerts_for_location", _fake_sachet)
    monkeypatch.setattr(prediction_routes, "get_spei_summary_for_location", lambda *a, **kw: None)


def test_landslide_response_has_primary_predictor_when_lhasa_ok(monkeypatch):
    _mock_predict_dependencies(monkeypatch)
    monkeypatch.setattr(
        prediction_routes,
        "get_lhasa_hazard",
        lambda lat, lon: {
            "source": "nasa_lhasa_nrt_xgboost",
            "model": "NASA LHASA v2 (XGBoost NRT)",
            "status": "ok",
            "probability": 0.72,
            "risk_class": "HIGH",
            "data_date": "20261220T0000",
            "location": {"lat": lat, "lon": lon},
        },
    )
    prediction_routes.PREDICTION_CACHE.clear()
    limiter.reset()
    client = TestClient(app)
    resp = client.post(
        "/api/predict",
        json={"lat": 20.5, "lon": 84.5, "name": "LHASA-Test-OK"},
    )
    assert resp.status_code == 200
    data = resp.json()
    ls_pp = data["primary_predictor"]["landslide"]
    assert ls_pp["source"] == "NASA LHASA v2 (XGBoost NRT)"
    assert ls_pp["confidence"] == "high"
    assert ls_pp["data"]["probability"] == 0.72
    assert ls_pp["data"]["risk_class"] == "HIGH"
    assert ls_pp["data"]["date"] == "20261220T0000"
    assert ls_pp["data"]["status"] == "ok"
    assert ls_pp["data"]["source_url"] == "https://gpm.nasa.gov/landslides/projects.html"
    assert data["landslide"]["method"] == "external_ml"
    assert data["landslide"]["lhasa_applied"] is True
    assert "external validated landslide model override" in data["landslide"]["reasons"][0]


def test_landslide_response_method_rule_when_lhasa_unavailable(monkeypatch):
    _mock_predict_dependencies(monkeypatch)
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
    prediction_routes.PREDICTION_CACHE.clear()
    limiter.reset()
    client = TestClient(app)
    resp = client.post(
        "/api/predict",
        json={"lat": 20.6, "lon": 84.6, "name": "LHASA-Test-Unsynced"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["landslide"]["method"] == "rule"
    assert data["landslide"]["lhasa_applied"] is False
    ls_pp = data["primary_predictor"]["landslide"]
    assert ls_pp["source"] == "NASA LHASA v2 (XGBoost NRT)"
    assert ls_pp["confidence"] == "unavailable"
    assert ls_pp["data"] is None


def test_primary_predictor_landslide_confidence_mapping():
    assert prediction_routes._landslide_confidence(0.9, "ok") == "high"
    assert prediction_routes._landslide_confidence(0.5, "ok") == "medium"
    assert prediction_routes._landslide_confidence(0.2, "ok") == "low"
    for bad_status in ("not_synced", "stale", "no_data"):
        assert prediction_routes._landslide_confidence(0.9, bad_status) == "unavailable"
    assert prediction_routes._landslide_confidence(None, "ok") == "unavailable"

    pp_high = prediction_routes._build_primary_predictor(
        None, {}, None, 20.5, 84.5, 180.0,
        lhasa_info={"status": "ok", "probability": 0.9, "risk_class": "HIGH", "data_date": "20261220T0000"},
    )
    assert pp_high["landslide"]["confidence"] == "high"
    assert pp_high["landslide"]["data"]["probability"] == 0.9

    pp_med = prediction_routes._build_primary_predictor(
        None, {}, None, 20.5, 84.5, 180.0,
        lhasa_info={"status": "ok", "probability": 0.5, "risk_class": "MODERATE", "data_date": "20261220T0000"},
    )
    assert pp_med["landslide"]["confidence"] == "medium"

    pp_low = prediction_routes._build_primary_predictor(
        None, {}, None, 20.5, 84.5, 180.0,
        lhasa_info={"status": "ok", "probability": 0.2, "risk_class": "LOW", "data_date": "20261220T0000"},
    )
    assert pp_low["landslide"]["confidence"] == "low"


def test_prune_keeps_seven_newest(tmp_path):
    arch = tmp_path / "lhasa_archive"
    arch.mkdir()
    probs = np.full((3, 3), 0.2, dtype=np.float32)
    for day in range(20, 28):
        key = f"202612{day}"
        _write_test_grid(
            arch,
            f"{key}T0000",
            probs,
            npz_name=f"lhasa_{key}.npz",
            meta_name=f"lhasa_{key}.json",
        )

    deleted = fetch_lhasa.prune_lhasa_archive(archive_dir=arch, keep=7)
    remaining_npz = sorted(p.name for p in arch.glob("lhasa_*.npz"))
    remaining_meta = sorted(p.name for p in arch.glob("lhasa_*.json"))

    assert len(remaining_npz) == 7
    assert len(remaining_meta) == 7
    assert "lhasa_20261220.npz" not in remaining_npz
    assert "lhasa_20261220.json" not in remaining_meta
    assert remaining_npz[0] == "lhasa_20261221.npz"
    assert remaining_npz[-1] == "lhasa_20261227.npz"
    assert {p.name for p in deleted} == {"lhasa_20261220.npz", "lhasa_20261220.json"}


def test_service_picks_newest_archive_file(tmp_path):
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    arch = tmp_path / "lhasa_archive"
    older = np.full((3, 3), 0.25, dtype=np.float32)
    newer = np.full((3, 3), 0.81, dtype=np.float32)
    fallback = np.full((3, 3), 0.11, dtype=np.float32)

    _write_test_grid(arch, "20261224T0000", older, npz_name="lhasa_20261224.npz", meta_name="lhasa_20261224.json")
    _write_test_grid(arch, "20261225T0000", newer, npz_name="lhasa_20261225.npz", meta_name="lhasa_20261225.json")
    fb_npz, fb_meta = _write_test_grid(tmp_path, "20261223T0000", fallback)

    res = lhasa_service.get_lhasa_hazard(
        20.0, 86.0, npz_path=fb_npz, meta_path=fb_meta, now_utc=now, archive_dir=arch
    )
    assert res["status"] == "ok"
    assert res["probability"] == 0.81
    assert res["risk_class"] == "EXTREME"
    assert res["data_date"] == "20261225T0000"

    # Corrupt newest archive entry -> falls back to previous valid dated file.
    (arch / "lhasa_20261226.npz").write_bytes(b"corrupt")
    (arch / "lhasa_20261226.json").write_text("{bad json", encoding="utf-8")
    res_fallback_arch = lhasa_service.get_lhasa_hazard(
        20.0, 86.0, npz_path=fb_npz, meta_path=fb_meta, now_utc=now, archive_dir=arch
    )
    assert res_fallback_arch["status"] == "ok"
    assert res_fallback_arch["probability"] == 0.81
    assert res_fallback_arch["data_date"] == "20261225T0000"


def test_service_falls_back_to_latest_when_archive_missing(tmp_path):
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    probs = np.full((3, 3), 0.44, dtype=np.float32)
    fb_npz, fb_meta = _write_test_grid(tmp_path, "20261225T0000", probs)
    missing_arch = tmp_path / "does_not_exist"

    res = lhasa_service.get_lhasa_hazard(
        20.0, 86.0, npz_path=fb_npz, meta_path=fb_meta, now_utc=now, archive_dir=missing_arch
    )
    assert res["status"] == "ok"
    assert res["probability"] == 0.44
    assert res["risk_class"] == "MODERATE"


def test_freshness_168h(tmp_path):
    now = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
    probs = np.full((3, 3), 0.35, dtype=np.float32)
    assert lhasa_service.MAX_AGE_HOURS == 168.0

    ok_100h_date = (now - timedelta(hours=100)).strftime("%Y%m%dT%H%M")
    ok_npz, ok_meta = _write_test_grid(tmp_path / "ok100", ok_100h_date, probs)
    ok_res = lhasa_service.get_lhasa_hazard(20.0, 86.0, npz_path=ok_npz, meta_path=ok_meta, now_utc=now)
    assert ok_res["status"] == "ok"
    assert ok_res["probability"] == 0.35

    stale_200h_date = (now - timedelta(hours=200)).strftime("%Y%m%dT%H%M")
    st_npz, st_meta = _write_test_grid(tmp_path / "st200", stale_200h_date, probs)
    st_res = lhasa_service.get_lhasa_hazard(20.0, 86.0, npz_path=st_npz, meta_path=st_meta, now_utc=now)
    assert st_res["status"] == "stale"
    assert st_res["probability"] is None
    assert st_res["age_hours"] == 200.0
