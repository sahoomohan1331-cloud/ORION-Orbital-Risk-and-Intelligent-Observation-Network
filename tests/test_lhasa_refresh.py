import json
import sys
import time
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import lhasa_service  # noqa: E402


class _FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture(autouse=True)
def _reset_remote_check(monkeypatch):
    monkeypatch.setattr(lhasa_service, "_LAST_REMOTE_CHECK_AT", None)


def test_ensure_lhasa_data_fresh_within_ttl_skips_fetch(tmp_path, monkeypatch):
    npz_path = tmp_path / "lhasa_latest.npz"
    meta_path = tmp_path / "lhasa_meta.json"
    npz_path.write_bytes(b"existing-npz")
    meta_path.write_text(json.dumps({"data_date": "20261225T0000"}), encoding="utf-8")

    calls = []

    def _unexpected_get(url, timeout=10.0):
        calls.append(url)
        raise AssertionError("Should not fetch while local file is within TTL")

    monkeypatch.setattr(lhasa_service.requests, "get", _unexpected_get)
    monkeypatch.setattr(lhasa_service, "_LAST_REMOTE_CHECK_AT", time.time())

    assert lhasa_service.ensure_lhasa_data(npz_path=npz_path, meta_path=meta_path) is True
    assert calls == []


def test_ensure_lhasa_data_expired_ttl_fetches_and_replaces_atomically(tmp_path, monkeypatch):
    npz_path = tmp_path / "lhasa_latest.npz"
    meta_path = tmp_path / "lhasa_meta.json"
    npz_path.write_bytes(b"old-npz")
    meta_path.write_text(json.dumps({"data_date": "20261220T0000"}), encoding="utf-8")

    new_meta = json.dumps({"data_date": "20261226T0000"}).encode("utf-8")
    calls = []

    def _fake_get(url, timeout=10.0):
        calls.append(url)
        if url.endswith("lhasa_latest.npz"):
            return _FakeResponse(b"new-npz-bytes")
        if url.endswith("lhasa_meta.json"):
            return _FakeResponse(new_meta)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(lhasa_service.requests, "get", _fake_get)
    monkeypatch.setattr(
        lhasa_service,
        "_LAST_REMOTE_CHECK_AT",
        time.time() - (lhasa_service.TTL_HOURS + 1.0) * 3600.0,
    )

    assert lhasa_service.ensure_lhasa_data(npz_path=npz_path, meta_path=meta_path) is True
    assert len(calls) == 2
    assert calls[0].endswith("/data-lhasa/data/processed/lhasa_latest.npz")
    assert calls[1].endswith("/data-lhasa/data/processed/lhasa_meta.json")
    assert npz_path.read_bytes() == b"new-npz-bytes"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["data_date"] == "20261226T0000"
    assert not (tmp_path / "lhasa_latest.npz.tmp").exists()
    assert not (tmp_path / "lhasa_meta.json.tmp").exists()


def test_ensure_lhasa_data_fetch_error_returns_false_when_missing_and_preserves_existing(
    tmp_path, monkeypatch
):
    missing_npz = tmp_path / "missing.npz"
    missing_meta = tmp_path / "missing.json"

    def _boom(url, timeout=10.0):
        raise RuntimeError("network down")

    monkeypatch.setattr(lhasa_service.requests, "get", _boom)

    # Missing local file -> returns False cleanly.
    assert lhasa_service.ensure_lhasa_data(npz_path=missing_npz, meta_path=missing_meta) is False
    assert not missing_npz.exists()

    # Existing local file -> kept untouched (no partial/tmp left behind).
    existing_npz = tmp_path / "lhasa_latest.npz"
    existing_meta = tmp_path / "lhasa_meta.json"
    existing_npz.write_bytes(b"original-npz")
    existing_meta.write_text(json.dumps({"data_date": "20261225T0000"}), encoding="utf-8")
    monkeypatch.setattr(
        lhasa_service,
        "_LAST_REMOTE_CHECK_AT",
        time.time() - (lhasa_service.TTL_HOURS + 2.0) * 3600.0,
    )

    assert lhasa_service.ensure_lhasa_data(npz_path=existing_npz, meta_path=existing_meta) is True
    assert existing_npz.read_bytes() == b"original-npz"
    assert json.loads(existing_meta.read_text(encoding="utf-8"))["data_date"] == "20261225T0000"
    assert not (tmp_path / "lhasa_latest.npz.tmp").exists()
    assert not (tmp_path / "lhasa_meta.json.tmp").exists()


def test_ensure_lhasa_data_force_bypasses_ttl(tmp_path, monkeypatch):
    npz_path = tmp_path / "lhasa_latest.npz"
    meta_path = tmp_path / "lhasa_meta.json"
    npz_path.write_bytes(b"old-npz")
    meta_path.write_text(json.dumps({"data_date": "20261225T0000"}), encoding="utf-8")

    calls = []

    def _fake_get(url, timeout=10.0):
        calls.append(url)
        if url.endswith("lhasa_latest.npz"):
            return _FakeResponse(b"forced-npz")
        return _FakeResponse(json.dumps({"data_date": "20261226T0000"}).encode("utf-8"))

    monkeypatch.setattr(lhasa_service.requests, "get", _fake_get)
    monkeypatch.setattr(lhasa_service, "_LAST_REMOTE_CHECK_AT", time.time())

    assert (
        lhasa_service.ensure_lhasa_data(force=True, npz_path=npz_path, meta_path=meta_path) is True
    )
    assert len(calls) == 2
    assert npz_path.read_bytes() == b"forced-npz"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["data_date"] == "20261226T0000"
