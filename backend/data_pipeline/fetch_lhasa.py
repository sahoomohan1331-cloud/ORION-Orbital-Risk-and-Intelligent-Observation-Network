"""
Standalone NASA LHASA NRT Daily Grid Fetcher.

Downloads the latest daily NASA LHASA v2 XGBoost landslide hazard NetCDF4 grid
(~190 MB) from portal.nccs.nasa.gov outside the API request path, slices it to
the configured bounding box (default: South Asia / India 5..38N, 67..98E), and
writes a compact float32 NPZ + JSON metadata pair read by lhasa_service.py.

Requires optional dependency `netCDF4` (not installed in minimal CI).
Usage:
    python backend/data_pipeline/fetch_lhasa.py
    python backend/data_pipeline/fetch_lhasa.py --global
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import requests

LHASA_NRT_BASE = "https://portal.nccs.nasa.gov/datashare/landslides/nrt/hazard/"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw" / "lhasa"
OUT_NPZ = REPO_ROOT / "data" / "processed" / "lhasa_latest.npz"
OUT_META = REPO_ROOT / "data" / "processed" / "lhasa_meta.json"
ARCHIVE_DIR = REPO_ROOT / "data" / "processed" / "lhasa_archive"
ARCHIVE_KEEP_DAYS = 7
ARCHIVE_NPZ_RE = re.compile(r"^lhasa_(\d{8})\.npz$")
DEFAULT_BBOX = (5.0, 38.0, 67.0, 98.0)  # lat_min, lat_max, lon_min, lon_max (India region)


def find_latest_nc4_filename(timeout: float = 30.0) -> str:
    resp = requests.get(LHASA_NRT_BASE, timeout=timeout)
    resp.raise_for_status()
    files = sorted(set(re.findall(r'href="(\d{8}T\d{4}\.nc4)"', resp.text)))
    if not files:
        raise RuntimeError(f"No NRT .nc4 files listed at {LHASA_NRT_BASE}")
    return files[-1]


def download_nc4(filename: str, dest_dir: Path = RAW_DIR, timeout: float = 120.0) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if target.is_file() and target.stat().st_size > 1_000_000:
        return target
    url = LHASA_NRT_BASE + filename
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        tmp = target.with_suffix(".nc4.part")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
        tmp.replace(target)
    return target


def _derive_date_key(data_date: str) -> str:
    """Convert a data_date like '20261225T0000' or '2026-12-25' into 'YYYYMMDD'."""
    digits = re.sub(r"[^0-9]", "", str(data_date))
    if len(digits) < 8:
        raise ValueError(f"Cannot derive YYYYMMDD archive key from data_date={data_date!r}")
    return digits[:8]


def _write_npz_atomic(target: Path, lats: np.ndarray, lons: np.ndarray, probs: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, lat=lats, lon=lons, probability=probs)
    tmp.replace(target)


def _write_text_atomic(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(target)


def prune_lhasa_archive(archive_dir: Path = ARCHIVE_DIR, keep: int = ARCHIVE_KEEP_DAYS) -> List[Path]:
    """Delete oldest archived lhasa_<YYYYMMDD>.npz/.json pairs until at most `keep` remain."""
    if not archive_dir.is_dir():
        return []
    entries: List[Tuple[str, Path]] = []
    for path in archive_dir.iterdir():
        if not path.is_file():
            continue
        match = ARCHIVE_NPZ_RE.match(path.name)
        if match:
            entries.append((match.group(1), path))
    entries.sort(key=lambda item: item[0])

    deleted: List[Path] = []
    while len(entries) > max(0, keep):
        _, oldest_npz = entries.pop(0)
        oldest_meta = oldest_npz.with_suffix(".json")
        oldest_npz.unlink(missing_ok=True)
        deleted.append(oldest_npz)
        if oldest_meta.exists():
            oldest_meta.unlink(missing_ok=True)
            deleted.append(oldest_meta)
    return deleted


def extract_compact_grid(
    nc4_path: Path,
    out_npz: Path = OUT_NPZ,
    out_meta: Path = OUT_META,
    bbox: Tuple[float, float, float, float] | None = DEFAULT_BBOX,
    archive_dir: Path | None = ARCHIVE_DIR,
    keep_archive: int = ARCHIVE_KEEP_DAYS,
) -> dict:
    try:
        import netCDF4  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install netCDF4 to convert NASA LHASA .nc4 grids: pip install netCDF4") from exc

    with netCDF4.Dataset(nc4_path, "r") as ds:
        lat_name = next((n for n in ("lat", "latitude", "y") if n in ds.variables), None)
        lon_name = next((n for n in ("lon", "longitude", "x") if n in ds.variables), None)
        if not lat_name or not lon_name:
            raise KeyError(f"Missing lat/lon variables in {list(ds.variables.keys())}")

        data_name = next(
            (n for n in ("p_landslide", "hazard", "probability") if n in ds.variables),
            next((n for n, v in ds.variables.items() if v.ndim >= 2 and n not in (lat_name, lon_name)), None),
        )
        if not data_name:
            raise KeyError(f"No 2D hazard variable found in {list(ds.variables.keys())}")

        lats = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lons = np.asarray(ds.variables[lon_name][:], dtype=np.float64)
        var = ds.variables[data_name]

        if bbox is not None:
            lat_min, lat_max, lon_min, lon_max = bbox
            lat_mask = (lats >= lat_min) & (lats <= lat_max)
            lon_mask = (lons >= lon_min) & (lons <= lon_max)
            if not np.any(lat_mask) or not np.any(lon_mask):
                raise ValueError(f"Bounding box {bbox} did not overlap LHASA coordinates.")
            lats_sub = lats[lat_mask]
            lons_sub = lons[lon_mask]
            raw_slice = var[0, lat_mask, lon_mask] if var.ndim == 3 else var[lat_mask, lon_mask]
        else:
            lats_sub = lats
            lons_sub = lons
            raw_slice = var[0, :, :] if var.ndim == 3 else var[:, :]

        arr = np.ma.filled(raw_slice, np.nan).astype(np.float32)

    data_date = nc4_path.stem
    meta = {
        "source": "NASA LHASA v2 (XGBoost NRT)",
        "source_url": LHASA_NRT_BASE + nc4_path.name,
        "filename": nc4_path.name,
        "variable": data_name,
        "data_date": data_date,
        "bbox": list(bbox) if bbox is not None else "global",
        "shape": list(arr.shape),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_json = json.dumps(meta, indent=2)

    if archive_dir is not None:
        date_key = _derive_date_key(data_date)
        archive_dir.mkdir(parents=True, exist_ok=True)
        arch_npz = archive_dir / f"lhasa_{date_key}.npz"
        arch_meta = archive_dir / f"lhasa_{date_key}.json"
        _write_npz_atomic(arch_npz, lats_sub, lons_sub, arr)
        _write_text_atomic(arch_meta, meta_json)
        prune_lhasa_archive(archive_dir=archive_dir, keep=keep_archive)

    # Keep lhasa_latest.npz + lhasa_meta.json updated atomically for compatibility.
    _write_npz_atomic(out_npz, lats_sub, lons_sub, arr)
    _write_text_atomic(out_meta, meta_json)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and compact the latest NASA LHASA NRT landslide grid.")
    parser.add_argument("--global", dest="use_global", action="store_true", help="Keep full global grid instead of India bbox.")
    args = parser.parse_args()

    filename = find_latest_nc4_filename()
    print(f"Latest NASA LHASA NRT file: {filename}")
    nc4_path = download_nc4(filename)
    bbox = None if args.use_global else DEFAULT_BBOX
    meta = extract_compact_grid(nc4_path, bbox=bbox)
    print(f"Saved compact LHASA grid: {OUT_NPZ} ({meta['shape']}, variable={meta['variable']})")


if __name__ == "__main__":
    main()
