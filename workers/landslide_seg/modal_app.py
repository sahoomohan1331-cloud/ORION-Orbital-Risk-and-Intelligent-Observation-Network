"""
Modal reference worker for ORION's landslide_image_check contract.

Model: harshinde/DeepSlide_Models (mit, gated=False, deeplabv3.pth = 107.2 MB)
Architecture verified directly from ``deeplabv3.pth`` state_dict (380 keys):
  - Class: ``segmentation_models_pytorch.DeepLabV3Plus``
    (decoder.block1.0.weight (48,256,1,1), decoder.block2.0.0.weight (304,1,3,3),
     separable ASPP convs.1.0.0.weight (2048,1,3,3))
  - Encoder: ``resnet50`` (bottleneck conv1/2/3; layer3=6 blocks, layer4=3 blocks)
  - Input: ``in_channels=14`` (encoder.conv1.weight (64,14,7,7))
  - Output: ``classes=1`` binary logit (segmentation_head.0.weight (1,256,1,1))
  - Lightning wrapper prefix: ``model.model.`` + trailing loss key ``wce.weight``

Landslide4Sense 14-band order (128x128 at ~10 m):
  0..11: Sentinel-2 B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12 (B8A omitted)
  12:    Slope (ALOS PALSAR, degrees)
  13:    DEM (ALOS PALSAR, meters)

Option B (honest chip handling):
  - When a caller supplies a 14-band chip (``chip_14band`` nested array or
    ``chip_path`` ``.npy`` inside ``/chips`` or ``/models``), runs real
    ``DeepLabV3Plus(resnet50)`` inference and returns ``status: "ok"``.
  - On coordinate-only STAC lookup via Element84 Earth Search ``sentinel-2-l2a``:
    checks cloud cover (``> 50%`` -> ``"cloud_masked"``). On clear-sky scenes,
    returns honest ``"unavailable"`` naming the missing Landslide4Sense bands
    (``B10`` cirrus is L1C-only; ALOS PALSAR slope & DEM are not in L2A STAC)
    rather than substituting mismatched bands silently.

Pure-Python handler helpers stay importable without Modal, rasterio, torch,
segmentation_models_pytorch, or network access so ``smoke_test.py`` runs fully
offline in CI.
"""

from __future__ import annotations

import hmac
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HF_REPO_ID = "harshinde/DeepSlide_Models"
WEIGHTS_FILENAME = "deeplabv3.pth"
VOLUME_MODEL_DIR = "/models/landslide_seg"
ALLOWED_CHIP_PREFIXES = ("/models", "/chips")
EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
MAX_CLOUD_COVER_PCT = 50.0
EXPECTED_IN_CHANNELS = 14
EXPECTED_NUM_CLASSES = 1
EXPECTED_PATCH_SIZE = 128

# Standard Landslide4Sense benchmark 14-channel global mean vector.
# ASSUMPTION NOTE: The harshinde/DeepSlide_Models HF card does NOT publish its
# exact training normalization mean/std. Dividing by the official Landslide4Sense
# baseline mean vector is explicitly flagged in metadata and README until
# confirmed by the deployer.
LANDSLIDE4SENSE_MEAN_VECTOR: Tuple[float, ...] = (
    1111.81236406,  # 0: B1 Coastal aerosol
    824.63171476,   # 1: B2 Blue
    663.41636217,   # 2: B3 Green
    445.17289745,   # 3: B4 Red
    645.85829260,   # 4: B5 Red Edge 1
    1547.73508126,  # 5: B6 Red Edge 2
    1960.44401001,  # 6: B7 Red Edge 3
    1941.32229668,  # 7: B8 NIR
    674.07572865,   # 8: B9 Water vapour
    9.04787384,     # 9: B10 SWIR Cirrus (L1C-only — absent in L2A STAC)
    1113.98338755,  # 10: B11 SWIR 1
    519.90397929,   # 11: B12 SWIR 2
    20.29228266,    # 12: ALOS PALSAR Slope (degrees)
    772.83144788,   # 13: ALOS PALSAR DEM (meters)
)

MISSING_STAC_L2A_BANDS: List[str] = [
    "B10 (SWIR cirrus — Sentinel-2 L1C only, absent from L2A STAC)",
    "B13 (ALOS PALSAR slope — absent from Element84 L2A STAC)",
    "B14 (ALOS PALSAR DEM — Element84 provides cop-dem-glo-30, not ALOS PALSAR)",
]


def _verify_bearer(auth_header: Optional[str], expected_token: str) -> bool:
    """Constant-time Bearer check when expected_token is configured."""
    token = expected_token.strip()
    if not token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, token)


def build_deeplab_model(
    in_channels: int = EXPECTED_IN_CHANNELS,
    num_classes: int = EXPECTED_NUM_CLASSES,
) -> Any:
    """Instantiate exact checkpoint architecture: smp.DeepLabV3Plus(resnet50)."""
    import segmentation_models_pytorch as smp

    return smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=in_channels,
        classes=num_classes,
        activation=None,
    )


def strip_lightning_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip ``model.model.`` Lightning prefix and drop loss-only ``wce.weight``."""
    cleaned: Dict[str, Any] = {}
    for key, val in state_dict.items():
        if key == "wce.weight":
            continue
        if key.startswith("model.model."):
            cleaned[key[len("model.model.") :]] = val
        else:
            cleaned[key] = val
    return cleaned


def preprocess_chip_to_tensor(chip: Any) -> Tuple[List[List[List[float]]], Dict[str, str]]:
    """Validate a (14, H, W) Landslide4Sense chip and normalize by official mean vector.

    ASSUMPTION: ``harshinde/DeepSlide_Models`` omits training normalization details;
    this uses the published Landslide4Sense baseline division ``x / img_mean`` and
    labels the output ``normalization="landslide4sense_mean_vector_assumed"``.
    Returns plain nested float lists ``(14, H, W)`` so tests need no numpy/torch.
    """
    if not isinstance(chip, (list, tuple)) and not hasattr(chip, "tolist"):
        raise ValueError("chip_14band must be a 3D (14, H, W) array or nested list")
    raw = chip.tolist() if hasattr(chip, "tolist") else list(chip)
    if len(raw) != EXPECTED_IN_CHANNELS:
        raise ValueError(
            f"Expected {EXPECTED_IN_CHANNELS} Landslide4Sense bands, got {len(raw)}"
        )

    height = len(raw[0]) if isinstance(raw[0], (list, tuple)) else 0
    width = len(raw[0][0]) if height > 0 and isinstance(raw[0][0], (list, tuple)) else 0
    if height <= 0 or width <= 0:
        raise ValueError("chip_14band spatial dimensions (H, W) must be positive")

    normalized: List[List[List[float]]] = []
    for c_idx in range(EXPECTED_IN_CHANNELS):
        band = raw[c_idx]
        if not isinstance(band, (list, tuple)) or len(band) != height:
            raise ValueError(f"Band {c_idx} height mismatch (expected {height})")
        denom = LANDSLIDE4SENSE_MEAN_VECTOR[c_idx]
        norm_band: List[List[float]] = []
        for r_idx in range(height):
            row = band[r_idx]
            if not isinstance(row, (list, tuple)) or len(row) != width:
                raise ValueError(f"Band {c_idx} row {r_idx} width mismatch (expected {width})")
            norm_row: List[float] = []
            for val in row:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Non-numeric pixel at ({c_idx}, {r_idx})")
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite pixel at ({c_idx}, {r_idx})")
                norm_row.append(fval / denom)
            norm_band.append(norm_row)
        normalized.append(norm_band)

    meta = {
        "normalization": "landslide4sense_mean_vector_assumed",
        "patch_shape": f"14x{height}x{width}",
    }
    return normalized, meta


def search_latest_sentinel2_scene(
    lat: float,
    lon: float,
    lookback_days: int = 20,
    timeout: float = 10.0,
) -> Optional[Dict[str, Any]]:
    """Query Element84 Earth Search STAC for the latest Sentinel-2 L2A item."""
    import requests

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=lookback_days)
    delta = 0.02
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [lon - delta, lat - delta, lon + delta, lat + delta],
        "datetime": f"{start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}/{end_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "limit": 5,
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    resp = requests.post(EARTH_SEARCH_STAC_URL, json=body, timeout=timeout)
    resp.raise_for_status()
    features = (resp.json() or {}).get("features") or []
    if not features:
        return None
    item = features[0]
    props = item.get("properties") or {}
    return {
        "id": item.get("id"),
        "scene_date": str(props.get("datetime") or "")[:10] or None,
        "cloud_cover_pct": props.get("eo:cloud_cover"),
        "assets": item.get("assets") or {},
    }


def download_weights_lazy(model_dir: str = VOLUME_MODEL_DIR) -> Path:
    """Lazily download deeplabv3.pth into Modal Volume cache."""
    base = Path(model_dir)
    base.mkdir(parents=True, exist_ok=True)
    weights_path = base / WEIGHTS_FILENAME
    if not weights_path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=HF_REPO_ID, filename=WEIGHTS_FILENAME, local_dir=str(base))
    return weights_path


def _load_chip_from_path(chip_path: str) -> Any:
    """Load a deployer-staged .npy 14-band chip from an allowed Volume prefix."""
    import numpy as np

    resolved = Path(chip_path).resolve()
    allowed = tuple(Path(p).resolve() for p in ALLOWED_CHIP_PREFIXES)
    if not any(str(resolved).startswith(str(prefix)) for prefix in allowed):
        raise ValueError("chip_path must reside under /models or /chips")
    if resolved.suffix.lower() != ".npy" or not resolved.exists():
        raise ValueError("chip_path must point to an existing .npy file")
    return np.load(str(resolved), allow_pickle=False)


def predict_14band_chip(norm_chip: List[List[List[float]]]) -> Dict[str, Any]:
    """Run verified DeepLabV3Plus(resnet50) inference on a normalized (14,H,W) chip.

    Never returns raw uncalibrated probability maps; returns binary thresholded
    ``landslide_fraction`` (``sigmoid(logit) > 0.5``).
    """
    import torch

    weights_path = download_weights_lazy()
    raw_sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
        raw_sd = raw_sd["state_dict"]
    model = build_deeplab_model()
    model.load_state_dict(strip_lightning_prefix(raw_sd), strict=True)
    model.eval()

    x = torch.tensor([norm_chip], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)  # (1, 1, H, W)
        mask = (torch.sigmoid(logits) > 0.5).to(torch.float32)
        landslide_fraction = round(float(mask.mean().item()), 4)

    return {
        "landslide_fraction": landslide_fraction,
        "mask_url": None,
        "model_architecture": "DeepLabV3Plus/resnet50",
        "model_repo": HF_REPO_ID,
    }


def _extract_cloud_pct(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return round(float(raw), 1) if math.isfinite(float(raw)) else None


def handle_landslide_check(
    payload: Dict[str, Any],
    stac_search: Callable[[float, float], Optional[Dict[str, Any]]] = search_latest_sentinel2_scene,
    predict_chip_fn: Callable[[List[List[List[float]]]], Dict[str, Any]] = predict_14band_chip,
    load_chip_path_fn: Callable[[str], Any] = _load_chip_from_path,
) -> Dict[str, Any]:
    """Pure contract handler matching ``backend/services/landslide_seg_service.py``."""
    lat = payload.get("lat")
    lon = payload.get("lon")
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not (-90.0 <= float(lat) <= 90.0):
        return {"status": "unavailable", "confidence": "unavailable", "note": "Invalid latitude"}
    if isinstance(lon, bool) or not isinstance(lon, (int, float)) or not (-180.0 <= float(lon) <= 180.0):
        return {"status": "unavailable", "confidence": "unavailable", "note": "Invalid longitude"}

    try:
        # Cloud gate if caller explicitly provides cloud_cover_pct alongside a chip
        req_cloud = _extract_cloud_pct(payload.get("cloud_cover_pct"))
        if req_cloud is not None and req_cloud > MAX_CLOUD_COVER_PCT:
            return {
                "status": "cloud_masked",
                "confidence": "unavailable",
                "data": {
                    "cloud_cover_pct": req_cloud,
                    "scene_date": payload.get("scene_date"),
                    "landslide_fraction": None,
                    "mask_url": None,
                    "sensor": "Sentinel-2/HLS (optical)",
                },
            }

        # Path B1: Deployer-supplied 14-band Landslide4Sense chip -> real inference
        chip_obj = payload.get("chip_14band")
        chip_path = payload.get("chip_path")
        if chip_obj is not None or (isinstance(chip_path, str) and chip_path.strip()):
            if chip_obj is None:
                chip_obj = load_chip_path_fn(chip_path.strip())
            norm_chip, prep_meta = preprocess_chip_to_tensor(chip_obj)
            pred = predict_chip_fn(norm_chip)
            cleaned = {k: v for k, v in pred.items() if str(k).lower() != "probability"}
            cleaned.update(prep_meta)
            cleaned.setdefault("scene_date", payload.get("scene_date"))
            cleaned.setdefault("cloud_cover_pct", req_cloud)
            cleaned.setdefault("sensor", "Sentinel-2/ALOS PALSAR (14-band)")
            cleaned.setdefault("input_source", "deployer_14band_chip")
            cleaned.setdefault("model_architecture", "DeepLabV3Plus/resnet50")
            cleaned.setdefault("model_repo", HF_REPO_ID)
            return {
                "status": "ok",
                "confidence": "low",
                "data": cleaned,
            }

        # Path B2: Coordinate-only STAC lookup -> cloud gate or honest missing-bands unavailable
        scene = stac_search(float(lat), float(lon))
        if not scene:
            return {
                "status": "unavailable",
                "confidence": "unavailable",
                "note": "No recent Sentinel-2 L2A scene found for coordinate",
            }

        cloud_pct = _extract_cloud_pct(scene.get("cloud_cover_pct"))
        if cloud_pct is not None and cloud_pct > MAX_CLOUD_COVER_PCT:
            return {
                "status": "cloud_masked",
                "confidence": "unavailable",
                "data": {
                    "cloud_cover_pct": cloud_pct,
                    "scene_date": scene.get("scene_date"),
                    "landslide_fraction": None,
                    "mask_url": None,
                    "sensor": "Sentinel-2/HLS (optical)",
                },
            }

        return {
            "status": "unavailable",
            "confidence": "unavailable",
            "data": {
                "scene_date": scene.get("scene_date"),
                "cloud_cover_pct": cloud_pct,
                "missing_bands": MISSING_STAC_L2A_BANDS,
                "sensor": "Sentinel-2 L2A (11 of 14 Landslide4Sense bands available)",
            },
            "note": (
                "Cannot assemble exact 14-band Landslide4Sense chip from Element84 L2A STAC "
                "(missing B10 cirrus, ALOS PALSAR slope, and ALOS PALSAR DEM). "
                "Supply chip_14band or chip_path (.npy) to run DeepLabV3Plus/resnet50 inference."
            ),
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "confidence": "unavailable",
            "note": f"Landslide seg worker error ({type(exc).__name__})",
        }


def build_fastapi_app() -> Any:
    """Create FastAPI app exposing POST / + GET /health."""
    from fastapi import FastAPI, Header, HTTPException, Request

    api = FastAPI(title="ORION Landslide Segmentation Worker", docs_url=None, redoc_url=None)

    @api.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "model": HF_REPO_ID, "architecture": "DeepLabV3Plus/resnet50"}

    @api.post("/")
    async def check(request: Request, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        expected = os.environ.get("LANDSLIDE_SEG_TOKEN", "")
        if not _verify_bearer(authorization, expected):
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        return handle_landslide_check(body)

    return api


# --- Modal deployment entrypoint (skipped cleanly when modal is not installed) ---
try:
    import modal

    app = modal.App("orion-landslide-seg")
    model_volume = modal.Volume.from_name("orion-landslide-models", create_if_missing=True)
    gpu_choice = os.environ.get("LANDSLIDE_SEG_GPU", "").strip() or None
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "fastapi>=0.110.0",
            "huggingface-hub>=0.24.0",
            "numpy>=1.26.0",
            "pystac-client>=0.8.0",
            "rasterio>=1.3.10",
            "requests>=2.32.0",
            "segmentation-models-pytorch>=0.3.3",
            "torch>=2.3.0",
        )
    )

    @app.function(
        image=image,
        gpu=gpu_choice,
        volumes={"/models": model_volume},
        secrets=[modal.Secret.from_name("orion-landslide-secret", required=False)],
        min_containers=0,
        timeout=120,
        startup_timeout=600,
    )
    @modal.asgi_app()
    def web() -> Any:
        return build_fastapi_app()
except ImportError:
    app = None
