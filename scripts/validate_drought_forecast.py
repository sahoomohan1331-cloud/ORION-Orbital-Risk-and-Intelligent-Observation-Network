"""
Offline SPEI-3 / SPEI-6 drought forecast validation & promotion-gate harness.

Network-free and stdlib-only. Never fabricates a "real backtest": when invoked
without ``--fixtures``, runs a deterministic synthetic smoke-test fixture and
marks promotion as FAIL (experimental: true) explicitly.

Usage:
    python scripts/validate_drought_forecast.py
    python scripts/validate_drought_forecast.py --fixtures path/to/events.json
    python scripts/validate_drought_forecast.py --fixtures path/to/events.json --strict

Fixture JSON format (chronologically sortable objects):
    [
      {
        "timestamp": "2024-06-01T00:00:00Z",
        "observed_spei": -1.4,
        "predicted_spei": -1.2,
        "drought_label": 1,
        "drought_predicted": 1,
        "probability": 0.71
      }
    ]
Optional top-level wrapper dict: {"source": "real_india_spei3_hindcast", "events": [...]}
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROMOTION_CRITERIA = {
    "min_test_positives": 30,
    "max_mae": 0.65,
    "max_rmse": 0.85,
    "min_anomaly_corr": 0.55,
    "min_f1": 0.65,
    "min_precision": 0.55,
    "min_recall": 0.65,
    "max_false_alarm_rate": 0.15,
    "max_brier_score": 0.18,
}


def _synthetic_smoke_fixture() -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministic synthetic fixture for pipeline smoke-testing ONLY."""
    events: List[Dict[str, Any]] = []
    for idx in range(40):
        year = 2020 + (idx // 8)
        month = 1 + (idx % 12)
        is_drought = 1 if idx % 3 == 0 else 0
        obs = -1.45 if is_drought else -0.15 + (0.2 if idx % 4 == 0 else -0.2)
        pred = -1.20 if is_drought else (-0.10 if idx % 5 != 0 else -1.05)
        prob = 0.72 if is_drought else (0.16 if idx % 5 != 0 else 0.56)
        events.append(
            {
                "timestamp": f"{year:04d}-{month:02d}-01T00:00:00Z",
                "observed_spei": round(obs, 3),
                "predicted_spei": round(pred, 3),
                "drought_label": is_drought,
                "drought_predicted": 1 if pred <= -1.0 else 0,
                "probability": prob,
            }
        )
    return "synthetic_smoke_fixture", events


def _load_fixtures(path: Optional[Path]) -> Tuple[str, List[Dict[str, Any]]]:
    if path is None:
        return _synthetic_smoke_fixture()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        source = str(raw.get("source") or "user_fixture")
        events = raw.get("events")
        if not isinstance(events, list):
            raise ValueError("Fixture object must contain an 'events' list")
        return source, events
    if isinstance(raw, list):
        return "user_fixture", raw
    raise ValueError("Fixture JSON must be a list or an object with 'events'")


def _temporal_split(
    events: List[Dict[str, Any]], train_ratio: float = 0.7
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ordered = sorted(events, key=lambda item: str(item.get("timestamp", "")))
    if len(ordered) < 2:
        raise ValueError("Need at least 2 records for a temporal split")
    cut = max(1, min(len(ordered) - 1, int(len(ordered) * train_ratio)))
    return ordered[:cut], ordered[cut:]


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def _compute_metrics(test_events: List[Dict[str, Any]]) -> Dict[str, Any]:
    obs_pairs = [
        (float(e["observed_spei"]), float(e["predicted_spei"]))
        for e in test_events
        if isinstance(e.get("observed_spei"), (int, float))
        and not isinstance(e.get("observed_spei"), bool)
        and isinstance(e.get("predicted_spei"), (int, float))
        and not isinstance(e.get("predicted_spei"), bool)
    ]
    if obs_pairs:
        obs_vals = [p[0] for p in obs_pairs]
        pred_vals = [p[1] for p in obs_pairs]
        mae = round(sum(abs(o - p) for o, p in obs_pairs) / len(obs_pairs), 4)
        rmse = round(math.sqrt(sum((o - p) ** 2 for o, p in obs_pairs) / len(obs_pairs)), 4)
        corr = _pearson(obs_vals, pred_vals)
    else:
        mae = None
        rmse = None
        corr = None

    labels = [
        1 if e.get("drought_label") or (isinstance(e.get("observed_spei"), (int, float)) and e["observed_spei"] <= -1.0) else 0
        for e in test_events
    ]
    preds = [
        1 if e.get("drought_predicted") or (isinstance(e.get("predicted_spei"), (int, float)) and e["predicted_spei"] <= -1.0) else 0
        for e in test_events
    ]

    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = round((2 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) > 0 else None
    far = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None

    has_all_probs = all(
        isinstance(e.get("probability"), (int, float))
        and not isinstance(e.get("probability"), bool)
        for e in test_events
    )
    brier = (
        round(sum((float(e["probability"]) - y) ** 2 for e, y in zip(test_events, labels)) / len(labels), 4)
        if has_all_probs and labels
        else None
    )

    return {
        "test_count": len(labels),
        "test_positives": sum(labels),
        "spei_mae": mae,
        "spei_rmse": rmse,
        "anomaly_corr": corr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "false_alarm_rate": far,
        "brier_score": brier,
    }


def _evaluate_criteria(source: str, metrics: Dict[str, Any]) -> Dict[str, bool]:
    is_real = source.lower() not in {"synthetic", "synthetic_smoke_fixture"}
    c = PROMOTION_CRITERIA
    checks = {
        "real_historical_data": is_real,
        "min_test_positives": metrics["test_positives"] >= c["min_test_positives"],
        "min_f1": metrics["f1"] is not None and metrics["f1"] >= c["min_f1"],
        "min_precision": metrics["precision"] is not None and metrics["precision"] >= c["min_precision"],
        "min_recall": metrics["recall"] is not None and metrics["recall"] >= c["min_recall"],
        "max_false_alarm_rate": (
            metrics["false_alarm_rate"] is not None
            and metrics["false_alarm_rate"] <= c["max_false_alarm_rate"]
        ),
    }
    if metrics["spei_mae"] is not None:
        checks["max_mae"] = metrics["spei_mae"] <= c["max_mae"]
    if metrics["spei_rmse"] is not None:
        checks["max_rmse"] = metrics["spei_rmse"] <= c["max_rmse"]
    if metrics["anomaly_corr"] is not None:
        checks["min_anomaly_corr"] = metrics["anomaly_corr"] >= c["min_anomaly_corr"]
    if metrics["brier_score"] is not None:
        checks["max_brier_score"] = metrics["brier_score"] <= c["max_brier_score"]
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline SPEI drought forecast validation harness.")
    parser.add_argument("--fixtures", type=Path, default=None, help="Path to JSON fixtures file.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Temporal train split ratio.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when promotion criteria fail.")
    args = parser.parse_args()

    source, events = _load_fixtures(args.fixtures)
    train_events, test_events = _temporal_split(events, train_ratio=args.train_ratio)
    metrics = _compute_metrics(test_events)
    checks = _evaluate_criteria(source, metrics)
    promoted = all(checks.values())

    print("=== SPEI Drought Forecast Offline Validation Harness ===")
    if source == "synthetic_smoke_fixture":
        print("DATA SOURCE: SYNTHETIC SMOKE-TEST FIXTURE — NOT A REAL HISTORICAL BACKTEST")
    else:
        print(f"DATA SOURCE: {source}")
    print(f"Temporal split: train={len(train_events)} | test={len(test_events)}")
    print("Metrics:", json.dumps(metrics, indent=2))
    print("Promotion criteria:")
    for name, passed in checks.items():
        print(f"  - {name}: {'PASS' if passed else 'FAIL'}")
    print(f"PROMOTION: {'PASS' if promoted else 'FAIL (remains experimental: true)'}")

    if args.strict and not promoted:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
