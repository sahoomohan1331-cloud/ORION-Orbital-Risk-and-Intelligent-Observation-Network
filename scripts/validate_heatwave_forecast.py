"""
Offline multi-horizon heatwave forecast validation & promotion-gate harness.

Network-free and stdlib-only. Never fabricates a "real backtest": when invoked
without ``--fixtures``, runs a deterministic synthetic smoke-test fixture and
marks promotion as FAIL (experimental: true) explicitly.

Usage:
    python scripts/validate_heatwave_forecast.py
    python scripts/validate_heatwave_forecast.py --fixtures path/to/events.json
    python scripts/validate_heatwave_forecast.py --fixtures path/to/events.json --strict

Fixture JSON format (chronologically sortable objects):
    [
      {
        "timestamp": "2024-05-12T00:00:00Z",
        "label": 1,
        "predicted": 1,
        "probability": 0.72,
        "lead_time_days": 5
      }
    ]
Optional top-level wrapper dict: {"source": "real_ghcn_india_heatwaves", "events": [...]}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROMOTION_CRITERIA = {
    "min_test_positives": 30,
    "min_f1": 0.65,
    "min_pr_auc": 0.60,
    "min_recall": 0.65,
    "min_precision": 0.55,
    "max_false_alarm_rate": 0.15,
    "max_brier_score": 0.18,
    "min_mean_lead_time_days": 2.0,
}


def _synthetic_smoke_fixture() -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministic synthetic fixture for pipeline smoke-testing ONLY."""
    events: List[Dict[str, Any]] = []
    for idx in range(40):
        year = 2020 + (idx // 8)
        month = 3 + (idx % 6)
        is_pos = 1 if idx % 3 == 0 else 0
        prob = 0.72 if is_pos else (0.14 if idx % 5 != 0 else 0.56)
        lead_days = 4 if is_pos else None
        events.append(
            {
                "timestamp": f"{year:04d}-{month:02d}-10T00:00:00Z",
                "label": is_pos,
                "predicted": 1 if prob >= 0.5 else 0,
                "probability": prob,
                "lead_time_days": lead_days,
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
        raise ValueError("Need at least 2 events for a temporal split")
    cut = max(1, min(len(ordered) - 1, int(len(ordered) * train_ratio)))
    return ordered[:cut], ordered[cut:]


def _pr_auc(labels: List[int], scores: List[float]) -> Optional[float]:
    positives = sum(labels)
    if positives == 0 or len(labels) != len(scores):
        return None
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return round(area, 4)


def _compute_metrics(test_events: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = [1 if e.get("label") else 0 for e in test_events]
    preds = [1 if e.get("predicted") else 0 for e in test_events]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round((2 * tp) / (2 * tp + fp + fn), 4)
        if (2 * tp + fp + fn) > 0
        else None
    )
    far = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None

    tp_leads = [
        float(e["lead_time_days"])
        for e, y, p in zip(test_events, labels, preds)
        if y == 1
        and p == 1
        and isinstance(e.get("lead_time_days"), (int, float))
        and not isinstance(e.get("lead_time_days"), bool)
    ]
    mean_lead_time_days = round(sum(tp_leads) / len(tp_leads), 2) if tp_leads else None

    has_all_probs = all(
        isinstance(e.get("probability"), (int, float))
        and not isinstance(e.get("probability"), bool)
        for e in test_events
    )
    probs = [float(e["probability"]) for e in test_events] if has_all_probs else []
    brier = (
        round(sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels), 4)
        if has_all_probs and labels
        else None
    )
    pr_auc = _pr_auc(labels, probs) if has_all_probs else None

    return {
        "test_count": len(labels),
        "test_positives": sum(labels),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "false_alarm_rate": far,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "mean_lead_time_days": mean_lead_time_days,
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
    if metrics["pr_auc"] is not None:
        checks["min_pr_auc"] = metrics["pr_auc"] >= c["min_pr_auc"]
    if metrics["brier_score"] is not None:
        checks["max_brier_score"] = metrics["brier_score"] <= c["max_brier_score"]
    if metrics["mean_lead_time_days"] is not None:
        checks["min_mean_lead_time_days"] = (
            metrics["mean_lead_time_days"] >= c["min_mean_lead_time_days"]
        )
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline heatwave forecast validation harness.")
    parser.add_argument("--fixtures", type=Path, default=None, help="Path to JSON fixtures file.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Temporal train split ratio.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when promotion criteria fail.")
    args = parser.parse_args()

    source, events = _load_fixtures(args.fixtures)
    train_events, test_events = _temporal_split(events, train_ratio=args.train_ratio)
    metrics = _compute_metrics(test_events)
    checks = _evaluate_criteria(source, metrics)
    promoted = all(checks.values())

    print("=== Multi-Horizon Heatwave Forecast Offline Validation Harness ===")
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
