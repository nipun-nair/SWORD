"""
Real evaluation metrics for SWORD tasks.
Ported and adapted from s6.py.

Functions:
  mae(a, b)                      – Mean Absolute Error
  rmse(a, b)                     – Root Mean Squared Error
  evaluate_agent_society(output, raw)    → dict
  evaluate_mask_adoption(output, data_dir) → dict
"""
from __future__ import annotations

import math
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple



# ─── scalar metrics ───────────────────────────────────────────────────────────

def mae(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = list(zip(a, b))
    return round(statistics.fmean(abs(float(x) - float(y)) for x, y in pairs), 4) if pairs else 99.0


def rmse(a: Sequence[float], b: Sequence[float]) -> float:
    pairs = list(zip(a, b))
    return round(math.sqrt(statistics.fmean((float(x) - float(y)) ** 2
                                            for x, y in pairs)), 4) if pairs else 99.0


def mae_to_score(m: float, max_mae: float = 4.0) -> float:
    """Convert MAE → [0,1] where 0 MAE = 1.0 and max_mae = 0.0."""
    return max(0.0, 1.0 - m / max_mae)


def rmse_to_score(r: float, max_rmse: float = 0.5) -> float:
    """Convert RMSE → [0,1]."""
    return max(0.0, 1.0 - r / max_rmse)


# ─── full-dataset evaluators ──────────────────────────────────────────────────

def evaluate_agent_society(
    output: Dict[str, float],
    raw: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate agent_society predictions (uid::iid → stars) against test data.
    Returns per-platform MAE and average MAE.
    """
    plat_maes: Dict[str, float] = {}
    for plat in ("amazon", "goodreads", "yelp"):
        preds, targets = [], []
        for entry in (raw.get(f"{plat}_test") or {}).values():
            key  = f"{entry.get('user_id', '')}::{entry.get('item_id', '')}"
            pred = output.get(key)
            if pred is not None and entry.get("stars") is not None:
                preds.append(float(pred))
                targets.append(float(entry["stars"]))
        plat_maes[plat] = mae(preds, targets)

    valid    = [v for v in plat_maes.values() if v != 99.0]
    mae_avg  = statistics.fmean(valid) if valid else 99.0
    return {
        "mae_per_platform":    plat_maes,
        "mae_avg":             round(mae_avg, 4),
        "primary_metric":      round(mae_avg, 4),
        "primary_metric_name": "MAE",
    }


def evaluate_mask_adoption(
    output: Dict[int, float],
    data_dir: Path,
) -> Dict[str, Any]:
    """
    Evaluate mask_adoption output ({day_int: mask_rate}) against daily_aggregate_data.csv.
    """
    import csv as _csv
    agg_path = Path(data_dir) / "mask_adoption_data" / "daily_aggregate_data.csv"
    all_p: List[float] = []
    all_t: List[float] = []
    try:
        with open(agg_path, newline="") as f:
            for row in _csv.DictReader(f):
                d   = int(row["day"])
                gt  = float(row["mask_rate"])
                pred = output.get(d)
                if pred is not None:
                    all_p.append(float(pred))
                    all_t.append(gt)
    except Exception as e:
        return {"error": str(e), "primary_metric": 99.0, "primary_metric_name": "RMSE"}

    rmse_val = rmse(all_p, all_t) if all_p else 99.0
    return {
        "rmse_all":            rmse_val,
        "primary_metric":      rmse_val,
        "primary_metric_name": "RMSE",
        "n_days_evaluated":    len(all_p),
    }
