"""

agent_society keys:
    amazon_train, goodreads_train, yelp_train   — train JSONs
    amazon_test,  goodreads_test,  yelp_test    — test  JSONs
    users                                        — user_sample.json LIST
    items                                        — item_sample.json LIST

mask_adoption keys:
    agent_attributes   — agent_attributes.csv rows
    daily_aggregate    — daily_aggregate_data.csv rows
    train_data         — time_series_data.csv ALL rows (days 0-39)
    social_network     — social_network.pkl
    calibrated_params  — calibrated_parameters.json
"""
from __future__ import annotations

import csv
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _rjson(p: Path) -> Any:
    with open(p) as f:
        return json.load(f)

def _rcsv(p: Path) -> List[Dict]:
    with open(p, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def load_data(task: str, data_dir: Path) -> Dict[str, Any]:
    """
    Load raw data for *task*.  Return value is a flat dict whose keys
    are identical to s6.py's load_data() so downstream code is unchanged.
    """
    data_dir = Path(data_dir)

    # ── agent_society ──────────────────────────────────────────────────────────
    if task == "agent_society":
        d = data_dir / "agent_society"
        return {
            # train splits — dict keyed by string index → {user_id, item_id, stars, review, datatype}
            "amazon_train":    _rjson(d / "amazon_train_sample.json"),
            "goodreads_train": _rjson(d / "goodreads_train_sample.json"),
            "yelp_train":      _rjson(d / "yelp_train_sample.json"),
            # test splits — same schema; stars field present (ground truth)
            "amazon_test":     _rjson(d / "amazon_test_sample.json"),
            "goodreads_test":  _rjson(d / "goodreads_test_sample.json"),
            "yelp_test":       _rjson(d / "yelp_test_sample.json"),
            # metadata — both are LISTs with 'user_id' / 'item_id' as primary key
            "users":           _rjson(d / "user_sample.json"),
            "items":           _rjson(d / "item_sample.json"),
        }

    # ── mask_adoption ──────────────────────────────────────────────────────────
    if task == "mask_adoption":
        d = data_dir / "mask_adoption_data"
        with open(d / "social_network.pkl", "rb") as f:
            network = pickle.load(f)
        return {
            # rows: agent_id, age_group, occupation, risk_perception
            "agent_attributes":  _rcsv(d / "agent_attributes.csv"),
            # rows: day, mask_rate, info_rate, dataset (train=days 0-29, test=days 30-39)
            "daily_aggregate":   _rcsv(d / "daily_aggregate_data.csv"),
            # train_data.csv: days 0-14, 100 agents/day (explicit train split)
            "train_data":        _rcsv(d / "train_data.csv"),
            # test_data.csv: days 30-39, 1000 agents/day (explicit test split)
            "test_data_ts":      _rcsv(d / "test_data.csv"),
            # INT keys 0-999; layers: family, work_school, community, all
            "social_network":    network,
            # best calibrated params from EvoCalibrator (used as LLM hint)
            "calibrated_params": _rjson(
                d / "outputs_EvoCalibrator" / "calibrated_parameters.json"
            ),
        }

    raise ValueError(
        f"Unknown task: '{task}'. Choose from: "
        "agent_society, mask_adoption"
    )

