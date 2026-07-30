"""
Task: Agent Society — Rating Prediction
Metric: MAE averaged across Amazon / Goodreads / Yelp
    raw["amazon_train"], raw["goodreads_train"], raw["yelp_train"]
    raw["amazon_test"],  raw["goodreads_test"],  raw["yelp_test"]
    raw["users"], raw["items"]
These give the LLM strong numerical signals without adding any API calls.
"""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sword.tasks.base import SWORDTask
from sword.core.evaluator import TaskEvaluator
from sword.utils.llm import LLMClient
from sword.tasks.data_loading import load_data
from sword.tasks.evaluation_metrics import mae, mae_to_score


# ── evaluator ─────────────────────────────────────────────────────────────────

class AgentSocietyEvaluator(TaskEvaluator):

    TASK_CONTEXT = (
        "Predict star rating 1-5 for a user-item pair. "
        "Signals: review text. "
        "Respond ONLY: {\"predicted_rating\": <float 1.0-5.0>}"
    )

    def evaluate(self, prediction: Any, ground_truth: Any) -> Dict[str, Any]:
        try:
            pred = float(
                prediction.get("predicted_rating",
                prediction.get("rating",
                prediction.get("stars",
                prediction.get("output", 3.0))))
                if isinstance(prediction, dict) else prediction
            )
            pred = max(1.0, min(5.0, pred))
        except (TypeError, ValueError):
            pred = 3.0

        gt    = float(ground_truth.get("stars", 3.0)
                      if isinstance(ground_truth, dict) else ground_truth)
        error = abs(pred - gt)
        return {
            "score":   round(mae_to_score(error, max_mae=2.0), 4),
            "feedback": (
                f"Predicted {pred:.2f}, actual {gt:.2f}, error {error:.2f}. "
            ),
            "metrics": {"predicted_stars": pred, "actual_stars": gt,
                        "absolute_error": round(error, 4)},
        }

    def get_task_context(self) -> str:
        return self.TASK_CONTEXT

    def format_input(self, raw_input: Any) -> Dict[str, Any]:
        return raw_input if isinstance(raw_input, dict) else {"input": raw_input}

    def extract_prediction(self, workflow_output: Dict[str, Any]) -> Any:
        for key in ("predicted_rating", "rating", "stars", "prediction", "output"):
            for agent_out in workflow_output.values():
                if isinstance(agent_out, dict) and key in agent_out:
                    return {"predicted_rating": agent_out[key]}
        for agent_out in workflow_output.values():
            if isinstance(agent_out, dict):
                for v in agent_out.values():
                    try:
                        f = float(v)
                        if 1.0 <= f <= 5.0:
                            return {"predicted_rating": f}
                    except (TypeError, ValueError):
                        pass
        return {"predicted_rating": 3.0}

    def evaluate_full_test(self, output: Dict[str, float],
                            raw: Dict[str, Any]) -> Dict[str, Any]:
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
        valid   = [v for v in plat_maes.values() if v != 99.0]
        mae_avg = statistics.fmean(valid) if valid else 99.0
        return {
            "mae_per_platform":    plat_maes,
            "mae_avg":             round(mae_avg, 4),
            "primary_metric":      round(mae_avg, 4),
            "primary_metric_name": "MAE",
        }



# ----task ------
class AgentSocietyTask(SWORDTask):
    """
    Rating prediction task.
    get_train_data()  →  raw["{plat}_train"].values()  for 3 platforms
    get_test_data()   →  raw["{plat}_test"].values()   for 3 platforms
    These give the LLM strong priors without any extra API calls.
    """

    @property
    def name(self) -> str:        return "agent_society"
    @property
    def description(self) -> str: return "Predict star ratings (1–5) on Amazon, Goodreads, Yelp. Metric: MAE."

    def __init__(self, llm_client: LLMClient, data_dir: str = "./data_fitting",
                 n_train: int = 30, n_test: int = 100, seed: int = 42):
        self.llm      = llm_client
        self.data_dir = Path(data_dir)
        self.n_train  = n_train
        self.n_test   = n_test
        self.seed     = seed
        self._raw:     Optional[Dict[str, Any]] = None
        self._train:   Optional[Tuple]           = None
        self._test:    Optional[Tuple]           = None

    def _ensure_loaded(self):
        if self._raw is not None:
            return
        print(f"[AgentSociety] Loading data from {self.data_dir} ...")
        self._raw      = load_data("agent_society", self.data_dir)
        

    def _build_examples(self, split: str, n: int,
                         seed_offset: int) -> Tuple[List[Any], List[Any]]:
        """
        Build (inputs, ground_truths) from raw["{plat}_{split}"].
        """
        all_examples: List[Tuple[Dict, Dict]] = []

        for plat in ("amazon", "goodreads", "yelp"):
            plat_data = self._raw.get(f"{plat}_{split}") or {}
            for entry in plat_data.values():
                uid   = entry.get("user_id", "")
                iid   = entry.get("item_id", "")
                stars = entry.get("stars")
                if not uid or not iid or stars is None:
                    continue

                inp: Dict[str, Any] = {
                    "task_type":  "rating_prediction",
                    "platform":   plat,
                    "user_id":    uid,
                    "item_id":    iid,
                    "review":     (entry.get("review") or "").strip()[:500],
                }
                gt = {"stars": float(stars), "platform": plat}
                all_examples.append((inp, gt))

        rng = random.Random(self.seed + seed_offset)
        rng.shuffle(all_examples)
        all_examples = all_examples[:n]
        return [e[0] for e in all_examples], [e[1] for e in all_examples]

    def get_train_data(self) -> Tuple[List[Any], List[Any]]:
        if self._train is None:
            self._ensure_loaded()
            self._train = self._build_examples("train", self.n_train, 0)
        return self._train

    def get_test_data(self) -> Tuple[List[Any], List[Any]]:
        if self._test is None:
            self._ensure_loaded()
            self._test = self._build_examples("test", self.n_test, 1)
        return self._test

    def get_evaluator(self) -> TaskEvaluator:
        return AgentSocietyEvaluator()

    def get_raw_data(self) -> Dict[str, Any]:
        self._ensure_loaded()
        return self._raw

    def build_full_output_dict(self, workflow_output_list, test_inputs) -> Dict[str, float]:
        evaluator = self.get_evaluator()
        result    = {}
        for inp, wf_out in zip(test_inputs, workflow_output_list):
            uid  = inp.get("user_id", "")
            iid  = inp.get("item_id", "")
            pred = evaluator.extract_prediction(wf_out)
            try:
                stars = max(1.0, min(5.0, float(pred.get("predicted_rating", 3.0))))
            except (TypeError, ValueError):
                stars = 3.0
            result[f"{uid}::{iid}"] = stars
        return result
