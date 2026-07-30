"""
Task: Mask Adoption — Daily Mask-Wearing Rate Prediction
Metric: RMSE vs daily_aggregate_data.csv

Data access matches s6.py exactly:
    raw["train_data"]       → time_series_data.csv ALL rows, {day, agent_id, wearing_mask, received_info}
    raw["agent_attributes"] → agent_attributes.csv rows, {agent_id, age_group, occupation, risk_perception}
    raw["daily_aggregate"]  → daily_aggregate_data.csv rows, {day, mask_rate, info_rate, dataset}
    raw["social_network"]   → pkl dict, INT keys, layers: family, work_school, community, all
    raw["calibrated_params"]→ calibrated_parameters.json

Day split (no explicit file split — same as s6.py):
    train: days 0–29  from raw["train_data"] and raw["daily_aggregate"]
    test:  days 30–39 from raw["daily_aggregate"]

get_train_data():
    Builds one example per target day (days 0–29).
    Source of daily rates: raw["daily_aggregate"]
    Source of per-agent time series: raw["train_data"] (filtered day <= 29)
    Input:  {task_type, target_day, historical_rates, recent_trend,
              trend_direction, intervention_info, population_summary}
    GT:     {mask_rate: float, day: int}

get_test_data():
    Same schema, days 30–39.
"""
from __future__ import annotations

import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sword.tasks.base import SWORDTask
from sword.core.evaluator import TaskEvaluator
from sword.utils.llm import LLMClient
from sword.tasks.data_loading import load_data
from sword.tasks.evaluation_metrics import rmse, rmse_to_score, evaluate_mask_adoption


class MaskAdoptionEvaluator(TaskEvaluator):

    TASK_CONTEXT = (
        "Predict population mask-wearing rate for target_day. "
        "Respond ONLY: {\"predicted_mask_rate\": <float 0.0-1.0>}"
    )

    def evaluate(self, prediction: Any, ground_truth: Any) -> Dict[str, Any]:
        try:
            pred = float(
                prediction.get("predicted_mask_rate",
                prediction.get("mask_rate",
                prediction.get("rate",
                prediction.get("output", 0.5))))
                if isinstance(prediction, dict) else prediction
            )
            pred = max(0.0, min(1.0, pred))
        except (TypeError, ValueError):
            pred = 0.5

        gt    = float(ground_truth.get("mask_rate", 0.5)
                      if isinstance(ground_truth, dict) else ground_truth)
        error = abs(pred - gt)
        return {
            "score": round(rmse_to_score(error, max_rmse=0.2), 4),
            "feedback": (
                f"Predicted {pred:.3f}, actual {gt:.3f}, error {error:.3f}. "
            ),
            "metrics": {"predicted_rate": pred, "actual_rate": gt,
                        "absolute_error": round(error, 4)},
        }

    def get_task_context(self) -> str:
        return self.TASK_CONTEXT

    def format_input(self, raw_input: Any) -> Dict[str, Any]:
        return raw_input if isinstance(raw_input, dict) else {"input": raw_input}

    def extract_prediction(self, workflow_output: Dict[str, Any]) -> Any:
        for key in ("predicted_mask_rate", "mask_rate", "rate", "prediction", "output"):
            for agent_out in workflow_output.values():
                if isinstance(agent_out, dict) and key in agent_out:
                    return {"predicted_mask_rate": agent_out[key]}
        for agent_out in workflow_output.values():
            if isinstance(agent_out, dict):
                for v in agent_out.values():
                    try:
                        f = float(v)
                        if 0.0 <= f <= 1.0:
                            return {"predicted_mask_rate": f}
                    except (TypeError, ValueError):
                        pass
        return {"predicted_mask_rate": 0.5}

    def evaluate_full_test(self, output: Dict[int, float],
                            data_dir: Path) -> Dict[str, Any]:
        return evaluate_mask_adoption(output, data_dir)


class MaskAdoptionTask(SWORDTask):
    """
    Mask adoption task using the same flat raw dict as s6.py.

    get_train_data()
    ────────────────
    Ground truth source:
        raw["daily_aggregate"] rows where int(row["day"]) <= 29
        GT = {mask_rate: float(row["mask_rate"]), day: int}

    Historical context built from:
        raw["daily_aggregate"] — all prior day rates
        raw["train_data"]      — per-agent time series (days <= 29)
        raw["agent_attributes"]— population demographics
       

    get_test_data()
    ───────────────
    Same schema. GT from raw["daily_aggregate"] days 30–39.
    """

    @property
    def name(self) -> str:
        return "mask_adoption"

    @property
    def description(self) -> str:
        return "Predict daily mask-wearing rate for 1000 agents. Metric: RMSE."

    def __init__(self, llm_client: LLMClient, data_dir: str = "./data_fitting",
                 n_train: int = 30, n_test: int = 100, seed: int = 42):
        self.llm      = llm_client
        self.data_dir = Path(data_dir)
        self.n_train  = n_train
        self.n_test   = n_test
        self.seed     = seed
        self._raw:   Optional[Dict[str, Any]] = None
        self._train: Optional[Tuple]           = None
        self._test:  Optional[Tuple]           = None

    def _ensure_loaded(self):
        if self._raw is not None:
            return
        print(f"[MaskAdoption] Loading from {self.data_dir} ...")
        self._raw = load_data("mask_adoption", self.data_dir)

    def _build_daily_rates(self) -> Dict[int, float]:
        """
        Build {day: mask_rate} from raw["daily_aggregate"].
        Columns: day, mask_rate, info_rate, dataset
        dataset='train' → days 0-29; dataset='test' → days 30-39
        """
        rates: Dict[int, float] = {}
        for row in self._raw["daily_aggregate"]:
            try:
                day  = int(row["day"])
                rate = float(row["mask_rate"])
                rates[day] = rate
            except (KeyError, TypeError, ValueError):
                pass
        return rates

    def _build_train_rates_from_csv(self) -> Dict[int, float]:
        """
        Build per-day mask rate from train_data.csv (days 0-14, 100 agents/day).
        Used as input history for training examples.
        """
        from collections import defaultdict
        day_masks: Dict[int, list] = defaultdict(list)
        for row in self._raw["train_data"]:
            try:
                day  = int(float(row.get("day", -1)))
                wore = 1.0 if str(row.get("wearing_mask","")).lower() == "true" else 0.0
                day_masks[day].append(wore)
            except (ValueError, TypeError):
                pass
        return {d: round(statistics.fmean(v), 4) for d, v in day_masks.items() if v}

    def _build_population_summary(self) -> Dict[str, Any]:
        """
        Summarise raw["agent_attributes"] for use as static context in every example.
        Columns: agent_id, age_group, occupation, risk_perception
        """
        from collections import Counter
        attrs  = self._raw["agent_attributes"]
        age_c  = Counter(r.get("age_group",  "?") for r in attrs if isinstance(r, dict))
        occ_c  = Counter(r.get("occupation", "?") for r in attrs if isinstance(r, dict))
        risks  = []
        for r in attrs:
            if isinstance(r, dict):
                try:
                    risks.append(float(r.get("risk_perception", 0.5)))
                except (TypeError, ValueError):
                    pass
        # social_network keys are INT in s6.py — same here
        net     = self._raw["social_network"]
        degrees = [len(v.get("all", [])) for v in list(net.values())[:100]
                   if isinstance(v, dict)]
        return {
            "n_agents":               len(attrs),
            "age_distribution":       dict(age_c),
            "occupation_distribution":dict(occ_c),
            "mean_risk_perception":   round(statistics.fmean(risks), 3) if risks else 0.5,
            "avg_network_degree":     round(statistics.fmean(degrees), 1) if degrees else 0.0,
        }

    def _build_examples(self, days: List[int]) -> Tuple[List[Any], List[Any]]:
        """
        One example per target day.
        GT comes from raw["daily_aggregate"] — the population-level mask rate.
        Context uses raw["daily_aggregate"] for history and
        raw["calibrated_params"]["decision_weights"] as LLM hints.
        """
        daily_rates  = self._build_daily_rates()
        pop_summary  = self._build_population_summary()

        # raw["calibrated_params"] → top-level keys: decision_weights, layer_weights, ...
        cal      = self._raw.get("calibrated_params", {})

        inputs, gts = [], []
        for day in days:
            # last 10 days before target_day (sufficient signal, avoids huge prompts)
            history_start = max(0, day - 10)
            history = {str(d): daily_rates[d]
                       for d in range(history_start, day) if d in daily_rates}
            # last 5 days before target
            recent  = [daily_rates[d]
                       for d in range(max(0, day - 5), day)
                       if d in daily_rates]

            direction = "stable"
            if len(recent) >= 2:
                direction = ("rising"  if recent[-1] > recent[0] else
                             "falling" if recent[-1] < recent[0] else "stable")

            inp = {
                "task_type":       "mask_rate_prediction",
                "target_day":      day,
                "historical_rates": history,
                "recent_trend":     recent,
                "trend_direction":  direction,
                "intervention_info": {
                    "applied":      day >= 10,
                    "days_since":   max(0, day - 10) if day >= 10 else None,
                },
                "population_summary":     pop_summary,
            }
            gt = {
                # mask_rate from daily_aggregate_data.csv — this is the ground truth
                "mask_rate": daily_rates.get(day, 0.5),
                "day":       day,
            }
            inputs.append(inp)
            gts.append(gt)

        return inputs, gts

    def get_train_data(self) -> Tuple[List[Any], List[Any]]:
        """
        GT source: raw["daily_aggregate"] rows where dataset='train' (days 0-29).
        History source: train_data.csv covers days 0-14 explicitly.
        Returns up to n_train examples.
        """
        if self._train is None:
            self._ensure_loaded()
            # Use days from daily_aggregate with dataset='train' (days 0-29)
            train_agg_days = [
                int(r["day"]) for r in self._raw["daily_aggregate"]
                if r.get("dataset", "train") == "train"
            ]
            rng  = random.Random(self.seed)
            days = sorted(rng.sample(train_agg_days, min(self.n_train, len(train_agg_days))))
            self._train = self._build_examples(days)
        return self._train

    def get_test_data(self) -> Tuple[List[Any], List[Any]]:
        """
        GT source: raw["daily_aggregate"] rows where dataset='test' (days 30-39).
        These correspond to test_data.csv which has all 1000 agents.
        """
        if self._test is None:
            self._ensure_loaded()
            test_agg_days = [
                int(r["day"]) for r in self._raw["daily_aggregate"]
                if r.get("dataset", "train") != "train"
            ]
            rng  = random.Random(self.seed + 1)
            n    = min(self.n_test, len(test_agg_days))
            days = sorted(rng.sample(test_agg_days, n) if n < len(test_agg_days) else test_agg_days)
            self._test = self._build_examples(days)
        return self._test

    def get_evaluator(self) -> TaskEvaluator:
        return MaskAdoptionEvaluator()

    def get_raw_data(self) -> Dict[str, Any]:
        self._ensure_loaded()
        return self._raw

    def build_full_output_dict(self, workflow_output_list: List[Any],
                                test_inputs: List[Dict]) -> Dict[int, float]:
        evaluator = self.get_evaluator()
        result    = {}
        for inp, wf_out in zip(test_inputs, workflow_output_list):
            day  = inp.get("target_day", 0)
            pred = evaluator.extract_prediction(wf_out)
            try:
                rate = max(0.0, min(1.0, float(pred.get("predicted_mask_rate", 0.5))))
            except (TypeError, ValueError):
                rate = 0.5
            result[day] = rate
        return result
