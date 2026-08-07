#!/usr/bin/env python3
"""
Dynamic statistical analysis for SWORD experiment results.

Reads real per-run data from a results/ directory produced by main.py
(results/<task>/<method>/run_<N>/{run_config_job<id>.json,test_metrics_job<id>.json})
and computes the same mean ± std ablation table and paired significance tests
(t, p, Cohen's d) as experiments/results_presenter.py's print_stats_table() —
nothing here is hardcoded or approximated; every number comes from an
actual run.

Every filename is suffixed with "_job<id>" (see experiments/runner.py) so
that separate `sbatch` submissions writing into the same --output-dir never
collide. If a run_<N>/ folder was written to by more than one job (e.g. a
rerun), the most recently written test_metrics_job*.json in that folder wins.

Usage:
    python stat_test.py --results-dir ./results
    python stat_test.py --results-dir ./results --task mask_adoption
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sword.experiments.results_presenter import print_stats_table


def load_results_dir(results_dir: str, task_filter: str = None) -> Dict[str, List[Dict[str, Any]]]:
    """
    Scan results/<task>/<method>/run_*/ and rebuild the same
    {task: [result_dict, ...]} shape print_stats_table() expects.
    """
    all_dicts: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for task_dir in sorted(glob.glob(os.path.join(results_dir, "*"))):
        task = os.path.basename(task_dir)
        if not os.path.isdir(task_dir) or (task_filter and task != task_filter):
            continue

        for method_dir in sorted(glob.glob(os.path.join(task_dir, "*"))):
            method = os.path.basename(method_dir)
            if not os.path.isdir(method_dir):
                continue

            for run_dir in sorted(glob.glob(os.path.join(method_dir, "run_*"))):
                tm_candidates = glob.glob(os.path.join(run_dir, "test_metrics_job*.json"))
                if not tm_candidates:
                    continue
                # If this run_<N>/ folder was written by more than one job
                # (e.g. a rerun), take the most recently written one.
                tm_path = max(tm_candidates, key=os.path.getmtime)
                job_suffix = os.path.basename(tm_path)[len("test_metrics"):-len(".json")]
                cfg_path = os.path.join(run_dir, f"run_config{job_suffix}.json")

                with open(tm_path) as f:
                    tm = json.load(f)

                run_number = None
                if os.path.exists(cfg_path):
                    with open(cfg_path) as f:
                        run_number = json.load(f).get("run_number")
                if run_number is None:
                    # fall back to parsing "run_7" -> 7
                    try:
                        run_number = int(os.path.basename(run_dir).split("_")[-1])
                    except ValueError:
                        run_number = 0

                all_dicts[task].append({
                    "method":              method,
                    "run_number":          run_number,
                    "test_primary_metric": tm.get("test_primary_metric"),
                    "primary_metric_name": tm.get("primary_metric_name"),
                })

    return all_dicts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="./results",
                   help="Path to a results/ directory produced by main.py  (default: ./results)")
    p.add_argument("--task", default=None, choices=["agent_society", "mask_adoption"],
                   help="Restrict to one task  (default: all tasks found)")
    args = p.parse_args()

    if not os.path.isdir(args.results_dir):
        print(f"Error: '{args.results_dir}' not found. Run main.py first, or pass --results-dir.")
        sys.exit(1)

    all_dicts = load_results_dir(args.results_dir, args.task)
    if not all_dicts:
        print(f"No per-run data found under '{args.results_dir}'. "
              "Expected results/<task>/<method>/run_<N>/test_metrics.json.")
        sys.exit(1)

    print_stats_table(all_dicts)


if __name__ == "__main__":
    main()
