"""
SWORD Experiment Runner

Runs all four methods on every task and reports real task-specific metrics.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from sword.core.sword import SWORD, SWORDConfig
from sword.core.topology import WorkflowTopology
from sword.core.agents import AgentFactory
from sword.core.evaluator import TaskEvaluator
from sword.tasks.base import SWORDTask
from sword.utils.llm import LLMClient

# Baselines imported at the top — if these fail the user will see a clear error
from sword.baselines.prompt_only import PromptOnlyBaseline
from sword.baselines.no_prompt_opt import NoPromptOptBaseline
from sword.baselines.sword_staged  import SWORDStagedBaseline
from sword.experiments.results_presenter import (
    print_comparison_table,
    plot_results,
    plot_all_tasks_summary,
    export_csv,
)


# ─── result dataclass ─────────────────────────────────────────────────────────

@dataclass
class ExperimentResult:
    method:               str
    task:                 str
    train_score:          float
    test_score:           float           # normalised [0,1] proxy
    test_scores:          List[float]
    test_primary_metric:  float = 0.0    # real metric (MAE / RMSE / DARD)
    primary_metric_name:  str  = "Score"
    secondary_metrics:    Dict[str, Any]      = field(default_factory=dict)
    history:              List[Dict[str, Any]] = field(default_factory=list)
    metadata:             Dict[str, Any]      = field(default_factory=dict)


# ─── runner ───────────────────────────────────────────────────────────────────

class SWORDExperimentRunner:
    """Runs all methods on all tasks, emitting tables, plots, and CSVs."""

    def __init__(self, llm_client: LLMClient, output_dir: str = "./results"):
        self.llm        = llm_client
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results: List[ExperimentResult] = []

    # ── evaluation helpers ────────────────────────────────────────────────────

    def _run_topo_on_examples(
        self,
        topology: WorkflowTopology,
        evaluator: TaskEvaluator,
        inputs: List[Any],
        gts: List[Any],
        max_workers: int = 4,
    ) -> Tuple[float, List[float]]:
        """Execute topology on every example in parallel; return (avg, per_example_scores)."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n        = len(inputs)
        scores   = [0.0] * n
        ctx      = evaluator.get_task_context()

        def _run(idx: int, inp: Any, gt: Any) -> Tuple[int, float]:
            try:
                output = topology.execute(evaluator.format_input(inp), ctx)
                pred   = evaluator.extract_prediction(output)
                return idx, float(evaluator.evaluate(pred, gt)["score"])
            except Exception:
                return idx, 0.0

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_run, i, inp, gt): i
                       for i, (inp, gt) in enumerate(zip(inputs, gts))}
            for future in as_completed(futures):
                idx, score = future.result()
                scores[idx] = score

        avg = sum(scores) / len(scores) if scores else 0.0
        return avg, scores

    def _real_metric_eval(
        self,
        topology: WorkflowTopology,
        task: SWORDTask,
        test_inputs: List[Any],
        test_gts: List[Any],
    ) -> Tuple[float, str, Dict[str, Any]]:
        """
        Execute topology on all test inputs then compute the task's real metric.
        Falls back to proxy score for generic tasks that don't implement real metrics.
        """
        evaluator  = task.get_evaluator()
        wf_outputs = []
        for inp in test_inputs:
            try:
                ctx    = evaluator.get_task_context()
                t_inp  = evaluator.format_input(inp)
                output = topology.execute(t_inp, ctx)
                wf_outputs.append(output)
            except Exception:
                wf_outputs.append({})

        task_name = task.name

        # Tasks with real metrics expose build_full_output_dict + evaluate_full_test
        if hasattr(task, "build_full_output_dict") and hasattr(evaluator, "evaluate_full_test"):
            output_dict = task.build_full_output_dict(wf_outputs, test_inputs)

            if task_name == "agent_society":
                m = evaluator.evaluate_full_test(output_dict, task.get_raw_data())
                sec = {
                    "mae_amazon":    m.get("mae_per_platform", {}).get("amazon",    99.0),
                    "mae_goodreads": m.get("mae_per_platform", {}).get("goodreads", 99.0),
                    "mae_yelp":      m.get("mae_per_platform", {}).get("yelp",      99.0),
                }
                return m.get("primary_metric", 99.0), m.get("primary_metric_name", "MAE"), sec

            if task_name == "mask_adoption":
                m = evaluator.evaluate_full_test(output_dict, task.data_dir)
                sec = {"n_days_evaluated": m.get("n_days_evaluated", 0)}
                return m.get("primary_metric", 99.0), m.get("primary_metric_name", "RMSE"), sec

        # Generic fallback: proxy score IS the primary metric
        avg, _ = self._run_topo_on_examples(topology, evaluator, test_inputs, test_gts)
        return avg, "Score", {}



    # ── per-method runners (each returns a list of ExperimentResult) ──────────

    def _run_sword(self, task, evaluator, train_inputs, train_gts,
                   test_inputs, test_gts, n_repeats, sword_iterations, rep_offset=0):
        results = []
        for rep in range(n_repeats):
            t0    = time.time()
            sword = SWORD(self.llm, config=SWORDConfig(
                max_total_iterations=sword_iterations,
                topology_population_size=4,
                topology_elite_size=2,
                prompt_opt_frequency=1,
                early_stop_patience=8,
                random_seed=42 + rep + rep_offset,
                verbose=True,
            ))
            best_topo, best_prompts, opt_history = sword.optimize(
                evaluator, train_inputs, train_gts
            )
            test_score, test_scores = self._run_topo_on_examples(
                best_topo, evaluator, test_inputs, test_gts
            )
            primary, pname, secondary = self._real_metric_eval(
                best_topo, task, test_inputs, test_gts
            )
            elapsed = time.time() - t0
            print(f"  [SWORD rep {rep+1}] train={opt_history['best_score']:.4f}  "
                  f"test_proxy={test_score:.4f}  {pname}={primary:.4f}  ({elapsed:.0f}s)")
            results.append(ExperimentResult(
                method="SWORD", task=task.name,
                train_score=opt_history["best_score"],
                test_score=test_score, test_scores=test_scores,
                test_primary_metric=primary, primary_metric_name=pname,
                secondary_metrics=secondary,
                history=opt_history["history"],
                metadata={"topology": best_topo.to_dict(),
                           "prompts": best_prompts, "elapsed_s": elapsed},
            ))
        return results

    def _run_prompt_only(self, task, evaluator, train_inputs, train_gts,
                         test_inputs, test_gts, n_repeats, sword_iterations, rep_offset=0):
        results = []
        for rep in range(n_repeats):
            t0      = time.time()
            factory = AgentFactory(self.llm)
            init_topo = WorkflowTopology()
            a1 = factory.create("analyzer",  "analyzer")
            a2 = factory.create("generator", "generator")
            init_topo.add_agent(a1, is_entry=True)
            init_topo.add_agent(a2, is_exit=True)
            init_topo.add_edge("analyzer", "generator")
            baseline = PromptOnlyBaseline(self.llm, init_topo, n_iterations=sword_iterations)
            _, _, opt_history = baseline.optimize(evaluator, train_inputs, train_gts)
            test_score, test_scores = self._run_topo_on_examples(
                baseline.topology, evaluator, test_inputs, test_gts
            )
            primary, pname, secondary = self._real_metric_eval(
                baseline.topology, task, test_inputs, test_gts
            )
            elapsed = time.time() - t0
            print(f"  [Prompt-Only rep {rep+1}] train={opt_history['best_score']:.4f}  "
                  f"test_proxy={test_score:.4f}  {pname}={primary:.4f}  ({elapsed:.0f}s)")
            results.append(ExperimentResult(
                method="Prompt-Only", task=task.name,
                train_score=opt_history["best_score"],
                test_score=test_score, test_scores=test_scores,
                test_primary_metric=primary, primary_metric_name=pname,
                secondary_metrics=secondary, history=opt_history["history"],
            ))
        return results

    def _run_topo_only(self, task, evaluator, train_inputs, train_gts,
                       test_inputs, test_gts, n_repeats, sword_iterations, rep_offset=0):
        results = []
        for rep in range(n_repeats):
            t0       = time.time()
            baseline = NoPromptOptBaseline(
                self.llm, n_iterations=sword_iterations, population_size=4, elite_size=2
            )
            best_topo, opt_history = baseline.optimize(evaluator, train_inputs, train_gts)
            test_score, test_scores = self._run_topo_on_examples(
                best_topo, evaluator, test_inputs, test_gts
            )
            primary, pname, secondary = self._real_metric_eval(
                best_topo, task, test_inputs, test_gts
            )
            elapsed = time.time() - t0
            print(f"  [Topo-Only rep {rep+1}] train={opt_history['best_score']:.4f}  "
                  f"test_proxy={test_score:.4f}  {pname}={primary:.4f}  ({elapsed:.0f}s)")
            results.append(ExperimentResult(
                method="Topology-Only", task=task.name,
                train_score=opt_history["best_score"],
                test_score=test_score, test_scores=test_scores,
                test_primary_metric=primary, primary_metric_name=pname,
                secondary_metrics=secondary, history=opt_history["history"],
            ))
        return results

    def _run_sword_staged(self, task, evaluator, train_inputs, train_gts,
                          test_inputs, test_gts, n_repeats, sword_iterations, rep_offset=0):
        """
        Staged baseline: topology search for first half of budget,
        prompt optimization on frozen best topology for second half.
        Directly comparable to SWORD interleaved on same total budget.
        """
        results = []
        for rep in range(n_repeats):
            t0       = time.time()
            baseline = SWORDStagedBaseline(
                self.llm,
                total_iterations=sword_iterations,
                topo_fraction=0.6,          # 60% budget on topology, 40% on prompts
                population_size=4,
                elite_size=2,
                random_seed=42 + rep + rep_offset,
                verbose=True,
            )
            best_topo, best_prompts, opt_history = baseline.optimize(
                evaluator, train_inputs, train_gts
            )
            test_score, test_scores = self._run_topo_on_examples(
                best_topo, evaluator, test_inputs, test_gts
            )
            primary, pname, secondary = self._real_metric_eval(
                best_topo, task, test_inputs, test_gts
            )
            elapsed = time.time() - t0
            print(f"  [SWORD-Staged rep {rep+1}] train={opt_history['best_score']:.4f}  "
                  f"test_proxy={test_score:.4f}  {pname}={primary:.4f}  ({elapsed:.0f}s)")
            results.append(ExperimentResult(
                method="SWORD-Staged", task=task.name,
                train_score=opt_history["best_score"],
                test_score=test_score, test_scores=test_scores,
                test_primary_metric=primary, primary_metric_name=pname,
                secondary_metrics=secondary,
                history=opt_history["history"],
                metadata={
                    "topology":        best_topo.to_dict(),
                    "prompts":         best_prompts,
                    "elapsed_s":       elapsed,
                    "topo_iterations": opt_history.get("topo_iterations"),
                    "prompt_iterations": opt_history.get("prompt_iterations"),
                },
            ))
        return results

    def run_task_experiments(
        self,
        task: SWORDTask,
        n_repeats: int = 1,
        sword_iterations: int = 15,
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Run all four methods on one task IN PARALLEL using ThreadPoolExecutor.
        SWORD, SWORD-Staged, Prompt-Only, and Topology-Only all fire at once.
        """
        train_inputs, train_gts = task.get_train_data()
        test_inputs,  test_gts  = task.get_test_data()
        evaluator               = task.get_evaluator()

        print(f"\n{'='*70}")
        print(f"  TASK: {task.name.upper()}")
        print(f"  {task.description}")
        print(f"  Running all 4 methods IN PARALLEL")
        print(f"{'='*70}")

        # Common args passed to every method runner
        common = dict(
            task=task, evaluator=evaluator,
            train_inputs=train_inputs, train_gts=train_gts,
            test_inputs=test_inputs,   test_gts=test_gts,
            n_repeats=n_repeats, sword_iterations=sword_iterations,
        )

        from concurrent.futures import ThreadPoolExecutor, as_completed as _ac

        # All 4 methods fire simultaneously
        method_runners = {
            "SWORD":         lambda: self._run_sword(**common),
            "SWORD-Staged":  lambda: self._run_sword_staged(**common),
            "Prompt-Only":   lambda: self._run_prompt_only(**common),
            "Topology-Only": lambda: self._run_topo_only(**common),
        }
        task_results: List[ExperimentResult] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(fn): name for name, fn in method_runners.items()}
            for fut in _ac(futs):
                name = futs[fut]
                try:
                    results = fut.result()
                    task_results.extend(results)
                    print(f"  ✓ {name} finished ({len(results)} run(s))")
                except Exception as exc:
                    print(f"  ✗ {name} failed: {exc}")

        # ── per-task output ────────────────────────────────────────────────────
        result_dicts = [self._to_dict(r) for r in task_results]
        print_comparison_table(result_dicts, task.name)
        try:
            plot_results(result_dicts, task.name, self.output_dir)
        except Exception as exc:
            print(f"  [Plot skipped: {exc}]")

        self.results.extend(task_results)
        return {task.name: task_results}

    # ── reporting ─────────────────────────────────────────────────────────────

    def _to_dict(self, r: ExperimentResult) -> Dict[str, Any]:
        return {
            "method":              r.method,
            "task":                r.task,
            "train_score":         r.train_score,
            "test_score":          r.test_score,
            "test_scores":         r.test_scores,
            "test_primary_metric": r.test_primary_metric,
            "primary_metric_name": r.primary_metric_name,
            "secondary_metrics":   r.secondary_metrics,
            "history":             r.history,
            "metadata":            r.metadata,
        }

    def generate_report(self) -> str:
        lines = ["=" * 80, "SWORD EXPERIMENT REPORT", "=" * 80]
        by_task: Dict[str, List[ExperimentResult]] = {}
        for r in self.results:
            by_task.setdefault(r.task, []).append(r)

        for task_name, task_results in by_task.items():
            lines += [f"\n{'='*60}", f"Task: {task_name}", f"{'='*60}"]
            by_method: Dict[str, List[ExperimentResult]] = {}
            for r in task_results:
                by_method.setdefault(r.method, []).append(r)
            for method, mrs in by_method.items():
                avg_train = sum(r.train_score for r in mrs) / len(mrs)
                avg_pm    = sum(r.test_primary_metric for r in mrs) / len(mrs)
                pname     = mrs[0].primary_metric_name
                lines.append(
                    f"\n  {method:<20}  train_proxy={avg_train:.4f}  {pname}={avg_pm:.4f}"
                )
        lines += ["", "=" * 80, "END OF REPORT", "=" * 80]
        return "\n".join(lines)

    def save_results(self, path: Optional[str] = None) -> None:
        path = path or os.path.join(self.output_dir, "results.json")
        data = [self._to_dict(r) for r in self.results]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        with open(os.path.join(self.output_dir, "report.txt"), "w") as f:
            f.write(self.generate_report())

        all_dicts: Dict[str, List[Dict]] = {}
        for r in self.results:
            all_dicts.setdefault(r.task, []).append(self._to_dict(r))

        try:
            plot_all_tasks_summary(all_dicts, self.output_dir)
        except Exception as exc:
            print(f"  [Summary plot skipped: {exc}]")
        try:
            export_csv(all_dicts, os.path.join(self.output_dir, "results_summary.csv"))
        except Exception as exc:
            print(f"  [CSV export skipped: {exc}]")

        print(f"\nResults  → {path}")
        print(f"Report   → {os.path.join(self.output_dir, 'report.txt')}")
