"""
SWORD Experiment Runner

Runs the selected method(s) on a task and reports real task-specific metrics.
The <output_dir>/<task>/<method>/run_<N>/ folder layout never changes between
runs, so that separate `sbatch` submissions writing to the same --output-dir
don't collide, every filename inside is suffixed with "_job<job_id>" (the
SLURM job ID, or a timestamp when run outside SLURM) — see
_write_results_readme() below, or <output_dir>/README.md after a run, for
the exact schema.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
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
    print_stats_table,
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
    rep:                  int  = 0    # 0-indexed repeat number within this method/task
    seed:                 Optional[int] = None  # random seed, where the method supports one


# CLI-friendly name -> exact method name used everywhere else
METHOD_ALIASES = {
    "sword":          "SWORD",
    "sword_staged":   "SWORD-Staged",
    "prompt_only":    "Prompt-Only",
    "topology_only":  "Topology-Only",
}


# ─── runner ───────────────────────────────────────────────────────────────────

class SWORDExperimentRunner:
    """Runs all methods on all tasks, emitting tables, plots, and CSVs."""

    def __init__(self, llm_client: LLMClient, output_dir: str = "./results",
                 job_id: Optional[str] = None):
        self.llm        = llm_client
        self.output_dir = output_dir
        # SLURM_JOB_ID is auto-set by sbatch and inherited by this process;
        # fall back to a timestamp so filenames still stay unique when run
        # directly (no SLURM), rather than colliding on a fixed default.
        self.job_id = job_id or os.environ.get("SLURM_JOB_ID") or datetime.now().strftime("%Y%m%d%H%M%S")
        os.makedirs(output_dir, exist_ok=True)
        self.results: List[ExperimentResult] = []
        self._write_results_readme()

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
            seed  = 42 + rep + rep_offset
            sword = SWORD(self.llm, config=SWORDConfig(
                max_total_iterations=sword_iterations,
                topology_population_size=4,
                topology_elite_size=2,
                prompt_opt_frequency=1,
                early_stop_patience=8,
                random_seed=seed,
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
                rep=rep + rep_offset, seed=seed,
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
                metadata={"elapsed_s": elapsed},
                rep=rep + rep_offset, seed=None,  # PromptOnlyBaseline does not seed its randomness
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
                metadata={"elapsed_s": elapsed},
                rep=rep + rep_offset, seed=None,  # NoPromptOptBaseline does not seed its randomness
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
            t0    = time.time()
            seed  = 42 + rep + rep_offset
            baseline = SWORDStagedBaseline(
                self.llm,
                total_iterations=sword_iterations,
                topo_fraction=0.6,          # 60% budget on topology, 40% on prompts
                population_size=4,
                elite_size=2,
                random_seed=seed,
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
                rep=rep + rep_offset, seed=seed,
            ))
        return results

    def _detect_rep_offset(self, task_name: str, methods: List[str]) -> int:
        """
        Find the highest existing run_<N> folder across the given methods for
        this task, so a fresh submission continues the numbering (run_5, run_6,
        ...) instead of overwriting run_1 onward. Returns 0 if none exist yet.
        """
        import re
        max_run = 0
        for method in methods:
            method_dir = os.path.join(self.output_dir, task_name, method)
            if not os.path.isdir(method_dir):
                continue
            for entry in os.listdir(method_dir):
                m = re.fullmatch(r"run_(\d+)", entry)
                if m:
                    max_run = max(max_run, int(m.group(1)))
        return max_run

    def run_task_experiments(
        self,
        task: SWORDTask,
        n_repeats: int = 1,
        sword_iterations: int = 15,
        methods: Optional[List[str]] = None,
    ) -> Dict[str, List[ExperimentResult]]:
        """
        Run the selected method(s) on one task IN PARALLEL using ThreadPoolExecutor.

        Args:
            methods: Which methods to run, as any mix of CLI-style names
                ("sword", "sword_staged", "prompt_only", "topology_only") or
                exact display names ("SWORD", "SWORD-Staged", ...).
                None (default) runs all four.
        """
        train_inputs, train_gts = task.get_train_data()
        test_inputs,  test_gts  = task.get_test_data()
        evaluator               = task.get_evaluator()

        # ── resolve which methods actually run ────────────────────────────────
        all_runners = {
            "SWORD":         self._run_sword,
            "SWORD-Staged":  self._run_sword_staged,
            "Prompt-Only":   self._run_prompt_only,
            "Topology-Only": self._run_topo_only,
        }
        if methods is None:
            selected = list(all_runners.keys())
        else:
            selected = []
            for m in methods:
                name = METHOD_ALIASES.get(m.lower().replace("-", "_"), m)
                if name not in all_runners:
                    raise ValueError(
                        f"Unknown method '{m}'. Choose from: "
                        f"{list(METHOD_ALIASES.keys())} or {list(all_runners.keys())}"
                    )
                selected.append(name)

        print(f"\n{'='*70}")
        print(f"  TASK: {task.name.upper()}")
        print(f"  {task.description}")
        print(f"  Running {len(selected)} method(s) IN PARALLEL: {', '.join(selected)}")
        print(f"{'='*70}")

        # Continue numbering from any existing run_<N> folders (across a prior
        # sbatch submission) instead of restarting at run_1 and colliding.
        rep_offset = self._detect_rep_offset(task.name, selected)
        if rep_offset:
            print(f"  Continuing from existing run_1..run_{rep_offset} — "
                  f"new runs will be run_{rep_offset + 1}..run_{rep_offset + n_repeats}")

        # Common args passed to every method runner
        common = dict(
            task=task, evaluator=evaluator,
            train_inputs=train_inputs, train_gts=train_gts,
            test_inputs=test_inputs,   test_gts=test_gts,
            n_repeats=n_repeats, sword_iterations=sword_iterations,
            rep_offset=rep_offset,
        )

        from concurrent.futures import ThreadPoolExecutor, as_completed as _ac

        method_runners = {name: (lambda fn=all_runners[name]: fn(**common)) for name in selected}
        task_results: List[ExperimentResult] = []
        with ThreadPoolExecutor(max_workers=len(method_runners)) as pool:
            futs = {pool.submit(fn): name for name, fn in method_runners.items()}
            for fut in _ac(futs):
                name = futs[fut]
                try:
                    results = fut.result()
                    task_results.extend(results)
                    print(f"  ✓ {name} finished ({len(results)} run(s))")
                except Exception as exc:
                    print(f"  ✗ {name} failed: {exc}")

        # ── per-run artifacts: results/<task>/<method>/run_<N>/ ────────────────
        run_meta = {
            "model":              getattr(self.llm.config, "model", None),
            "n_train_requested":  getattr(task, "n_train", None),
            "n_train_actual":     len(train_inputs),
            "n_test_requested":   getattr(task, "n_test", None),
            "n_test_actual":      len(test_inputs),
            "iterations_requested": sword_iterations,
            "timestamp":          datetime.now().isoformat(timespec="seconds"),
        }
        for r in task_results:
            self._save_run_artifacts(task.name, r, run_meta)

        # ── per-task output ────────────────────────────────────────────────────
        result_dicts = [self._to_dict(r) for r in task_results]
        print_comparison_table(result_dicts, task.name)
        try:
            plot_results(result_dicts, task.name, self.output_dir,
                         filename_suffix=f"_job{self.job_id}")
        except Exception as exc:
            print(f"  [Plot skipped: {exc}]")

        self.results.extend(task_results)
        return {task.name: task_results}

    # ── per-run artifact writer ──────────────────────────────────────────────

    def _save_run_artifacts(
        self, task_name: str, r: ExperimentResult, run_meta: Dict[str, Any]
    ) -> None:
        """
        Write one run's full record to results/<task>/<method>/run_<N>/. Every
        filename is suffixed with "_job<job_id>" so that two `sbatch`
        submissions writing into the same run_<N> folder never overwrite
        each other's files:
          run_config_job<id>.json   — what was run (model, task, method, seed, n_train/test, timestamp)
          history_job<id>.json      — per-iteration training record, with a normalised
                                       "train_score" key regardless of which method produced it
          test_metrics_job<id>.json — final test-set metrics (real primary metric + proxy)
          topology_job<id>.json     — final agent/role/edge structure, if this method has one
          prompts_job<id>.json      — final per-agent system prompts, if this method has one
        """
        run_dir = os.path.join(self.output_dir, task_name, r.method, f"run_{r.rep + 1}")
        os.makedirs(run_dir, exist_ok=True)
        suffix = f"_job{self.job_id}"

        config = {
            "task":         task_name,
            "method":       r.method,
            "run_number":   r.rep + 1,
            "job_id":       self.job_id,
            "seed":         r.seed,
            "elapsed_s":    r.metadata.get("elapsed_s"),
            **run_meta,
        }
        with open(os.path.join(run_dir, f"run_config{suffix}.json"), "w") as f:
            json.dump(config, f, indent=2)

        history = []
        for h in r.history:
            entry = dict(h)
            entry["train_score"] = h.get(
                "train_score", h.get("best_score", h.get("score", h.get("score_after")))
            )
            history.append(entry)
        with open(os.path.join(run_dir, f"history{suffix}.json"), "w") as f:
            json.dump(history, f, indent=2)

        test_metrics = {
            "primary_metric_name":     r.primary_metric_name,
            "test_primary_metric":     r.test_primary_metric,
            "secondary_metrics":       r.secondary_metrics,
            "test_score_proxy":        r.test_score,
            "test_scores_per_example": r.test_scores,
        }
        with open(os.path.join(run_dir, f"test_metrics{suffix}.json"), "w") as f:
            json.dump(test_metrics, f, indent=2)

        if "topology" in r.metadata:
            with open(os.path.join(run_dir, f"topology{suffix}.json"), "w") as f:
                json.dump(r.metadata["topology"], f, indent=2)
        if "prompts" in r.metadata:
            with open(os.path.join(run_dir, f"prompts{suffix}.json"), "w") as f:
                json.dump(r.metadata["prompts"], f, indent=2)

    def _write_results_readme(self) -> None:
        """Document the output layout once, up front, in the output directory."""
        path = os.path.join(self.output_dir, "README.md")
        content = f"""# SWORD results — output layout

Every filename below is suffixed with "_job<job_id>" (the SLURM job ID this
run was submitted under, or a timestamp when run outside SLURM) so that
separate `sbatch` submissions writing into the same --output-dir never
overwrite each other's files. The folder layout itself never changes.

Each run (one method, one repeat) writes its own folder:

    <task>/<method>/run_<N>/
        run_config_job<id>.json    - what was run: task, method, run_number,
                              job_id, seed (null if this method doesn't seed
                              its randomness), model, n_train/n_test
                              (requested vs. actual), iterations_requested,
                              elapsed_s, timestamp
        history_job<id>.json       - one entry per optimisation iteration, with a
                              normalised "train_score" key alongside whatever
                              raw fields that method records
        test_metrics_job<id>.json  - final test-set evaluation: primary_metric_name,
                              test_primary_metric (the real MAE/RMSE/etc.),
                              secondary_metrics, and the proxy test score
        topology_job<id>.json      - final agent/role/edge structure (SWORD, SWORD-Staged,
                              Topology-Only only — Prompt-Only has a fixed topology)
        prompts_job<id>.json       - final per-agent system prompts (SWORD, SWORD-Staged only)

<task> is "agent_society" or "mask_adoption".
<method> is "SWORD", "SWORD-Staged", "Prompt-Only", or "Topology-Only".
run_<N> is 1-indexed (run_1, run_2, ... up to --n-repeats).

Combined, cross-run files (written by save_results(), after all tasks complete
in this job — also suffixed with "_job<id>"):
    results_job<id>.json         - every run's full ExperimentResult, flat list
    report_job<id>.txt            - human-readable per-task/per-method summary
    results_summary_job<id>.csv   - one row per run, includes run_number/seed columns
    stats_summary_job<id>.txt     - mean ± std per method per task (paper-style ablation
                             table) plus paired t-test/Cohen's d of every method
                             vs SWORD — computed from the real per-run results,
                             not an approximation
    <task>_results_job<id>.png    - optimisation curves + final-metric bar chart
    all_tasks_summary_job<id>.png - cross-task comparison bar chart

This job's ID: {self.job_id}
"""
        with open(path, "w") as f:
            f.write(content)

    # ── reporting ─────────────────────────────────────────────────────────────

    def _to_dict(self, r: ExperimentResult) -> Dict[str, Any]:
        return {
            "method":              r.method,
            "task":                r.task,
            "run_number":          r.rep + 1,
            "seed":                r.seed,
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
        suffix = f"_job{self.job_id}"
        path = path or os.path.join(self.output_dir, f"results{suffix}.json")
        data = [self._to_dict(r) for r in self.results]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        report_path = os.path.join(self.output_dir, f"report{suffix}.txt")
        with open(report_path, "w") as f:
            f.write(self.generate_report())

        all_dicts: Dict[str, List[Dict]] = {}
        for r in self.results:
            all_dicts.setdefault(r.task, []).append(self._to_dict(r))

        try:
            plot_all_tasks_summary(all_dicts, self.output_dir, filename_suffix=suffix)
        except Exception as exc:
            print(f"  [Summary plot skipped: {exc}]")
        csv_path = os.path.join(self.output_dir, f"results_summary{suffix}.csv")
        try:
            export_csv(all_dicts, csv_path)
        except Exception as exc:
            print(f"  [CSV export skipped: {exc}]")

        stats_path = os.path.join(self.output_dir, f"stats_summary{suffix}.txt")
        try:
            stats_text = print_stats_table(all_dicts)
            with open(stats_path, "w") as f:
                f.write(stats_text)
        except Exception as exc:
            print(f"  [Stats summary skipped: {exc}]")

        print(f"\nResults  → {path}")
        print(f"Report   → {report_path}")
        print(f"Stats    → {stats_path}")
