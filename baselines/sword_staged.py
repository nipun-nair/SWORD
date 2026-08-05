"""
SWORD-Staged Baseline
=====================
A two-phase staged optimizer on the same total iteration budget as SWORD: Freeze prompt, then freeze best workflow and unfreeze prompt
This is the critical comparison for the joint-optimization analysis:
if SWORD-Staged (topology found with generic prompts, then prompts refined)
is worse than SWORD interleaved, it proves topology-prompt coupling is real
and staged approaches are structurally inadequate for this setting.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from sword.core.sword import SWORD, SWORDConfig
from sword.core.topology import WorkflowTopology
from sword.core.agents import AgentFactory
from sword.core.evaluator import TaskEvaluator
from sword.core.prompt_optimizer import PromptOptimizer
from sword.utils.llm import LLMClient
from sword.baselines.no_prompt_opt import NoPromptOptBaseline


class SWORDStagedBaseline:
    """
    Two-phase staged optimizer.

    Parameters
    ----------
    total_iterations : int
        Same budget as SWORD (e.g. 5). Split by topo_fraction.
    topo_fraction : float
        Fraction of total_iterations used for topology search.
        Default 0.6 → 3 topo iters + 2 prompt iters for total=5.
    population_size, elite_size : int
        Topology search hyperparams, matching SWORD defaults.
    """

    def __init__(
        self,
        llm: LLMClient,
        total_iterations: int = 5,
        topo_fraction: float  = 0.6,
        population_size: int  = 4,
        elite_size: int       = 2,
        random_seed: int      = 42,
        verbose: bool         = True,
    ):
        self.llm              = llm
        self.total_iterations = total_iterations
        self.topo_fraction    = topo_fraction
        self.population_size  = population_size
        self.elite_size       = elite_size
        self.random_seed      = random_seed
        self.verbose          = verbose
        if self.random_seed is not None:
            random.seed(self.random_seed)
        # Pass the same seed through explicitly — SWORD's own __init__ also
        # seeds the global `random` module (defaulting to 42), which would
        # otherwise silently override the seed set above on every rep.
        self._sword = SWORD(self.llm, config=SWORDConfig(random_seed=self.random_seed))
        self.topo_iterations   = max(1, math.ceil(total_iterations * topo_fraction))
        self.prompt_iterations = max(1, total_iterations - self.topo_iterations)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[SWORD-Staged] {msg}")

    def optimize(
        self,
        evaluator:    TaskEvaluator,
        train_inputs: List[Any],
        train_gts:    List[Any],
    ) -> Tuple[WorkflowTopology, Dict[str, str], Dict[str, Any]]:
        """
        Run staged optimization.
        Returns (best_topology, best_prompts, history_dict) matching SWORD's
        return signature so runner.py can treat it identically.
        """
        self._log(f"Budget: {self.total_iterations} total = "
                  f"{self.topo_iterations} topo + {self.prompt_iterations} prompt")

        # ── PHASE 1: topology search, no prompt optimization ──────────────────
        self._log("=== PHASE 1: Topology Search (prompts frozen at initialization) ===")
        topo_baseline = NoPromptOptBaseline(
            self.llm,
            n_iterations=self.topo_iterations,
            population_size=self.population_size,
            elite_size=self.elite_size,
        )
        best_topo_phase1, topo_history = topo_baseline.optimize(
            evaluator, train_inputs, train_gts
        )

        phase1_score = topo_history["best_score"]
        phase1_agents = list(best_topo_phase1.agents.keys())
        self._log(f"Phase 1 complete. Best topology: {phase1_agents}  score={phase1_score:.4f}")
        self._log(f"  *** Topology FROZEN here. Prompts will be optimized on this structure. ***")

        # Snapshot of prompts at the END of phase 1 (before any prompt optimization)
        prompts_after_phase1 = {
            name: agent.config.system_prompt
            for name, agent in best_topo_phase1.agents.items()
        }

        # ── PHASE 2: prompt optimization on frozen topology ───────────────────
        self._log("=== PHASE 2: Prompt Optimization (topology frozen) ===")
        prompt_optimizer = PromptOptimizer(self.llm)

        frozen_topo   = best_topo_phase1.clone()
        current_score = phase1_score
        prompt_history: List[Dict[str, Any]] = []
        for p_iter in range(self.prompt_iterations):
            self._log(f"  Prompt iteration {p_iter+1}/{self.prompt_iterations}")

            # Evaluate frozen topology to get trace for gradient computation
            
            score, trace = self._sword._evaluate_topology(frozen_topo, evaluator, train_inputs, train_gts)
            self._log(f"  Score before prompt update: {score:.4f}")
            new_prompts = prompt_optimizer.optimize_all(topology=frozen_topo, task_context=evaluator.get_task_context(),execution_trace=trace,evaluation_score=score,evaluation_feedback=trace.get("feedback", ""))
            for agent_name, new_prompt in new_prompts.items():
                if agent_name in frozen_topo.agents:
                    frozen_topo.agents[agent_name].update_prompt(new_prompt)

            # Re-evaluate after prompt updates
            new_score, _ = self._sword._evaluate_topology(frozen_topo, evaluator, train_inputs, train_gts)
            self._log(f"  Score after prompt update:  {new_score:.4f}  "
                      f"({'▲' if new_score > current_score else '▼'}"
                      f" {abs(new_score - current_score):.4f})")

            if new_score > current_score:
                current_score = new_score

            prompt_history.append({
                "phase":         "prompt",
                "prompt_iter":   p_iter,
                "score_before":  score,
                "score_after":   new_score,
                "topology":      phase1_agents,   # frozen — same every row
                "prompts": {
                    name: agent.config.system_prompt
                    for name, agent in frozen_topo.agents.items()
                },
            })

        final_prompts = {
            name: agent.config.system_prompt
            for name, agent in frozen_topo.agents.items()
        }
        final_score = current_score

        self._log(f"Phase 2 complete. Final score={final_score:.4f}")
        self._log(f"Phase 1→2 improvement: {phase1_score:.4f} → {final_score:.4f} "
                  f"(+{final_score - phase1_score:.4f})")

        # ── combined history (matches SWORD's format) ─────────────────────────
        combined_history = {
            "best_score":        final_score,
            "topo_iterations":   self.topo_iterations,
            "prompt_iterations": self.prompt_iterations,

            # Phase 1 per-iteration records (from NoPromptOptBaseline)
            "phase1_history":    topo_history.get("history", []),

            # Phase 2 per-iteration records
            "phase2_history":    prompt_history,

            # The key analysis data point:
            # topology found with generic prompts vs final prompts
            "frozen_topology":           phase1_agents,
            "prompts_before_phase2":     prompts_after_phase1,
            "prompts_after_phase2":      final_prompts,
            "score_end_phase1":          phase1_score,
            "score_end_phase2":          final_score,

            # history list (top-level) for compatibility with ExperimentResult
            "history": [
                *topo_history.get("history", []),
                *prompt_history,
            ],
        }

        return frozen_topo, final_prompts, combined_history

    
