"""
SWORD: Self-Optimizing Workflow Discovery

Main optimization loop that jointly searches over:
1. Multi-agent workflow topology (DAG structure)
2. Agent system prompts (via textual gradients)

Driven by task-specific evaluation gradients in a single online loop.
"""
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
import copy
import json
import time
import random

from sword.core.agents import GeneralAgent, AgentFactory
from sword.core.topology import WorkflowTopology, TopologyConfig
from sword.core.prompt_optimizer import PromptOptimizer
from sword.core.evaluator import TaskEvaluator
from sword.utils.llm import LLMClient


@dataclass
class SWORDConfig:
    """Configuration for SWORD optimization."""
    # Topology search
    topology_search_iterations: int = 20
    topology_population_size: int = 5
    topology_mutation_rate: float = 0.3
    topology_elite_size: int = 2

    # Prompt optimization
    prompt_opt_iterations: int = 10
    prompt_opt_frequency: int = 1 
    prompt_learning_rate: float = 1.0

    # General
    max_total_iterations: int = 50
    early_stop_patience: int = 10
    random_seed: Optional[int] = 42

    # Logging
    verbose: bool = True
    save_checkpoints: bool = True


@dataclass
class OptimizationState:
    """State of the optimization process."""
    iteration: int = 0
    best_score: float = 0.0
    best_topology: Optional[WorkflowTopology] = None
    best_prompts: Dict[str, str] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    no_improvement_count: int = 0


class SWORD:
    """
    SWORD: Self-Optimizing Workflow Discovery

    Jointly optimizes multi-agent workflow topology and agent system prompts
    using textual gradients, within a single online loop driven by task-specific
    evaluation gradients.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        config: Optional[SWORDConfig] = None,
    ):
        self.llm = llm_client
        self.config = config or SWORDConfig()
        self.agent_factory = AgentFactory(llm_client)
        self.prompt_optimizer = PromptOptimizer(llm_client, self.config.prompt_learning_rate)
        self.state = OptimizationState()

        if self.config.random_seed is not None:
            random.seed(self.config.random_seed)

    def optimize(
        self,
        task_evaluator: TaskEvaluator,
        train_inputs: List[Any],
        train_ground_truths: List[Any],
        initial_topology: Optional[WorkflowTopology] = None,
    ) -> Tuple[WorkflowTopology, Dict[str, str], Dict[str, Any]]:
        """
        Run SWORD optimization.

        Args:
            task_evaluator: Evaluator for the task
            train_inputs: Training inputs (for zero-shot, these are the task examples)
            train_ground_truths: Ground truths for training inputs
            initial_topology: Optional starting topology

        Returns:
            (best_topology, best_prompts, optimization_history)
        """
        self.state = OptimizationState()

        # Initialize topology
        if initial_topology is None:
            population = self._initialize_population()
        else:
            population = [initial_topology.clone() for _ in range(self.config.topology_population_size)]

        self._log("SWORD Optimization Started")
        self._log(f"Population size: {len(population)}")
        self._log(f"Max iterations: {self.config.max_total_iterations}")

        for iteration in range(self.config.max_total_iterations):
            self.state.iteration = iteration
            self._log(f"\n=== Iteration {iteration} ===")

            # Evaluate all topologies in population concurrently (Level 3 parallelism)
            from concurrent.futures import ThreadPoolExecutor, as_completed as _as_completed
            scored_population = [None] * len(population)

            def _eval_topo(i_topo):
                i, topo = i_topo
                score, trace = self._evaluate_topology(
                    topo, task_evaluator, train_inputs, train_ground_truths
                )
                loss_i = round(1.0 - score, 4)
                agents_str_i = " → ".join(topo.agents.keys())
                self._log(f"  Topology {i} | score={score:.4f} loss={loss_i:.4f} | [{agents_str_i}]")
                return i, score, topo, trace

            with ThreadPoolExecutor(max_workers=len(population)) as pool:
                futs = {pool.submit(_eval_topo, (i, topo)): i
                        for i, topo in enumerate(population)}
                for fut in _as_completed(futs):
                    i, score, topo, trace = fut.result()
                    scored_population[i] = (score, topo, trace)

            # Sort by score
            scored_population.sort(key=lambda x: x[0], reverse=True)
            best_score, best_topo, best_trace = scored_population[0]

            # Update global best
            if best_score > self.state.best_score:
                improvement = best_score - self.state.best_score
                self.state.best_score = best_score
                self.state.best_topology = best_topo.clone()
                self.state.best_prompts = {
                    name: agent.config.system_prompt 
                    for name, agent in best_topo.agents.items()
                }
                self.state.no_improvement_count = 0
                self._log(f"  *** New best score: {best_score:.4f} (+{improvement:.4f}) ***")
                loss = round(1.0 - best_score, 4)
                agents_str = " → ".join(best_topo.agents.keys())
                self._log(f"  [Loss={loss:.4f}] Winning topology: [{agents_str}]")
                self._log(f"  [Edges] {best_topo.edges}")
                for aname, agent in best_topo.agents.items():
                    short = agent.config.system_prompt.replace("\n", " ")[:120]
                    self._log(f"  [Prompt:{aname}] {short}...")
            else:
                self.state.no_improvement_count += 1

            # Record history
            self.state.history.append({
                "iteration": iteration,
                "best_score": best_score,
                "population_scores": [s for s, _, _ in scored_population],
                "topology": best_topo.to_dict(),
            })

            # Early stopping
            if self.state.no_improvement_count >= self.config.early_stop_patience:
                self._log(f"Early stopping at iteration {iteration}")
                break

            # Prompt optimization (joint optimization)
            if iteration % self.config.prompt_opt_frequency == 0:
                self._log("  Running prompt optimization...")
                for score, topo, trace in scored_population[:self.config.topology_elite_size]:
                    self._optimize_prompts(topo, task_evaluator, trace, best_score)

            # Topology search: feedback-guided evolution
            self._log("  Evolving topology population (LLM-guided)...")
            population = self._evolve_population(scored_population, task_evaluator)

        self._log(f"\nOptimization complete. Best score: {self.state.best_score:.4f}")
        if self.state.best_topology is None:
            self._log("  WARNING: no topology scored > 0. Using initial topology as fallback.")
            self.state.best_topology = population[0].clone()
            self.state.best_prompts  = {
                name: agent.config.system_prompt
                for name, agent in self.state.best_topology.agents.items()
            }
        # Apply best prompts to best topology
        if self.state.best_topology:
            for name, prompt in self.state.best_prompts.items():
                if name in self.state.best_topology.agents:
                    self.state.best_topology.agents[name].update_prompt(prompt)

        return (
            self.state.best_topology,
            self.state.best_prompts,
            {
                "history": self.state.history,
                "best_score": self.state.best_score,
                "total_iterations": self.state.iteration,
            }
        )

    def _initialize_population(self) -> List[WorkflowTopology]:
        """Create initial population of random topologies."""
        population = []
        for i in range(self.config.topology_population_size):
            topo = WorkflowTopology()
            n_agents = random.randint(2, 8)
            for j in range(n_agents):
                role = random.choice(self.agent_factory.AVAILABLE_ROLES)
                agent = self.agent_factory.create(role, role)
                is_entry = (j == 0)
                is_exit = (j == n_agents - 1)
                topo.add_agent(agent, is_entry=is_entry, is_exit=is_exit)

            # Random edges
            names = list(topo.agents.keys())
            for _ in range(random.randint(1, len(names) * 2)):
                s, t = random.sample(names, 2)
                topo.add_edge(s, t)

                # Guarantee task_input flows entry→exit before first evaluation
                # so score reflects prediction quality, not structural accidents
            topo.ensure_data_flow()

            population.append(topo)
        
        return population

    def _evaluate_topology(
        self,
        topology: WorkflowTopology,
        evaluator: TaskEvaluator,
        inputs: List[Any],
        ground_truths: List[Any],
        max_workers: int = 8,
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate a topology on all training examples in parallel.

        LLM API calls are I/O-bound (network), not CPU-bound, so
        ThreadPoolExecutor gives near-linear speedup up to the API
        rate limit. max_workers=8 is safe for OpenAI tier-1 (60 req/min).
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n_total    = len(inputs)
        scores     = [0.0] * n_total
        all_traces = {}
        completed  = [0]   # mutable counter for progress

        task_context = evaluator.get_task_context()

        def _eval_one(idx: int, inp: Any, gt: Any):
            task_input = evaluator.format_input(inp)
            try:
                workflow_output = topology.execute(task_input, task_context)
                prediction      = evaluator.extract_prediction(workflow_output)
                result          = evaluator.evaluate(prediction, gt)
                return idx, result["score"], {
                    "inputs":     task_input,
                    "outputs":    workflow_output,
                    "prediction": prediction,
                    "score":      result["score"],
                    "feedback":   result["feedback"],
                }, None
            except Exception as e:
                import traceback as _tb
                return idx, 0.0, {"error": str(e)}, (e, _tb.format_exc())

        print(f"\r[SWORD]   0/{n_total} examples ...", end="", flush=True)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_eval_one, idx, inp, gt): idx
                for idx, (inp, gt) in enumerate(zip(inputs, ground_truths))
            }
            for future in as_completed(futures):
                idx, score, trace, err = future.result()
                scores[idx]                  = score
                all_traces[f"example_{idx}"] = trace
                completed[0] += 1
                print(f"\r[SWORD]   {completed[0]}/{n_total} examples ...",
                      end="", flush=True)
                if err and idx == 0:
                    e, tb = err
                    print(f"\n[SWORD][ERROR] Example {idx} failed — this is why score=0.0:")
                    print(f"  {type(e).__name__}: {e}")
                    print(tb)

        avg_score = sum(scores) / len(scores) if scores else 0.0
        print("\r" + " " * 40 + "\r", end="", flush=True)

        # Aggregate trace for prompt optimization
        # Use the worst-performing example for gradient computation
        worst_idx = min(range(len(scores)), key=lambda i: scores[i]) if scores else 0
        worst_trace = all_traces.get(f"example_{worst_idx}", {})

        # Build agent-level trace
        agent_trace = {}
        for agent_name in topology.agents:
            agent_trace[agent_name] = {
                "inputs": worst_trace.get("inputs", {}),
                "outputs": worst_trace.get("outputs", {}).get(agent_name, {}),
            }

        return avg_score, {
            "agent_trace": agent_trace,
            "feedback": worst_trace.get("feedback", ""),
            "all_scores": scores,
        }

    def _optimize_prompts(
        self,
        topology: WorkflowTopology,
        evaluator: TaskEvaluator,
        trace: Dict[str, Any],
        score: float,
    ):
        """Optimize prompts for all agents in a topology."""
        agent_trace = trace.get("agent_trace", {})
        feedback = trace.get("feedback", "")

        new_prompts = self.prompt_optimizer.optimize_all(
            topology=topology,
            task_context=evaluator.get_task_context(),
            execution_trace=agent_trace,
            evaluation_score=score,
            evaluation_feedback=feedback,
        )

        # Apply new prompts
        for agent_name, new_prompt in new_prompts.items():
            if agent_name in topology.agents:
                topology.agents[agent_name].update_prompt(new_prompt)

    def _evolve_population(
        self,
        scored_population: List[Tuple[float, WorkflowTopology, Dict[str, Any]]],
        task_evaluator: Optional["TaskEvaluator"] = None,
    ) -> List[WorkflowTopology]:
        """
        Evolve topology population.

        Strategy:
          - Elite topologies (top-N) are cloned unchanged.
          - Offspring are generated by the LLM reading evaluation feedback
            and proposing structural improvements. If the LLM proposal fails
            to parse, random mutation is used as a fallback so the loop
            never stalls.
        """
        elite = [
            topo.clone()
            for score, topo, _ in scored_population[:self.config.topology_elite_size]
        ]

        offspring = []
        while len(elite) + len(offspring) < self.config.topology_population_size:
            child = None

            # ── LLM-guided proposal (primary path) ───────────────────────
            if task_evaluator is not None:
                try:
                    child = self._propose_topology_from_feedback(
                        scored_population, task_evaluator
                    )
                except Exception as exc:
                    self._log(f"  [TopologyLLM] proposal failed ({exc}), using mutation")
                    child = None

            # ── Genetic mutation fallback ─────────────────────────────────
            if child is None:
                candidates = random.sample(scored_population, min(3, len(scored_population)))
                parent     = max(candidates, key=lambda x: x[0])[1]
                child      = parent.mutate(self.agent_factory)

            child.ensure_data_flow()
            offspring.append(child)

        return elite + offspring

    # ── system prompt for the topology proposer ───────────────────────────────
    _TOPO_SYSTEM = (
    "You are a workflow optimizer. "
    "Propose a better multi-agent topology based on the scores and feedback. "
    "Roles: analyzer, planner, generator, critic, synthesizer, "
    "executor, transformer, validator. "
    "Rules: 2-8 agents, one entry, one exit, no cycles. "
    'Return ONLY JSON: {"reasoning":"1 sentence","agents":[{"name":"x","role":"y"}],'
    '"edges":[["src","tgt"]],"entry":"name","exit":"name"}'
)

    def _propose_topology_from_feedback(
        self,
        scored_population: List[Tuple[float, WorkflowTopology, Dict[str, Any]]],
        task_evaluator: "TaskEvaluator",
    ) -> WorkflowTopology:
        """
        Ask the LLM to propose a new topology based on evaluation results.

        The LLM receives:
          - Task description (what the workflow must accomplish)
          - Every current topology with its score and per-agent trace
          - The worst example's feedback string

        It returns a JSON topology spec which is parsed into a WorkflowTopology.
        Falls back to random mutation if the JSON is invalid or unparseable.
        """
        # ── Build compact population summary for the LLM ─────────────────
        pop_summary = []
        for rank, (score, topo, trace) in enumerate(scored_population):
            agents_desc = [
                {"name": name, "role": agent.config.role}
                for name, agent in topo.agents.items()
            ]
            edges_desc = topo.edges
            feedback   = trace.get("feedback", "")[:200]   # keep prompt short
            all_scores = trace.get("all_scores", [])
            score_std  = 0.0
            if len(all_scores) > 1:
                import statistics as _st
                score_std = round(_st.pstdev(all_scores), 4)

            pop_summary.append({
                "rank":        rank + 1,
                "score":       round(score, 4),
                "score_std":   score_std,
                "n_agents":    len(agents_desc),
                "agents":      agents_desc,
                "edges":       edges_desc,
                "feedback":    feedback,
            })

        user_msg = (
            f"TASK:\n{task_evaluator.get_task_context()}\n\n"
            f"CURRENT POPULATION (ranked best→worst):\n"
            f"{json.dumps(pop_summary, indent=2)}\n\n"
            "Propose one new topology that addresses the weaknesses above."
        )

        # ── Call LLM ──────────────────────────────────────────────────────
        raw = self.llm.chat(
            messages=[
                {"role": "system", "content": self._TOPO_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            max_completion_tokens=2000,
        )

        # ── Parse response ────────────────────────────────────────────────
        try:
            spec = json.loads(raw)
        except json.JSONDecodeError:
            import re as _re
            m = _re.search(r"\{.*\}", raw, _re.DOTALL)
            if m:
                candidate = m.group()
                # Fix common LLM JSON formatting mistakes
                candidate = _re.sub(r",\s*([}\]])", r"\1", candidate)  # trailing commas
                candidate = _re.sub(r"'([^']*)':", r'"\1":', candidate) # single-quote keys
                candidate = _re.sub(r":\s*'([^']*)'", r': "\1"', candidate) # single-quote values
                try:
                    spec = json.loads(candidate)
                except json.JSONDecodeError:
                    raise ValueError(f"LLM returned non-JSON: {raw[:200]}")
            else:
                raise ValueError(f"LLM returned non-JSON: {raw[:200]}")

        reasoning = spec.get("reasoning", "")
        self._log(f"  [TopologyLLM] {reasoning}")

        # ── Build WorkflowTopology from spec ──────────────────────────────
        topo       = WorkflowTopology()
        entry_name = spec.get("entry", "")
        exit_name  = spec.get("exit",  "")

        valid_roles = set(self.agent_factory.AVAILABLE_ROLES)

        for agent_spec in spec.get("agents", []):
            name = str(agent_spec.get("name", "agent")).strip()
            role = str(agent_spec.get("role", "generator")).strip()
            if role not in valid_roles:
                role = "generator"       # safe fallback
            agent    = self.agent_factory.create(name, role)
            is_entry = (name == entry_name)
            is_exit  = (name == exit_name)
            try:
                topo.add_agent(agent, is_entry=is_entry, is_exit=is_exit)
            except ValueError:
                pass   # max_agents exceeded — skip

        for edge in spec.get("edges", []):
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                topo.add_edge(str(edge[0]), str(edge[1]))

        # Entry/exit fallback if LLM omitted them
        if not topo.entry_points and topo.agents:
            first = list(topo.agents.keys())[0]
            topo.entry_points.append(first)
        if not topo.exit_points and topo.agents:
            last = list(topo.agents.keys())[-1]
            topo.exit_points.append(last)

        # Require at least 2 agents to be meaningful
        if len(topo.agents) < 2:
            raise ValueError("LLM proposed fewer than 2 agents — rejecting")

        return topo

    def _log(self, message: str):
        if self.config.verbose:
            print(f"[SWORD] {message}")

    def save_checkpoint(self, path: str):
        """Save optimization state."""
        checkpoint = {
            "state": {
                "iteration": self.state.iteration,
                "best_score": self.state.best_score,
                "best_prompts": self.state.best_prompts,
                "history": self.state.history,
            },
            "config": {
                "topology_search_iterations": self.config.topology_search_iterations,
                "prompt_opt_iterations": self.config.prompt_opt_iterations,
                "max_total_iterations": self.config.max_total_iterations,
            }
        }
        if self.state.best_topology:
            checkpoint["best_topology"] = self.state.best_topology.to_dict()

        with open(path, "w") as f:
            json.dump(checkpoint, f, indent=2)
