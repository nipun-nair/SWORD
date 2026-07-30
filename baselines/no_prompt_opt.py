"""
No-Prompt-Optimization Baseline: Optimizes topology but keeps initial prompts fixed.
This proves the prompt component contributes.
"""
from typing import Dict, Any, List, Tuple
import random
from sword.core.topology import WorkflowTopology, TopologyConfig
from sword.core.agents import AgentFactory
from sword.core.evaluator import TaskEvaluator
from sword.utils.llm import LLMClient


class NoPromptOptBaseline:
    """
    Baseline that only optimizes topology, keeping prompts frozen at initial values.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        n_iterations: int = 30,
        population_size: int = 5,
        elite_size: int = 2,
    ):
        self.llm = llm_client
        self.n_iterations = n_iterations
        self.population_size = population_size
        self.elite_size = elite_size
        self.agent_factory = AgentFactory(llm_client)
        self.history = []

    def optimize(
        self,
        task_evaluator: TaskEvaluator,
        train_inputs: List[Any],
        train_ground_truths: List[Any],
    ) -> Tuple[WorkflowTopology, Dict[str, Any]]:
        """Optimize topology only, no prompt changes."""
        # Initialize population
        population = []
        for i in range(self.population_size):
            topo = WorkflowTopology()
            n_agents = random.randint(2, 8)
            for j in range(n_agents):
                role = random.choice(self.agent_factory.AVAILABLE_ROLES)
                agent = self.agent_factory.create(f"agent_{j}", role)
                is_entry = (j == 0)
                is_exit = (j == n_agents - 1)
                topo.add_agent(agent, is_entry=is_entry, is_exit=is_exit)

            names = list(topo.agents.keys())
            for _ in range(random.randint(1, len(names) * 2)):
                if len(names) >= 2:
                    s, t = random.sample(names, 2)
                    topo.add_edge(s, t)
            # Guarantee task_input flows entry→exit, same as SWORD's own
            # initialization — otherwise this baseline scores worse for
            # structural reasons unrelated to prompt optimization.
            topo.ensure_data_flow()
            population.append(topo)

        best_score = 0.0
        best_topology = None

        for iteration in range(self.n_iterations):
            scored = []
            for topo in population:
                scores = []
                for inp, gt in zip(train_inputs, train_ground_truths):
                    try:
                        task_context = task_evaluator.get_task_context()
                        task_input = task_evaluator.format_input(inp)
                        workflow_output = topo.execute(task_input, task_context)
                        prediction = task_evaluator.extract_prediction(workflow_output)
                        result = task_evaluator.evaluate(prediction, gt)
                        scores.append(result["score"])
                    except Exception:
                        scores.append(0.0)
                avg = sum(scores) / len(scores) if scores else 0.0
                scored.append((avg, topo))

            scored.sort(key=lambda x: x[0], reverse=True)

            if scored[0][0] > best_score:
                best_score = scored[0][0]
                best_topology = scored[0][1].clone()

            self.history.append({
                "iteration": iteration,
                "best_score": scored[0][0],
                "population_scores": [s for s, _ in scored],
            })

            # Evolve
            elite = [topo.clone() for _, topo in scored[:self.elite_size]]
            offspring = []
            while len(elite) + len(offspring) < self.population_size:
                parent = random.choice(scored[:3])[1]
                child = parent.mutate(self.agent_factory)
                child.ensure_data_flow()
                offspring.append(child)

            population = elite + offspring

        return best_topology, {
            "history": self.history,
            "best_score": best_score,
        }
