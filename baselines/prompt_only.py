"""
Prompt-Only Baseline: Optimizes prompts but keeps topology fixed.
This proves that joint topology+prompt search beats prompt-only.
"""
from typing import Dict, Any, List, Tuple, Optional
import copy

from sword.core.topology import WorkflowTopology
from sword.core.prompt_optimizer import PromptOptimizer
from sword.core.evaluator import TaskEvaluator
from sword.utils.llm import LLMClient
class PromptOnlyBaseline:
    """
    Baseline that only optimizes prompts on a fixed topology.
    Topology is frozen after initialization.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        fixed_topology: WorkflowTopology,
        n_iterations: int = 20,
        learning_rate: float = 1.0,
    ):
        self.llm = llm_client
        self.topology = fixed_topology.clone()
        self.n_iterations = n_iterations
        self.prompt_optimizer = PromptOptimizer(llm_client, learning_rate)
        self.history = []

    def optimize(
        self,
        task_evaluator: TaskEvaluator,
        train_inputs: List[Any],
        train_ground_truths: List[Any],
    ) -> Tuple[WorkflowTopology, Dict[str, str], Dict[str, Any]]:
        """Optimize prompts on fixed topology."""
        best_score = 0.0
        best_prompts = {}

        for iteration in range(self.n_iterations):
            scores = []
            all_traces = {}

            for idx, (inp, gt) in enumerate(zip(train_inputs, train_ground_truths)):
                task_context = task_evaluator.get_task_context()
                task_input = task_evaluator.format_input(inp)

                try:
                    workflow_output = self.topology.execute(task_input, task_context)
                    prediction = task_evaluator.extract_prediction(workflow_output)
                    result = task_evaluator.evaluate(prediction, gt)
                    scores.append(result["score"])

                    all_traces[f"example_{idx}"] = {
                        "inputs": task_input,
                        "outputs": workflow_output,
                        "score": result["score"],
                        "feedback": result["feedback"],
                    }
                except Exception as e:
                    scores.append(0.0)
                    all_traces[f"example_{idx}"] = {"error": str(e)}

            avg_score = sum(scores) / len(scores) if scores else 0.0

            if avg_score > best_score:
                best_score = avg_score
                best_prompts = {
                    name: agent.config.system_prompt 
                    for name, agent in self.topology.agents.items()
                }

            self.history.append({
                "iteration": iteration,
                "score": avg_score,
            })

            # Optimize prompts
            worst_idx = min(range(len(scores)), key=lambda i: scores[i]) if scores else 0
            worst_trace = all_traces.get(f"example_{worst_idx}", {})

            agent_trace = {}
            for agent_name in self.topology.agents:
                agent_trace[agent_name] = {
                    "inputs": worst_trace.get("inputs", {}),
                    "outputs": worst_trace.get("outputs", {}).get(agent_name, {}),
                }

            new_prompts = self.prompt_optimizer.optimize_all(
                topology=self.topology,
                task_context=task_evaluator.get_task_context(),
                execution_trace=agent_trace,
                evaluation_score=avg_score,
                evaluation_feedback=worst_trace.get("feedback", ""),
            )

            for agent_name, new_prompt in new_prompts.items():
                if agent_name in self.topology.agents:
                    self.topology.agents[agent_name].update_prompt(new_prompt)

        # Apply best prompts
        for name, prompt in best_prompts.items():
            if name in self.topology.agents:
                self.topology.agents[name].update_prompt(prompt)

        return self.topology, best_prompts, {
            "history": self.history,
            "best_score": best_score,
        }
