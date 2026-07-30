"""
Textual Gradient-based Prompt Optimization for SWORD.

Implements "textual gradients" where prompt updates are derived from
task-specific evaluation feedback, analogous to gradient descent in parameter space.
"""
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json

from sword.utils.llm import LLMClient


@dataclass
class PromptTrajectory:
    """Records a prompt's performance over time."""
    agent_name: str
    prompt: str
    score: float
    feedback: str
    iteration: int


class TextualGradientComputer:
    """
    Computes textual gradients for agent prompts.

    A textual gradient is a natural language description of how a prompt
    should change to improve performance, derived from evaluation feedback.
    """

    GRADIENT_SYSTEM_PROMPT = """You are a prompt optimization expert.
Your job is to analyze why an agent's system prompt led to suboptimal performance
and produce a "textual gradient" — a precise, actionable description of how
the prompt should change.

Think like a gradient: identify the direction and magnitude of change needed.
Be specific about what to add, remove, or rephrase.
"""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def compute_gradient(
        self,
        agent_name: str,
        current_prompt: str,
        task_context: str,
        agent_inputs: Dict[str, Any],
        agent_outputs: Dict[str, Any],
        evaluation_score: float,
        evaluation_feedback: str,
        previous_trajectories: List[PromptTrajectory],
    ) -> str:
        """
        Compute textual gradient for an agent's prompt.

        Returns a string describing the gradient direction.
        """
        prompt = f"""## Agent: {agent_name}
## Current System Prompt
{current_prompt}

## Task Context
{task_context}

## Agent Inputs
{json.dumps(agent_inputs, indent=2)}

## Agent Outputs
{json.dumps(agent_outputs, indent=2)}

## Evaluation
Score: {evaluation_score}
Feedback: {evaluation_feedback}

## Previous Prompt Trajectories
"""
        for traj in previous_trajectories[-3:]:  # Last 3
            prompt += f"\nIteration {traj.iteration} (score={traj.score}):\n"
            prompt += f"Prompt: {traj.prompt[:500]}...\n"
            prompt += f"Feedback: {traj.feedback}\n"

        prompt += """
## Instructions
Analyze why the current prompt produced suboptimal outputs given the evaluation feedback.
Produce a textual gradient with these sections:

1. ERROR_ANALYSIS: What specific errors or weaknesses in the outputs can be traced to the prompt?
2. GRADIENT_DIRECTION: What should be added, removed, or emphasized in the prompt?
3. MAGNITUDE: Is this a minor tweak or major rewrite?
4. SPECIFIC_CHANGES: Bullet points of exact changes to make.

Respond as structured text."""

        gradient = self.llm.complete(
            prompt,
            system=self.GRADIENT_SYSTEM_PROMPT,
        )
        print(f"\n[TextualGradient] Agent: {agent_name}")
        print(f"[TextualGradient] Loss (1-score): {1.0 - evaluation_score:.4f}  Score: {evaluation_score:.4f}")
        print(f"[TextualGradient] Gradient:")
        for line in gradient.strip().split("\n"):
            print(f"  | {line}")
        return gradient


class PromptOptimizer:
    """
    Optimizes agent prompts using textual gradient descent.

    Maintains a trajectory of prompts and scores for each agent,
    and updates prompts by applying computed textual gradients.
    """

    UPDATE_SYSTEM_PROMPT = """You are a prompt engineering expert.
Given a system prompt and a textual gradient describing how to improve it,
produce an updated system prompt that incorporates the gradient.

Rules:
- Preserve the core role and intent of the agent
- Incorporate all specific suggestions from the gradient
- Make the prompt clear, specific, and actionable
- Do not make the prompt excessively long
- Output ONLY the new system prompt, no explanations
"""

    def __init__(self, llm_client: LLMClient, learning_rate: float = 1.0):
        self.llm = llm_client
        self.gradient_computer = TextualGradientComputer(llm_client)
        self.learning_rate = learning_rate
        self.trajectories: Dict[str, List[PromptTrajectory]] = {}

    def optimize(
        self,
        agent_name: str,
        current_prompt: str,
        task_context: str,
        agent_inputs: Dict[str, Any],
        agent_outputs: Dict[str, Any],
        evaluation_score: float,
        evaluation_feedback: str,
    ) -> str:
        """
        Optimize a single agent's prompt.

        Returns the new prompt.
        """
        # Get trajectory history
        history = self.trajectories.get(agent_name, [])

        # Compute textual gradient
        gradient = self.gradient_computer.compute_gradient(
            agent_name=agent_name,
            current_prompt=current_prompt,
            task_context=task_context,
            agent_inputs=agent_inputs,
            agent_outputs=agent_outputs,
            evaluation_score=evaluation_score,
            evaluation_feedback=evaluation_feedback,
            previous_trajectories=history,
        )

        # Apply gradient to get new prompt
        update_prompt = f"""## Current Prompt
{current_prompt}

## Textual Gradient
{gradient}

## Learning Rate
{self.learning_rate}

Produce the updated system prompt."""

        new_prompt = self.llm.complete(
            update_prompt,
            system=self.UPDATE_SYSTEM_PROMPT,
        )
        print(f"\n[PromptUpdate] Agent: {agent_name}")
        print(f"[PromptUpdate] BEFORE (first 200 chars):")
        print(f"  {current_prompt[:200].replace(chr(10), ' ')}")
        print(f"[PromptUpdate] AFTER  (first 200 chars):")
        print(f"  {new_prompt[:200].replace(chr(10), ' ')}")
        import difflib
        diff = list(difflib.unified_diff(
            current_prompt.splitlines(),
            new_prompt.splitlines(),
            lineterm='',
            n=1
        ))
        print(f"[PromptDiff] Agent: {agent_name}")
        for line in diff[:20]:
            print(f"  {line}")
        # Record trajectory
        trajectory = PromptTrajectory(
            agent_name=agent_name,
            prompt=new_prompt,
            score=evaluation_score,
            feedback=evaluation_feedback,
            iteration=len(history),
        )
        if agent_name not in self.trajectories:
            self.trajectories[agent_name] = []
        self.trajectories[agent_name].append(trajectory)

        return new_prompt

    def optimize_all(
        self,
        topology,
        task_context: str,
        execution_trace: Dict[str, Any],
        evaluation_score: float,
        evaluation_feedback: str,
    ) -> Dict[str, str]:
        """
        Optimize all agents' prompts in a topology.

        Args:
            topology: WorkflowTopology with agents
            task_context: Task description
            execution_trace: Record of agent inputs/outputs during execution
            evaluation_score: Overall task score
            evaluation_feedback: Detailed feedback

        Returns:
            Dictionary mapping agent_name -> new_prompt
        """
        new_prompts = {}

        for agent_name, agent in topology.agents.items():
            trace = execution_trace.get(agent_name, {})
            inputs = trace.get("inputs", {})
            outputs = trace.get("outputs", {})

            # Compute per-agent feedback by attributing errors
            agent_feedback = self._attribute_feedback(
                agent_name, agent.config.role, evaluation_feedback, outputs
            )

            new_prompt = self.optimize(
                agent_name=agent_name,
                current_prompt=agent.config.system_prompt,
                task_context=task_context,
                agent_inputs=inputs,
                agent_outputs=outputs,
                evaluation_score=evaluation_score,
                evaluation_feedback=agent_feedback,
            )
            new_prompts[agent_name] = new_prompt

        return new_prompts

    def _attribute_feedback(
        self,
        agent_name: str,
        agent_role: str,
        global_feedback: str,
        agent_outputs: Dict[str, Any],
    ) -> str:
        """
        Attribute global evaluation feedback to a specific agent.

        Uses an LLM to determine which parts of the feedback are relevant
        to this agent's outputs and role.
        """
        prompt = f"""## Agent
Name: {agent_name}
Role: {agent_role}

## Agent Outputs
{json.dumps(agent_outputs, indent=2)}

## Global Evaluation Feedback
{global_feedback}

## Instructions
Extract only the parts of the feedback that are relevant to this specific agent's
outputs and role. Rephrase as direct feedback to this agent. If none, say "No specific issues."
"""
        return self.llm.complete(prompt)

    def get_best_prompt(self, agent_name: str) -> Optional[str]:
        """Get the highest-scoring prompt from trajectory."""
        history = self.trajectories.get(agent_name, [])
        if not history:
            return None
        best = max(history, key=lambda t: t.score)
        return best.prompt
