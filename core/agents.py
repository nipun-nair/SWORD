"""
General-purpose, task-independent agents for SWORD.
Agents are parameterized by system prompts and can be wired into any topology.
"""
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import json
import re

from sword.utils.llm import LLMClient


@dataclass
class AgentConfig:
    """Configuration for a general agent."""
    name: str
    role: str  
    system_prompt: str = ""
    model_override: Optional[str] = None
    # Metadata for topology search
    input_schema: Dict[str, str] = field(default_factory=dict)
    output_schema: Dict[str, str] = field(default_factory=dict)


class GeneralAgent:
    """
    A general, task-independent LLM agent.

    The agent receives a dictionary of inputs (from upstream agents),
    processes them according to its system prompt and role,
    and produces a dictionary of outputs.

    All agents are general-purpose; task-specific behavior emerges from
    the prompt and the data passed through the topology.
    """

    ROLE_TEMPLATES = {
    "analyzer": (
        "You are an analyzer agent. Read the task_input carefully and extract key signals.\n"
        "You MUST return ONLY this JSON structure — no other text:\n"
        '{"signals": ["signal1", "signal2"], '
        '"key_values": {"metric1": value, "metric2": value}, '
        '"pattern": "one sentence describing the main pattern", '
        '"recommendation": "what the next agent should focus on", '
        '"confidence": "high|medium|low"}'
    ),
    "planner": (
        "You are a planner agent. Read all upstream outputs and create an action plan.\n"
        "You MUST return ONLY this JSON structure — no other text:\n"
        '{"steps": ["step1", "step2", "step3"], '
        '"strategy": "one sentence strategy", '
        '"predicted_value": "<numeric estimate based on upstream signals>", '
        '"adjustment_reason": "why you adjusted from upstream recommendation"}'
    ),
    "generator": (
        "You are a generator agent. Your job is to produce the FINAL answer.\n"
        "You MUST read all upstream agent outputs and use them to inform your answer.\n"
        "Specifically: use key_values and recommendation from analyzers, "
        "use predicted_value from planners, use corrections from critics.\n"
        "Combine all upstream signals into ONE final prediction.\n"
        "Return ONLY valid JSON with your final output."
    ),
    "critic": (
        "You are a critic agent. Read the upstream agent outputs and evaluate them.\n"
        "You MUST return ONLY this JSON structure — no other text:\n"
        '{"issues": ["issue1", "issue2"], '
        '"corrections": {"field1": "corrected_value"}, '
        '"quality_score": "<float 0.0-1.0>", '
        '"revised_recommendation": "improved version of upstream recommendation"}'
    ),
    "synthesizer": (
        "You are a synthesizer agent. Combine ALL upstream agent outputs into one final answer.\n"
        "You MUST explicitly reference each upstream agent output in your synthesis.\n"
        "Weight conflicting signals: critics > analyzers > planners.\n"
        "Return ONLY valid JSON with the final synthesized output."
    ),
    "executor": (
        "You are an executor agent. Apply the plan from upstream agents step by step.\n"
        "You MUST follow the steps from any planner upstream, "
        "incorporating corrections from any critic upstream.\n"
        "Return ONLY valid JSON with the execution result."
    ),
    "transformer": (
        "You are a transformer agent. Convert upstream outputs into the format the task requires.\n"
        "Read all upstream key_values and recommendations, "
        "then reformat them to match the task output schema exactly.\n"
        "Return ONLY valid JSON matching the task output format."
    ),
    "validator": (
        "You are a validator agent. Check the upstream agent output against the task constraints.\n"
        "You MUST return ONLY this JSON structure — no other text:\n"
        '{"valid": "true|false", '
        '"violations": ["violation1"], '
        '"corrected_output": "<corrected final answer if invalid, else original>"}'
    ),
}

    def __init__(self, config: AgentConfig, llm_client: LLMClient):
        self.config = config
        self.llm = llm_client
        self.history: List[Dict[str, Any]] = []

        # Initialize system prompt from template if empty
        if not self.config.system_prompt:
            self.config.system_prompt = self.ROLE_TEMPLATES.get(
                self.config.role, 
                "You are a helpful AI agent. Process the inputs and produce structured outputs."
            )

    def run(self, inputs: Dict[str, Any], task_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute the agent on inputs.

        Args:
            inputs: Dictionary of named inputs from upstream agents
            task_context: Optional task description for context

        Returns:
            Dictionary of named outputs
        """
        # Build the prompt
        prompt_parts = []
        if task_context:
            prompt_parts.append(f"## Task\n{task_context}\n")

        # Separate task_input from upstream agent outputs for clarity
        task_input = inputs.get("task_input", {})
        upstream   = {k: v for k, v in inputs.items() if k != "task_input"}

        if task_input:
            prompt_parts.append(f"## Task Input\n{self._format_value(task_input)}\n")

        if upstream:
            prompt_parts.append("## Outputs from Upstream Agents (YOU MUST USE THESE)")
            for agent_name, agent_output in upstream.items():
                prompt_parts.append(f"### From {agent_name}:\n{self._format_value(agent_output)}\n")
            prompt_parts.append(
                "IMPORTANT: Your response MUST reference and build upon the upstream "
                "agents' outputs above. Do not ignore them.\n"
            )

        prompt_parts.append("## Your Output")
        prompt_parts.append("Respond with ONLY a valid JSON object. No markdown, no explanation.")

        prompt = "\n".join(prompt_parts)

        # Call LLM
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user",   "content": prompt}
        ]

        response = self.llm.chat(
            messages,
        )

        # Parse response
        outputs = self._parse_response(response)

        # Record history
        self.history.append({
            "inputs": inputs,
            "outputs": outputs,
            "raw_response": response,
            "task_context": task_context,
        })

        return outputs

    def _format_value(self, value: Any) -> str:
        if isinstance(value, dict):
            return json.dumps(value, indent=2)
        elif isinstance(value, list):
            return json.dumps(value, indent=2)
        else:
            return str(value)

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Extract JSON from LLM response."""
        # Try to find JSON block
        patterns = [
            r"```json\s*(.*?)\s*```",
            r"```\s*(.*?)\s*```",
            r"(\{.*\})",
        ]

        for pattern in patterns:
            matches = re.findall(pattern, response, re.DOTALL)
            for match in matches:
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue

        # Fallback: try to parse entire response
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Ultimate fallback: wrap in dict
        return {"output": response, "raw": response}

    def update_prompt(self, new_prompt: str):
        """Update the system prompt (used by prompt optimizer)."""
        self.config.system_prompt = new_prompt
        self.history.clear()  # Clear history on prompt change

    def clone(self, new_name: Optional[str] = None) -> "GeneralAgent":
        """Create a copy of this agent."""
        new_config = AgentConfig(
            name=new_name or f"{self.config.name}_copy",
            role=self.config.role,
            system_prompt=self.config.system_prompt,
            model_override=self.config.model_override,
        )
        return GeneralAgent(new_config, self.llm)

    def describe(self) -> str:
        return f"Agent({self.config.name}, role={self.config.role})"


class AgentFactory:
    """Factory for creating general agents."""

    AVAILABLE_ROLES = list(GeneralAgent.ROLE_TEMPLATES.keys())

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def create(self, name: str, role: str, system_prompt: Optional[str] = None, **kwargs) -> GeneralAgent:
        if role not in self.AVAILABLE_ROLES:
            raise ValueError(f"Unknown role: {role}. Available: {self.AVAILABLE_ROLES}")

        config = AgentConfig(
            name=name,
            role=role,
            system_prompt=system_prompt or "",
            **kwargs
        )
        return GeneralAgent(config, self.llm)

    def create_random(self, name: str, seed: Optional[int] = None) -> GeneralAgent:
        """Create an agent with random role."""
        import random
        if seed is not None:
            random.seed(seed)
        role = random.choice(self.AVAILABLE_ROLES)
        return self.create(name, role)
