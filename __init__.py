"""
SWORD: Self-Optimizing Workflow Discovery

A framework that jointly optimizes multi-agent workflow topology and agent
system prompts using textual gradients, within a single online loop driven
by task-specific evaluation gradients.

Key Components:
- core/: Core optimization engine (topology, prompts, SWORD loop)
- tasks/: Task implementations (agent_society, mask_adoption)
- baselines/: Baseline methods for ablation studies
- experiments/: Experiment runner and evaluation
- utils/: Utilities (LLM client, etc.)
"""

