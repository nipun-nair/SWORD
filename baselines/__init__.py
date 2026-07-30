"""
SWORD Baselines

Three ablation baselines, compared against SWORD in experiments/runner.py:

  PromptOnlyBaseline    — fixed topology, optimise prompts only
  NoPromptOptBaseline   — search topology, keep initial prompts frozen
  SWORDStagedBaseline   — topology search first, then prompt optimisation on the frozen result (staged, not interleaved)
"""
from sword.baselines.prompt_only import PromptOnlyBaseline
from sword.baselines.no_prompt_opt import NoPromptOptBaseline
from sword.baselines.sword_staged import SWORDStagedBaseline

__all__ = [
    "PromptOnlyBaseline",
    "NoPromptOptBaseline",
    "SWORDStagedBaseline",
]
