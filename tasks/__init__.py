"""
SWORD Tasks
  AgentSocietyTask — Amazon / Goodreads / Yelp rating prediction (MAE)
  MaskAdoptionTask — 1000-agent ABM mask-wearing simulation (RMSE)

Both require --data-dir pointing at data_fitting/. Import the task classes
directly from their modules, e.g. `from sword.tasks.agent_society import
AgentSocietyTask`, as main.py does.
"""
from sword.tasks.base import SWORDTask
__all__ = ["SWORDTask"]
