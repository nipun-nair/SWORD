"""
SWORD Experiments
  SWORDExperimentRunner — orchestrates all four methods on any task
  ExperimentResult      — dataclass holding per-run results
  results_presenter     — tables, plots, CSV export
"""
from sword.experiments.runner import SWORDExperimentRunner, ExperimentResult
from sword.experiments.results_presenter import (
    print_comparison_table,
    plot_results,
    plot_all_tasks_summary,
    export_csv,
)
__all__ = [
    "SWORDExperimentRunner",
    "ExperimentResult",
    "print_comparison_table",
    "plot_results",
    "plot_all_tasks_summary",
    "export_csv",
]
