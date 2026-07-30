"""
Task evaluation interface for SWORD.
Provides task-specific metrics and feedback generation.
"""
from typing import Dict, Any, List, Tuple
from abc import ABC, abstractmethod
import json
from sword.utils.llm import LLMClient


class TaskEvaluator(ABC):
    """
    Abstract base class for task evaluators.
    Each task implements its own evaluation logic.
    """

    @abstractmethod
    def evaluate(self, prediction: Any, ground_truth: Any) -> Dict[str, Any]:
        """
        Evaluate a prediction against ground truth.

        Returns dict with at least:
        - 'score': float in [0, 1]
        - 'feedback': str with detailed feedback
        - 'metrics': dict of additional metrics
        """
        pass

    @abstractmethod
    def get_task_context(self) -> str:
        """Return task description for agent context."""
        pass

    @abstractmethod
    def format_input(self, raw_input: Any) -> Dict[str, Any]:
        """Format raw task input for workflow entry."""
        pass

    @abstractmethod
    def extract_prediction(self, workflow_output: Dict[str, Any]) -> Any:
        """Extract prediction from workflow output."""
        pass
