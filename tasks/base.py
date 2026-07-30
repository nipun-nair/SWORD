"""
Base task interface for SWORD.
All tasks must implement this interface to be compatible with SWORD.
"""
from typing import Dict, Any, List, Tuple
from abc import ABC, abstractmethod

from sword.core.evaluator import TaskEvaluator


class SWORDTask(ABC):
    """
    Base class for tasks compatible with SWORD.

    A task provides:
    - Training/evaluation data
    - An evaluator
    - Task metadata
    """

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @abstractmethod
    def get_train_data(self) -> Tuple[List[Any], List[Any]]:
        """Return (inputs, ground_truths) for optimization."""
        pass

    @abstractmethod
    def get_test_data(self) -> Tuple[List[Any], List[Any]]:
        """Return (inputs, ground_truths) for final evaluation."""
        pass

    @abstractmethod
    def get_evaluator(self) -> TaskEvaluator:
        pass

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
        }
