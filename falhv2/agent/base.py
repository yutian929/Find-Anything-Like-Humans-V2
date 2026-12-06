"""Reserved decision-engine boundary; no model is silently implied."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class UnconfiguredAgentError(RuntimeError):
    pass


class AgentDecisionEngine(ABC):
    @abstractmethod
    def run(self, instruction: str, capabilities: Any) -> dict[str, Any]: ...
