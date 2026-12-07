"""Reserved L5 decision-engine boundary; no LLM is silently implied."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class UnconfiguredAgentError(RuntimeError):
    """Raised when `falhv2 cmd` is invoked before an LLM decision engine is attached."""


class AgentDecisionEngine(ABC):
    @abstractmethod
    def run(self, instruction: str, capabilities: Any) -> dict[str, Any]:
        """Execute a natural-language user instruction via L4 capabilities."""


class StubAgentDecisionEngine(AgentDecisionEngine):
    """Default L5 stub until an LLM backend is configured."""

    def run(self, instruction: str, capabilities: Any) -> dict[str, Any]:
        raise UnconfiguredAgentError(
            f"L5 AgentDecisionEngine is not configured yet (instruction: {instruction!r}). "
            "Use L4 commands directly for now, e.g. `falhv2 status`, "
            "`falhv2 vector-search <query>`, `falhv2 visual-search <query>`, `falhv2 navigate ...`."
        )
