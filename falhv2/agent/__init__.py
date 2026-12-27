from falhv2.capabilities.registry import OPENAI_TOOL_SCHEMAS, CapabilityRegistry as SearchAgentToolkit

from .base import AgentDecisionEngine, StubAgentDecisionEngine, UnconfiguredAgentError
from .engine import ActiveSearchAgentEngine
from .search_agent import SearchAgentV1
from .intent import ParsedIntent, parse_instruction
from .llm_client import OpenAICompatibleClient


def build_agent_engine(l5_config: dict | None) -> AgentDecisionEngine:
    cfg = dict(l5_config or {})
    if not cfg.get("enabled", False):
        return StubAgentDecisionEngine()
    settings = cfg.get("agent") or {}
    engine = settings.get("engine", "active_search")
    if engine == "search_agent_v1":
        return SearchAgentV1(settings)
    if engine != "active_search":
        raise ValueError(f"Unknown L5 engine: {engine}")
    return ActiveSearchAgentEngine(settings)


__all__ = [
    "ActiveSearchAgentEngine",
    "AgentDecisionEngine",
    "OpenAICompatibleClient",
    "ParsedIntent",
    "SearchAgentToolkit",
    "SearchAgentV1",
    "StubAgentDecisionEngine",
    "UnconfiguredAgentError",
    "OPENAI_TOOL_SCHEMAS",
    "build_agent_engine",
    "parse_instruction",
]
