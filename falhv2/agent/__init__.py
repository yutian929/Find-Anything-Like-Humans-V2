from falhv2.capabilities.registry import OPENAI_TOOL_SCHEMAS, CapabilityRegistry as SearchAgentToolkit

from .base import AgentDecisionEngine, StubAgentDecisionEngine, UnconfiguredAgentError
from .engine import ActiveSearchAgentEngine
from .intent import ParsedIntent, parse_instruction
from .llm_client import OpenAICompatibleClient


def build_agent_engine(l5_config: dict | None) -> AgentDecisionEngine:
    cfg = dict(l5_config or {})
    if not cfg.get("enabled", False):
        return StubAgentDecisionEngine()
    return ActiveSearchAgentEngine(cfg.get("agent"))


__all__ = [
    "ActiveSearchAgentEngine",
    "AgentDecisionEngine",
    "OpenAICompatibleClient",
    "ParsedIntent",
    "SearchAgentToolkit",
    "StubAgentDecisionEngine",
    "UnconfiguredAgentError",
    "OPENAI_TOOL_SCHEMAS",
    "build_agent_engine",
    "parse_instruction",
]
