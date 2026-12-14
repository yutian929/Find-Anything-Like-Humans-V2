"""Natural-language instruction parsing for object search missions (LLM + zero-dep NLU fallback)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any


_RECALL_PATTERNS = re.compile(
    r"(上次在哪|以前在哪|之前在哪|什么时候见|last\s+seen|where\s+did\s+you\s+last\s+see)",
    re.IGNORECASE,
)

_CN_PREFIXES = (
    r"请问一下", r"请问", r"麻烦帮我", r"麻烦你", r"麻烦",
    r"(?:上次|以前|之前|刚才)(?:你)?(?:是)?在(?:哪儿|哪里|哪)(?:看到|见过|看见)(?:过)?",
    r"能帮我找一下", r"能帮我找找", r"能帮我看看", r"帮我找一下", r"帮我找找", r"帮我看看",
    r"帮我查一下", r"帮我寻一下", r"帮我找", r"去帮我找", r"去找一下", r"去找找",
    r"去看看", r"去看一下", r"找一下", r"找找看", r"找找", r"寻找一下", r"寻找",
    r"我想知道", r"我想找", r"我要找", r"看看", r"查一下",
)

_CN_SUFFIXES = (
    r"去哪儿了呀", r"去哪儿了", r"去哪里了", r"去哪了呀", r"去哪了",
    r"到哪儿去了", r"到哪里去了", r"到哪去了",
    r"在什么地方", r"在哪个位置", r"在什么位置",
    r"在哪里呀", r"在哪里呢", r"在哪儿呀", r"在哪儿呢",
    r"在哪里", r"在哪儿", r"在哪呀", r"在哪呢", r"在哪",
    r"放在哪儿了", r"放在哪里了", r"放在哪了", r"放哪儿了", r"放哪了",
    r"掉哪儿了", r"掉哪了", r"丢哪了",
    r"还在不在", r"在不在", r"好不好", r"可以吗", r"行吗",
)

_EN_PATTERNS = (
    re.compile(r"^(?:where\s+(?:did|is|are)\s+(?:my|the)\s+)(.+?)(?:\s+go|\s+now|\s+located)?$", re.IGNORECASE),
    re.compile(r"^(?:please\s+)?(?:help\s+me\s+)?(?:go\s+and\s+)?(?:find|locate|search\s+for|look\s+for)\s+(?:my|the|a|an)?\s*(.+)$", re.IGNORECASE),
)


@dataclass(frozen=True)
class ParsedIntent:
    instruction: str
    target: str
    search_terms: list[str] = field(default_factory=list)
    carrier_priors: list[str] = field(default_factory=list)
    recall_only: bool = False
    parser: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_cn_phrase(raw: str) -> tuple[str, list[str]]:
    text = raw.strip()
    text = re.sub(r'[？?！!。，,、；;“”"\'‘’]+', " ", text).strip()
    for pref in _CN_PREFIXES:
        text = re.sub(rf"^{pref}\s*", "", text).strip()
    for suf in _CN_SUFFIXES:
        text = re.sub(rf"\s*{suf}[呀呢吗吧啊啦]*$", "", text).strip()
    text = re.sub(r"^(?:我的|咱们的|我们的|家里(?:的)?|房间里(?:的)?|屋里(?:的)?)\s*", "", text).strip()
    text = re.sub(r"\s*(?:呀|呢|吗|吧|啊|啦)$", "", text).strip()

    carriers: list[str] = []
    # Split spatial carrier modifier like "茶几上的蓝色马克杯" or "床头柜旁边的白色药盒"
    spatial = re.match(
        r"^(?:平时|经常|原来|刚才|昨天)?(?:放在|摆在|留在|在)?(.{1,10}?)(?:上面|上边|上方|里面|里边|旁边|附近|边上|上|里)的(.{1,24})$",
        text,
    )
    if spatial:
        carrier = re.sub(r"^(?:那个|那张|这个|这张)", "", spatial.group(1)).strip()
        core = spatial.group(2).strip()
        if carrier and core:
            carriers.append(carrier)
            return core, carriers

    text = re.sub(r"^(?:那个|那只|那瓶|那盒|这个|这只|这瓶|一个|一只|一瓶|一盒)\s*", "", text).strip()
    return (text or raw.strip()), carriers


def _parse_rule(instruction: str) -> ParsedIntent:
    raw = instruction.strip()
    if not raw:
        raise ValueError("Instruction must be a nonempty string")
    recall_only = bool(_RECALL_PATTERNS.search(raw))

    cleaned_punct = re.sub(r"[？?！!。.]+$", "", raw).strip()
    for pat in _EN_PATTERNS:
        m = pat.match(cleaned_punct)
        if m:
            phrase = m.group(1).strip()
            carriers: list[str] = []
            on_match = re.match(r"^(.+?)\s+(?:on|in|near|by|under)\s+(?:the\s+|my\s+)?(.+)$", phrase, re.IGNORECASE)
            if on_match:
                phrase = on_match.group(1).strip()
                carriers.append(on_match.group(2).strip())
            phrase = re.sub(r"^(?:my|the|a|an)\s+", "", phrase, flags=re.IGNORECASE).strip()
            target = phrase or cleaned_punct
            return ParsedIntent(
                instruction=raw,
                target=target,
                search_terms=[target],
                carrier_priors=carriers,
                recall_only=recall_only,
                parser="rule",
            )

    target, carriers = _clean_cn_phrase(raw)
    terms = [target]
    if carriers:
        terms.append(f"{carriers[0]}上的{target}")
    return ParsedIntent(
        instruction=raw,
        target=target,
        search_terms=terms,
        carrier_priors=carriers,
        recall_only=recall_only,
        parser="rule",
    )


def parse_instruction(instruction: str, llm_client: Any = None) -> ParsedIntent:
    """Parse user instruction via configured LLM if available, falling back cleanly to rules."""
    fallback = _parse_rule(instruction)
    if llm_client is None or not getattr(llm_client, "is_configured", False):
        return fallback
    data = llm_client.extract_intent(instruction)
    if not isinstance(data, dict):
        return fallback
    target = str(data.get("target") or "").strip() or fallback.target
    raw_terms = data.get("search_terms")
    terms = [str(t).strip() for t in (raw_terms if isinstance(raw_terms, list) else []) if str(t).strip()]
    if target not in terms:
        terms.insert(0, target)
    raw_carriers = data.get("carrier_priors")
    carriers = [str(c).strip() for c in (raw_carriers if isinstance(raw_carriers, list) else []) if str(c).strip()]
    for c in fallback.carrier_priors:
        if c not in carriers:
            carriers.append(c)
    recall = bool(data.get("recall_only", fallback.recall_only))
    return ParsedIntent(
        instruction=instruction.strip(),
        target=target,
        search_terms=terms[:4],
        carrier_priors=carriers[:4],
        recall_only=recall,
        parser="llm",
    )
