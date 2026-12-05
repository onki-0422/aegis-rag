"""Typed built-in procedures and application-enforced evidence capabilities."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

EvidenceTool = Literal["read_collection", "search", "prior_sources"]
SkillName = Literal["answer", "compare", "steps", "explain", "clarify"]
_NAMES = {"answer", "compare", "steps", "explain", "clarify"}
_TOOLS = {"read_collection", "search", "prior_sources"}


class SkillToolUnavailable(PermissionError):
    """The selected skill does not permit the proposed evidence operation."""


@dataclass(frozen=True)
class Skill:
    name: SkillName
    description: str
    instructions: str
    evidence_tools: frozenset[EvidenceTool]

    def __post_init__(self):
        if (self.name not in _NAMES or not isinstance(self.description, str)
                or not 0 < len(self.description.strip()) <= 240
                or not isinstance(self.instructions, str) or not self.instructions.strip()
                or not isinstance(self.evidence_tools, frozenset)
                or not self.evidence_tools <= _TOOLS):
            raise ValueError("invalid runtime skill definition")

    def metadata(self):
        return {"name": self.name, "description": self.description}

    def require_tool(self, tool: EvidenceTool):
        if tool not in self.evidence_tools:
            raise SkillToolUnavailable("selected skill cannot use the evidence tool")


_READ_SEARCH = frozenset({"read_collection", "search"})
SKILLS = MappingProxyType({s.name: s for s in (
    Skill("answer", "Answer the current knowledge question, honoring user corrections.",
          "Respond to the current request, honoring any correction to earlier details.", _READ_SEARCH),
    Skill("compare", "Compare options on the same requested dimensions and identify missing evidence.",
          "Compare the requested options on the same dimensions. Explicitly identify "
          "any dimension for which the supplied passages do not confirm a fact.", _READ_SEARCH),
    Skill("steps", "Give source-supported actions in order with prerequisites.",
          "Give the practical steps in source-supported order. Retain prerequisites.", _READ_SEARCH),
    Skill("explain", "Restate the previous answer more simply using its verified sources.",
          "Explain the prior point more simply in the user's language using its sources.",
          _READ_SEARCH | {"prior_sources"}),
    Skill("clarify", "Ask only for an essential user choice that the conversation does not resolve.",
          "Use the available evidence to resolve the current request. If it establishes "
          "several alternatives, explain the alternatives. Do not ask the user to supply "
          "missing knowledge-base facts.", _READ_SEARCH),
)})
