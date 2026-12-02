"""Skill 数据模型与异常定义。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


class SkillError(ValueError):
    """SKILL.md 解析或校验错误。"""


@dataclass(frozen=True)
class SkillBudget:
    max_tool_calls: int | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class OutputContract:
    style: str = "concise"
    must_include: tuple[str, ...] = ()
    forbid_claims: tuple[str, ...] = ()
    require_tool_evidence: bool = False


@dataclass(frozen=True)
class Skill:
    name: str
    title: str
    version: str
    description: str
    body: str
    domain: str = "travel"
    intents: frozenset[str] = frozenset()
    states: frozenset[str] = frozenset()
    triggers: tuple[re.Pattern[str], ...] = ()
    tools: frozenset[str] | None = None
    forbidden_tools: frozenset[str] = frozenset()
    required_slots: tuple[str, ...] = ()
    budget: SkillBudget = field(default_factory=SkillBudget)
    contract: OutputContract = field(default_factory=OutputContract)
    references: Mapping[str, Path] = field(default_factory=dict)
    tenants: frozenset[str] = frozenset()
    source: str = "builtin"


@dataclass(frozen=True)
class SkillActivation:
    skill: Skill
    reason: str
    shadow: bool = False
