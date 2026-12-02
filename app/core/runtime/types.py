"""核心运行时通用请求、结果与单轮执行计划数据结构。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from app.core.security.principal import Principal
from app.domain.schemas import PendingActionInfo, ToolCallInfo


@dataclass
class RunRequest:
    """一次对话回合输入。"""

    principal: Principal
    user_text: str
    session_id: str | None = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    parent_node_id: str | None = None
    domain: str | None = None


@dataclass
class RunOutcome:
    """一次对话回合汇总结果（流式与非流式共用）。"""

    session_id: str
    trace_id: str
    text: str = ""
    tool_calls: list[ToolCallInfo] = field(default_factory=list)
    pending_action: PendingActionInfo | None = None
    missing_fields: list[str] = field(default_factory=list)
    degraded: bool = False
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    intent: str = ""
    confidence: float = 0.0
    paradigm: str = ""
    route_reason: str = ""
    domain: str = ""
    skill: str | None = None
    skill_version: str | None = None
    node_id: str | None = None
    steered: bool = False


@dataclass
class TurnPlan:
    """由业务扩展包产出的单轮路由与前置规划决策。"""

    intent_value: str
    intent_obj: Any
    confidence: float = 1.0
    paradigm: str = "react"
    route_reason: str = "default"
    clarification_text: str = ""
    direct_step: tuple[str, dict[str, Any]] | None = None
    plan_steps: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    optional_step_names: frozenset[str] = frozenset()
    plan_abort_tool: str | None = None
    emit_route_fields: bool = True
