"""业务域插件协议（DomainExtension）：解耦核心 AgentRuntime 与具体企业业务场景。

借鉴 `pi-agent` 的 ExtensionAPI 与生命周期 Hook 思想：
`core/runtime` 只负责事件流驱动、工具并发/门控、预算、上下文管线、会话树与 Steering 调度；
具体业务（如差旅 Travel、采购 Procurement）通过实现 `DomainExtension` 注入领域工具、
意图路由、差标/制度引擎、写操作前置校验（如二次核价）以及声明式 Skills。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from app.core.harness.budget import BudgetLimit, RunBudget
from app.core.harness.confirmation import PendingAction
from app.core.memory.audit import AuditAction
from app.core.memory.profile import SubjectProfile
from app.core.memory.short_term import ShortTermMemory
from app.core.runtime.types import RunOutcome, RunRequest, TurnPlan
from app.core.security.principal import Principal
from app.core.tools.errors import ToolFailure, ToolSuccess
from app.core.tools.registry import ToolRegistry
from app.core.tools.spec import ToolContext, ToolSpec


@dataclass(frozen=True)
class ConfirmationAuditMeta:
    action: AuditAction
    resource_type: str
    resource_id: str
    metric_name: str


@runtime_checkable
class DomainExtension(Protocol):
    """可插拔业务扩展标准协议。"""

    @property
    def name(self) -> str: ...

    @property
    def policy_version(self) -> str: ...

    @property
    def registry(self) -> ToolRegistry: ...

    @property
    def session_expired_detail(self) -> str: ...

    @property
    def confirm_timeout_detail(self) -> str: ...

    @property
    def draft_changed_detail(self) -> str: ...

    @property
    def reject_message(self) -> str: ...

    @property
    def replay_message(self) -> str: ...

    @property
    def confirm_fail_prefix(self) -> str: ...

    async def load_session(self, req: RunRequest) -> Any: ...

    async def load_session_by_id(self, session_id: str, tenant_id: str) -> Any | None: ...

    async def persist_session(self, state: Any, memory: ShortTermMemory) -> None: ...

    async def build_tool_context(
        self, req: RunRequest, state: Any, profile: SubjectProfile
    ) -> ToolContext: ...

    async def plan_turn(self, req: RunRequest, state: Any, ctx: ToolContext) -> TurnPlan: ...

    def select_skill(
        self, plan: TurnPlan, user_text: str, state: Any, ctx: ToolContext
    ) -> Any | None: ...

    def allowed_tools(self, state: Any, activation: Any | None = None) -> list[dict[str, Any]]: ...

    def build_system_prompt(
        self,
        ctx: ToolContext,
        state: Any,
        memories: list[str],
        activation: Any | None = None,
    ) -> str: ...

    async def recall_memories(self, req: RunRequest) -> list[str]: ...

    async def remember_if_needed(self, req: RunRequest, text: str) -> None: ...

    def tool_status_text(self, tool_name: str) -> str: ...

    async def check_write_precondition(
        self, spec: ToolSpec, args: Any, ctx: ToolContext
    ) -> tuple[ToolFailure | None, dict[str, Any]]: ...

    def build_idempotency_key(self, spec: ToolSpec, ctx: ToolContext) -> str: ...

    def strip_injected_on_store(self) -> bool: ...

    def gate_notice_error(self, spec: ToolSpec, action_id: str) -> ToolFailure: ...

    async def compose_confirmation_reply(self, action: PendingAction, ctx: ToolContext) -> str: ...

    async def before_confirm_execute(
        self, action: PendingAction, state: Any, principal: Principal, trace_id: str
    ) -> None: ...

    def on_action_confirmed(self, action: PendingAction, result: ToolSuccess, state: Any) -> None: ...

    def confirmed_audit_meta(
        self, action: PendingAction, result: ToolSuccess
    ) -> ConfirmationAuditMeta: ...

    async def degraded_reply(
        self, req: RunRequest, intent_obj: Any, ctx: ToolContext, *, reason: str
    ) -> str: ...

    def finalize_on_budget(
        self, limit: BudgetLimit, budget: RunBudget, outcome: RunOutcome, ctx: ToolContext
    ) -> str: ...

    def compose_repair_giveup(self, failures: list[ToolFailure], ctx: ToolContext) -> str: ...

    def compose_hard_failure(self, failures: list[ToolFailure]) -> str: ...
