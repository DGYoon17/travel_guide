"""差旅助手主编排器（轻量门面层：底层委托给业务无关的 `AgentRuntime` + `TravelExtension`）。

重构说明：
- 原 1,678 行巨石编排器已拆解为共享内核 `app/core/runtime/loop.py`（`AgentRuntime`）与
  领域插件 `app/domains/travel/`（`TravelExtension` / `prompts` / `planner` / `write_gate`）。
- 保留原有全部构造参数、方法签名与辅助方法以维持 100% 向后兼容。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.config import settings
from app.core.agent.router import AgentRouter
from app.core.harness.budget import RunBudget
from app.core.harness.confirmation import ConfirmationStore, IdempotencyStore
from app.core.intent.travel import TravelIntentRecognizer
from app.core.memory.audit import AuditLog
from app.core.memory.profile import ProfileProvider
from app.core.memory.summary import MemorySummarizer
from app.core.memory.travel_session import TravelSessionStore
from app.core.memory.trip_draft import TripDraft
from app.core.runtime.loop import AgentRuntime
from app.core.runtime.types import RunOutcome, RunRequest
from app.core.security.principal import Principal
from app.core.tools.registry import ToolRegistry
from app.core.tools.spec import ToolContext
from app.domain.schemas import (
    ConfirmActionRequest,
    ConfirmActionResponse,
    StreamChunk,
)
from app.domain.travel.models import TravelPolicy
from app.domain.travel.policy import default_travel_policy
from app.domains.travel.extension import TravelExtension
from app.domains.travel.planner import build_plan_steps, build_realtime_steps
from app.domains.travel.prompts import BASE_SYSTEM_PROMPT, build_realtime_lines
from app.infrastructure.observability.metrics import MetricsCollector
from app.services.llm import LLMService


class TravelOrchestrator:
    """差旅对话编排门面，挂载 `TravelExtension` 到共享 `AgentRuntime`。"""

    def __init__(
        self,
        *,
        llm: LLMService,
        registry: ToolRegistry,
        session_store: TravelSessionStore,
        confirmation_store: ConfirmationStore,
        idempotency_store: IdempotencyStore,
        audit: AuditLog | None = None,
        metrics: MetricsCollector | None = None,
        intent_recognizer: TravelIntentRecognizer | None = None,
        summarizer: MemorySummarizer | None = None,
        profile_provider: ProfileProvider | None = None,
        policy: TravelPolicy | None = None,
        knowledge: Any | None = None,
        supplier: Any | None = None,
        booking_repo: Any | None = None,
        long_term: Any | None = None,
        router: AgentRouter | None = None,
        mcp: Any | None = None,
        context_pipeline: Any | None = None,
        tree_store: Any | None = None,
        steering_queue: Any | None = None,
        skill_registry: Any | None = None,
        skill_selector: Any | None = None,
    ) -> None:
        self._extension = TravelExtension(
            registry=registry,
            session_store=session_store,
            confirmation_store=confirmation_store,
            audit=audit,
            intent_recognizer=intent_recognizer,
            policy=policy or default_travel_policy(version=settings.travel_policy_version),
            knowledge=knowledge,
            supplier=supplier,
            booking_repo=booking_repo,
            long_term=long_term,
            router=router,
            mcp=mcp,
            skill_registry=skill_registry,
            skill_selector=skill_selector,
        )
        self._runtime = AgentRuntime(
            extension=self._extension,
            llm=llm,
            confirmation_store=confirmation_store,
            idempotency_store=idempotency_store,
            audit=audit,
            metrics=metrics,
            summarizer=summarizer,
            profile_provider=profile_provider,
            context_pipeline=context_pipeline,
            tree_store=tree_store,
            steering_queue=steering_queue,
            budget_factory=lambda: RunBudget(),
        )

    @property
    def runtime(self) -> AgentRuntime:
        return self._runtime

    @property
    def extension(self) -> TravelExtension:
        return self._extension

    @property
    def model(self) -> str:
        return self._runtime.model

    @property
    def _registry(self) -> ToolRegistry:
        return self._extension.registry

    @_registry.setter
    def _registry(self, value: ToolRegistry) -> None:
        self._extension.registry = value

    @property
    def _mcp(self) -> Any:
        return self._extension._mcp

    @_mcp.setter
    def _mcp(self, value: Any) -> None:
        self._extension._mcp = value

    @property
    def _supplier(self) -> Any:
        return self._extension._supplier

    @_supplier.setter
    def _supplier(self, value: Any) -> None:
        self._extension._supplier = value

    @property
    def _sessions(self) -> TravelSessionStore:
        return self._extension._sessions

    @_sessions.setter
    def _sessions(self, value: TravelSessionStore) -> None:
        self._extension._sessions = value

    @property
    def _policy(self) -> TravelPolicy:
        return self._extension._policy

    @_policy.setter
    def _policy(self, value: TravelPolicy) -> None:
        self._extension._policy = value

    @staticmethod
    def _realtime_steps(draft: TripDraft) -> list[tuple[str, dict[str, Any]]]:
        return build_realtime_steps(draft)

    def _plan_steps(self, ctx: ToolContext) -> list[tuple[str, dict[str, Any]]]:
        return build_plan_steps(ctx)

    @staticmethod
    def _realtime_lines(ctx: ToolContext) -> list[str]:
        return build_realtime_lines(ctx)

    async def stream(self, req: RunRequest) -> AsyncIterator[StreamChunk]:
        async for chunk in self._runtime.stream(req):
            yield chunk

    async def run(self, req: RunRequest) -> RunOutcome:
        return await self._runtime.run(req)

    async def confirm_action(
        self,
        principal: Principal,
        request: ConfirmActionRequest,
        *,
        trace_id: str,
    ) -> ConfirmActionResponse:
        return await self._runtime.confirm_action(principal, request, trace_id=trace_id)

    async def mark_slots_confirmed(
        self, principal: Principal, session_id: str, fields: tuple[str, ...] | None
    ) -> tuple[str, ...]:
        return await self._runtime.mark_slots_confirmed(principal, session_id, fields)


__all__ = ["BASE_SYSTEM_PROMPT", "RunOutcome", "RunRequest", "TravelOrchestrator"]
