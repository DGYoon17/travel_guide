"""采购助手编排器（轻量门面层：与差旅域共用同一套 `AgentRuntime` 内核 + `ProcurementExtension`）。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.core.harness.budget import RunBudget
from app.core.harness.confirmation import ConfirmationStore, IdempotencyStore
from app.core.intent.recognizer import IntentRecognizer
from app.core.memory.audit import AuditLog
from app.core.memory.profile import ProfileProvider
from app.core.memory.session_store import SessionStore
from app.core.memory.summary import MemorySummarizer
from app.core.runtime.loop import AgentRuntime
from app.core.runtime.types import RunOutcome, RunRequest
from app.core.security.principal import Principal
from app.core.tools.registry import ToolRegistry
from app.domain.procurement.models import ProcurementPolicy
from app.domain.procurement.policy import default_procurement_policy
from app.domain.schemas import (
    ConfirmActionRequest,
    ConfirmActionResponse,
    StreamChunk,
)
from app.domains.procurement.extension import BASE_SYSTEM_PROMPT, ProcurementExtension
from app.infrastructure.observability.metrics import MetricsCollector
from app.services.llm import LLMService


class ProcurementOrchestrator:
    """采购对话编排门面，验证核心 `AgentRuntime` 的跨业务域复用能力。"""

    def __init__(
        self,
        *,
        llm: LLMService,
        registry: ToolRegistry,
        session_store: SessionStore,
        confirmation_store: ConfirmationStore,
        idempotency_store: IdempotencyStore,
        audit: AuditLog | None = None,
        metrics: MetricsCollector | None = None,
        intent_recognizer: IntentRecognizer | None = None,
        summarizer: MemorySummarizer | None = None,
        profile_provider: ProfileProvider | None = None,
        policy: ProcurementPolicy | None = None,
        knowledge: Any | None = None,
        context_pipeline: Any | None = None,
        tree_store: Any | None = None,
        steering_queue: Any | None = None,
        skill_registry: Any | None = None,
        skill_selector: Any | None = None,
    ) -> None:
        self._extension = ProcurementExtension(
            llm=llm,
            registry=registry,
            session_store=session_store,
            audit=audit,
            intent_recognizer=intent_recognizer,
            policy=policy or default_procurement_policy(),
            knowledge=knowledge,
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
    def extension(self) -> ProcurementExtension:
        return self._extension

    @property
    def model(self) -> str:
        return self._runtime.model

    @property
    def _registry(self) -> ToolRegistry:
        return self._extension.registry

    @property
    def _sessions(self) -> SessionStore:
        return self._extension._sessions

    @_sessions.setter
    def _sessions(self, value: SessionStore) -> None:
        self._extension._sessions = value

    @property
    def _policy(self) -> ProcurementPolicy:
        return self._extension._policy

    @_policy.setter
    def _policy(self, value: ProcurementPolicy) -> None:
        self._extension._policy = value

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


__all__ = ["BASE_SYSTEM_PROMPT", "ProcurementOrchestrator", "RunOutcome", "RunRequest"]
