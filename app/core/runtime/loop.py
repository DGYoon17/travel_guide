"""业务无关的事件驱动 AgentLoop（借鉴 pi-agent-core 的 Generator 事件流与生命周期钩子）。

核心职责：
1. 统一驱动 `CLARIFY` / `DIRECT` / `PLAN_EXECUTE` / `REACT` 四种执行路径；
2. 在每次 LLM 调用前执行 `ContextPipeline`（`transformContext` → `convertToLlm`）；
3. 支持基于 `SkillActivation` 的动态工具集收敛（`setTools`）与输出契约校验；
4. 在工具执行完成后的安全边界排空 `SteeringQueue`，实现运行期无损实时纠偏；
5. 自动向 `SessionTreeStore` 记录会话节点与草稿快照，支持多方案分支比选与回溯；
6. 统一封装写操作确认门（Confirmation Gate）、幂等重放、熔断降级与审计埋点。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any
import uuid

from fastapi import HTTPException, status

from app.config import settings
from app.core.harness.budget import RunBudget
from app.core.harness.confirmation import (
    ConfirmationStore,
    IdempotencyStore,
    PendingAction,
    PendingActionStatus,
)
from app.core.logging import get_logger
from app.core.memory.audit import AuditAction, AuditEvent, AuditLog, safe_record
from app.core.memory.profile import ProfileProvider, resolve_profile
from app.core.memory.short_term import ShortTermMemory, StoredMessage, ToolCallRef
from app.core.memory.summary import MemorySummarizer
from app.core.runtime.extension import DomainExtension
from app.core.runtime.types import RunOutcome, RunRequest, TurnPlan
from app.core.security.principal import Principal
from app.core.tools.errors import ToolError, ToolErrorCode, ToolFailure, ToolSuccess
from app.core.tools.spec import ToolContext
from app.domain.schemas import (
    ConfirmActionRequest,
    ConfirmActionResponse,
    ConfirmDecision,
    PendingActionInfo,
    StreamChunk,
    StreamChunkType,
    ToolCallInfo,
)
from app.infrastructure.llm.circuit_breaker import LLMUnavailable
from app.infrastructure.observability.metrics import MetricsCollector
from app.infrastructure.observability.spans import add_event, span
from app.services.llm import StreamedTurn, ToolCallAccumulator

logger = get_logger(__name__)


class AgentRuntime:
    """可插拔多业务域共享的无头 Agent 运行时内核。"""

    def __init__(
        self,
        *,
        extension: DomainExtension,
        llm: Any,
        confirmation_store: ConfirmationStore,
        idempotency_store: IdempotencyStore,
        audit: AuditLog | None = None,
        metrics: MetricsCollector | None = None,
        summarizer: MemorySummarizer | None = None,
        profile_provider: ProfileProvider | None = None,
        context_pipeline: Any | None = None,
        tree_store: Any | None = None,
        steering_queue: Any | None = None,
        budget_factory: Any | None = None,
    ) -> None:
        self.extension = extension
        self._llm = llm
        self._confirmations = confirmation_store
        self._idempotency = idempotency_store
        self._audit = audit
        self._metrics = metrics
        self._summarizer = summarizer
        self._profiles = profile_provider
        from app.core.context.pipeline import ContextPipeline
        from app.core.memory.session_tree import InMemorySessionTreeStore
        from app.core.runtime.queues import InMemorySteeringQueue

        self._context_pipeline = context_pipeline or ContextPipeline()
        self._tree_store = (
            tree_store
            if tree_store is not None
            else (InMemorySessionTreeStore() if settings.session_tree_enabled else None)
        )
        self._steering = steering_queue or InMemorySteeringQueue()
        self._budget_factory = budget_factory or RunBudget

    @property
    def model(self) -> str:
        return self._llm.model

    def _build_memory(self, state: Any) -> ShortTermMemory:
        memory = ShortTermMemory(
            max_tokens=settings.memory_max_tokens,
            max_groups=settings.memory_max_groups,
        )
        if getattr(state, "memory", None):
            memory.load(state.memory)
        return memory

    async def _prepare_llm_messages(
        self,
        system_prompt: str,
        memory: ShortTermMemory,
        ctx: ToolContext,
    ) -> list[dict[str, Any]]:
        if self._context_pipeline is not None:
            return await self._context_pipeline.build_messages(
                system_prompt=system_prompt,
                memory=memory,
                ctx=ctx,
            )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(memory.as_messages())
        return messages

    async def _drain_steering(
        self,
        session_id: str,
        tenant_id: str,
        memory: ShortTermMemory,
        turn_no: int,
        outcome: RunOutcome,
        index: int,
    ) -> list[StreamChunk]:
        if self._steering is None:
            return []
        notes = await self._steering.drain(session_id, tenant_id=tenant_id)
        if not notes:
            return []
        outcome.steered = True
        chunks: list[StreamChunk] = []
        for note in notes:
            memory.append(
                StoredMessage(
                    role="user",
                    content=f"[用户实时补充/纠偏] {note}",
                    turn=turn_no,
                )
            )
            chunks.append(
                StreamChunk(
                    type=StreamChunkType.STATUS,
                    index=index + len(chunks),
                    status=f"steered:{note[:60]}",
                    session_id=session_id,
                    steered=True,
                )
            )
        if self._metrics:
            self._metrics.increment_counter("session_steered_total")
        return chunks

    # ================================================================= 主事件流
    async def stream(self, req: RunRequest) -> AsyncIterator[StreamChunk]:
        state = await self.extension.load_session(req)
        if req.parent_node_id and self._tree_store is not None:
            await self._tree_store.checkout_into_state(
                state,
                node_id=req.parent_node_id,
                tenant_id=req.principal.tenant_id,
            )

        memory = self._build_memory(state)
        profile = await resolve_profile(req.principal, self._profiles)
        ctx = await self.extension.build_tool_context(req, state, profile)

        state.turn += 1
        ctx.turn = state.turn
        outcome = RunOutcome(
            session_id=state.session_id,
            trace_id=req.trace_id,
            domain=self.extension.name,
        )
        budget = self._budget_factory()
        index = 0
        plan: TurnPlan | None = None
        activation: Any | None = None

        yield StreamChunk(
            type=StreamChunkType.STATUS,
            index=index,
            status="received",
            session_id=state.session_id,
            trace_id=req.trace_id,
            domain=self.extension.name,
        )
        index += 1

        with span(
            "chat.turn",
            domain=self.extension.name,
            session_id=state.session_id,
            tenant_id=req.principal.tenant_id,
            turn=state.turn,
        ) as turn_span:
            try:
                plan = await self.extension.plan_turn(req, state, ctx)
                outcome.intent = plan.intent_value
                outcome.confidence = plan.confidence
                outcome.paradigm = plan.paradigm
                outcome.route_reason = plan.route_reason

                if self._metrics:
                    self._metrics.increment_counter(f"intent_{plan.intent_value}")
                    if plan.emit_route_fields:
                        self._metrics.increment_counter(f"paradigm_{plan.paradigm}")

                activation = self.extension.select_skill(plan, req.user_text, state, ctx)
                if activation is not None and not getattr(activation, "shadow", False):
                    outcome.skill = activation.skill.name
                    outcome.skill_version = activation.skill.version
                    budget.tighten(
                        max_tool_calls=activation.skill.budget.max_tool_calls,
                        max_total_tokens=activation.skill.budget.max_tokens,
                        deadline_seconds=activation.skill.budget.timeout_seconds,
                    )
                    if turn_span is not None:
                        turn_span.set_attribute("skill.name", activation.skill.name)
                        turn_span.set_attribute("skill.version", activation.skill.version)
                    if self._metrics:
                        self._metrics.increment_counter(f"skill_activated_{activation.skill.name}")

                memory.append(StoredMessage(role="user", content=req.user_text, turn=state.turn))
                memories = await self.extension.recall_memories(req)

                if self._summarizer is not None:
                    with span(
                        "memory.compress",
                        groups=memory.group_count(),
                        tokens=memory.total_tokens(),
                    ):
                        try:
                            compressed = await self._summarizer.maybe_compress(
                                memory, draft=state.draft
                            )
                            if compressed and self._metrics:
                                self._metrics.increment_counter("memory_compressions")
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("memory.compress_failed", error=str(exc))

                if plan.paradigm == "clarify":
                    outcome.text = plan.clarification_text
                    outcome.finish_reason = "clarification_required"
                    if self._metrics:
                        self._metrics.increment_counter("clarifications")
                    yield StreamChunk(
                        type=StreamChunkType.CONTENT, index=index, delta=plan.clarification_text
                    )
                    index += 1
                elif plan.paradigm == "direct":
                    async for chunk in self._run_direct(
                        req, state, memory, ctx, budget, outcome, plan, activation, index, memories
                    ):
                        yield chunk
                        index = chunk.index + 1
                elif plan.paradigm == "plan_execute":
                    async for chunk in self._run_plan(
                        req, state, memory, ctx, budget, outcome, plan, activation, index, memories
                    ):
                        yield chunk
                        index = chunk.index + 1
                else:
                    async for chunk in self._agent_loop(
                        req, state, memory, ctx, budget, outcome, activation, index, memories
                    ):
                        yield chunk
                        index = chunk.index + 1

                if activation is not None and not getattr(activation, "shadow", False) and outcome.text:
                    from app.core.skills.contract import check_output_contract

                    violations = check_output_contract(
                        activation.skill, outcome.text, outcome.tool_calls
                    )
                    if violations and self._metrics:
                        for v in violations:
                            self._metrics.increment_counter(
                                f"skill_contract_violation_{activation.skill.name}_{v.code}"
                            )

            except LLMUnavailable as exc:
                intent_obj = plan.intent_obj if plan is not None else None
                degraded = await self.extension.degraded_reply(
                    req, intent_obj, ctx, reason=exc.reason
                )
                outcome.text = degraded
                outcome.degraded = True
                outcome.finish_reason = "degraded"
                if self._metrics:
                    self._metrics.increment_counter("responses_degraded")
                await safe_record(
                    self._audit,
                    AuditEvent(
                        tenant_id=ctx.tenant_id,
                        actor=req.principal.audit_actor,
                        session_id=state.session_id,
                        trace_id=req.trace_id,
                        action=AuditAction.DEGRADED_RESPONSE,
                        resource_type="chat",
                        resource_id=state.session_id,
                        outcome="degraded",
                        payload={"reason": exc.reason, "intent": outcome.intent},
                    ),
                )
                yield StreamChunk(
                    type=StreamChunkType.CONTENT, index=index, delta=degraded, degraded=True
                )
                index += 1
            finally:
                if outcome.text:
                    memory.append(
                        StoredMessage(role="assistant", content=outcome.text, turn=state.turn)
                    )
                outcome.missing_fields = list(state.draft.missing_required())
                outcome.usage = {
                    "prompt_tokens": budget.prompt_tokens,
                    "completion_tokens": budget.completion_tokens,
                    "total_tokens": budget.total_tokens,
                }
                await self.extension.remember_if_needed(req, req.user_text)
                if self._tree_store is not None:
                    node = await self._tree_store.record_turn(
                        state=state,
                        memory_dump=memory.dump(),
                        user_text=req.user_text,
                        assistant_text=outcome.text,
                        domain=self.extension.name,
                        parent_node_id=req.parent_node_id,
                    )
                    outcome.node_id = node.node_id
                await self.extension.persist_session(state, memory)

        emit_route = plan.emit_route_fields if plan is not None else False
        yield StreamChunk(
            type=StreamChunkType.DONE,
            index=index,
            session_id=state.session_id,
            trace_id=req.trace_id,
            pending_action=outcome.pending_action,
            degraded=outcome.degraded,
            usage=outcome.usage,
            finish_reason=outcome.finish_reason,
            intent=outcome.intent if emit_route else None,
            intent_confidence=outcome.confidence if emit_route else None,
            paradigm=outcome.paradigm if emit_route else None,
            route_reason=outcome.route_reason if emit_route else None,
            domain=self.extension.name,
            skill=outcome.skill,
            skill_version=outcome.skill_version,
            node_id=outcome.node_id,
            steered=outcome.steered or None,
        )

    # ================================================================= DIRECT
    async def _run_direct(
        self,
        req: RunRequest,
        state: Any,
        memory: ShortTermMemory,
        ctx: ToolContext,
        budget: RunBudget,
        outcome: RunOutcome,
        plan: TurnPlan,
        activation: Any | None,
        start_index: int,
        memories: list[str],
    ) -> AsyncIterator[StreamChunk]:
        index = start_index
        if plan.direct_step is not None:
            tool_name, args = plan.direct_step
            async for chunk in self._call_tool(
                tool_name, args, ctx, state, memory, outcome, req, index, []
            ):
                yield chunk
                index = chunk.index + 1

        async for chunk in self._compose(
            state, memory, memories, ctx, budget, outcome, activation, index
        ):
            yield chunk

    # ================================================================= PLAN_EXECUTE
    async def _run_plan(
        self,
        req: RunRequest,
        state: Any,
        memory: ShortTermMemory,
        ctx: ToolContext,
        budget: RunBudget,
        outcome: RunOutcome,
        plan: TurnPlan,
        activation: Any | None,
        start_index: int,
        memories: list[str],
    ) -> AsyncIterator[StreamChunk]:
        index = start_index
        missing = state.draft.missing_required()
        if missing:
            text = state.draft.missing_prompt()
            outcome.text = text
            outcome.finish_reason = "clarification_required"
            if self._metrics:
                self._metrics.increment_counter("clarifications")
            yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=text)
            return

        if self._metrics:
            self._metrics.increment_counter("plan_executions")
        collected: list[ToolSuccess | ToolFailure] = []
        for tool_name, args in plan.plan_steps:
            deadline: float | None = None
            if tool_name in plan.optional_step_names:
                remaining = budget.remaining_seconds()
                if remaining < 25.0:
                    logger.info(
                        "plan.realtime_step_skipped",
                        tool=tool_name,
                        remaining_s=round(remaining, 1),
                    )
                    continue
                deadline = remaining - 20.0
            async for chunk in self._call_tool(
                tool_name,
                args,
                ctx,
                state,
                memory,
                outcome,
                req,
                index,
                collected,
                deadline_seconds=deadline,
            ):
                yield chunk
                index = chunk.index + 1

            for steer_chunk in await self._drain_steering(
                state.session_id, req.principal.tenant_id, memory, state.turn, outcome, index
            ):
                yield steer_chunk
                index = steer_chunk.index + 1

        if plan.plan_abort_tool:
            abort_failure = next(
                (
                    r
                    for r in collected
                    if isinstance(r, ToolFailure) and r.tool == plan.plan_abort_tool
                ),
                None,
            )
            if abort_failure is not None:
                text = f"方案生成失败：{abort_failure.message}"
                if abort_failure.hint:
                    text += f"\n{abort_failure.hint}"
                outcome.text = text
                outcome.finish_reason = "tool_failed"
                yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=text)
                return

        async for chunk in self._compose(
            state, memory, memories, ctx, budget, outcome, activation, index
        ):
            yield chunk

    # ================================================================= REACT
    async def _agent_loop(
        self,
        req: RunRequest,
        state: Any,
        memory: ShortTermMemory,
        ctx: ToolContext,
        budget: RunBudget,
        outcome: RunOutcome,
        activation: Any | None,
        start_index: int,
        memories: list[str],
    ) -> AsyncIterator[StreamChunk]:
        index = start_index
        tools = self.extension.allowed_tools(state, activation)
        repair_attempts = 0

        while True:
            limit = budget.exhausted()
            if limit is not None:
                if self._metrics:
                    self._metrics.increment_counter(f"budget_exhausted_{limit.value}")
                text = self.extension.finalize_on_budget(limit, budget, outcome, ctx)
                outcome.text = text
                outcome.finish_reason = "budget_exhausted"
                yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=text)
                return

            for steer_chunk in await self._drain_steering(
                state.session_id, req.principal.tenant_id, memory, state.turn, outcome, index
            ):
                yield steer_chunk
                index = steer_chunk.index + 1

            budget.charge_iteration()
            sys_prompt = self.extension.build_system_prompt(ctx, state, memories, activation)
            messages = await self._prepare_llm_messages(sys_prompt, memory, ctx)

            turn: StreamedTurn | None = None
            streamed_text = ""
            with span("llm.turn", model=self.model, phase="react"):
                async for kind, payload in self._llm.stream_turn(
                    messages, tools=tools, timeout=budget.llm_timeout()
                ):
                    if kind == "content":
                        streamed_text += payload
                        yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=payload)
                        index += 1
                    else:
                        turn = payload

            if turn is None:
                raise LLMUnavailable("模型未返回任何内容")
            budget.charge_tokens(turn.prompt_tokens, turn.completion_tokens)

            calls = [tc for tc in turn.tool_calls if tc.complete]
            if not calls:
                outcome.text = turn.content or streamed_text
                outcome.finish_reason = turn.finish_reason or "stop"
                return

            memory.append(
                StoredMessage(
                    role="assistant",
                    content=turn.content or "",
                    tool_calls=[
                        ToolCallRef(id=tc.id, name=tc.name, arguments=tc.arguments or "{}")
                        for tc in calls
                    ],
                    turn=state.turn,
                )
            )
            budget.charge_tool_calls(len(calls))

            for call in calls:
                yield StreamChunk(
                    type=StreamChunkType.TOOL_CALL,
                    index=index,
                    tool_name=call.name,
                    status=self.extension.tool_status_text(call.name),
                )
                index += 1

            gated: PendingAction | None = None
            results: list[tuple[ToolCallAccumulator, ToolSuccess | ToolFailure]] = []

            write_calls = [c for c in calls if self._is_write(c.name)]
            read_calls = [c for c in calls if not self._is_write(c.name)]

            if read_calls:
                executed = await asyncio.gather(
                    *(self._invoke_with_metrics(c.name, c.arguments, ctx) for c in read_calls),
                    return_exceptions=False,
                )
                results.extend(zip(read_calls, executed))

            for call in write_calls:
                gate_result, pending = await self._gate_write_call(call, ctx, req, state)
                results.append((call, gate_result))
                if pending is not None:
                    gated = pending

            for call, result in results:
                observation = result.to_observation()
                memory.append(
                    StoredMessage(
                        role="tool",
                        content=observation,
                        name=call.name,
                        tool_call_id=call.id,
                        turn=state.turn,
                    )
                )
                is_ok = isinstance(result, ToolSuccess)
                outcome.tool_calls.append(
                    ToolCallInfo(
                        id=call.id,
                        name=call.name,
                        arguments=_safe_json(call.arguments),
                        ok=is_ok,
                        error_code=None if is_ok else result.code.value,
                    )
                )
                yield StreamChunk(
                    type=StreamChunkType.TOOL_RESULT,
                    index=index,
                    tool_name=call.name,
                    tool_ok=is_ok,
                    tool_error_code=None if is_ok else result.code.value,
                )
                index += 1
                await self._audit_tool_by_name(req, state, call.name, call.id, call.arguments, result)

            if gated is not None:
                text = await self.extension.compose_confirmation_reply(gated, ctx)
                outcome.text = text
                outcome.pending_action = PendingActionInfo(**gated.to_client_payload())
                outcome.finish_reason = "confirmation_required"
                yield StreamChunk(
                    type=StreamChunkType.CONFIRMATION_REQUIRED,
                    index=index,
                    pending_action=outcome.pending_action,
                )
                index += 1
                yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=text)
                return

            failures = [r for _, r in results if isinstance(r, ToolFailure)]
            if failures and len(failures) == len(results):
                if all(f.repairable for f in failures):
                    repair_attempts += 1
                    if repair_attempts > settings.tool_max_repair_attempts:
                        text = self.extension.compose_repair_giveup(failures, ctx)
                        outcome.text = text
                        outcome.finish_reason = "tool_args_unrecoverable"
                        yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=text)
                        return
                else:
                    text = self.extension.compose_hard_failure(failures)
                    outcome.text = text
                    outcome.finish_reason = "tool_failed"
                    yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=text)
                    return

    # ================================================================= 工具辅助与生成
    async def _call_tool(
        self,
        name: str,
        args: dict[str, Any],
        ctx: ToolContext,
        state: Any,
        memory: ShortTermMemory,
        outcome: RunOutcome,
        req: RunRequest,
        index: int,
        collected: list[ToolSuccess | ToolFailure],
        deadline_seconds: float | None = None,
    ) -> AsyncIterator[StreamChunk]:
        call_id = f"call_{uuid.uuid4().hex[:8]}"
        yield StreamChunk(
            type=StreamChunkType.TOOL_CALL,
            index=index,
            tool_name=name,
            status=self.extension.tool_status_text(name),
        )
        index += 1

        if deadline_seconds is None:
            result = await self._invoke_with_metrics(name, args, ctx)
        else:
            try:
                result = await asyncio.wait_for(
                    self._invoke_with_metrics(name, args, ctx),
                    timeout=max(1.0, deadline_seconds),
                )
            except asyncio.TimeoutError:
                result = ToolFailure.from_error(
                    name,
                    ToolError(
                        ToolErrorCode.TIMEOUT,
                        f"工具 {name} 超出本轮剩余时间预算，已中止",
                        hint="告知用户该项实时数据查询超时，可稍后重试；不要编造车次/航班/天气数据。",
                    ),
                )
        collected.append(result)
        raw_args = json.dumps(args, ensure_ascii=False)
        memory.append(
            StoredMessage(
                role="assistant",
                content="",
                tool_calls=[ToolCallRef(id=call_id, name=name, arguments=raw_args)],
                turn=state.turn,
            )
        )
        memory.append(
            StoredMessage(
                role="tool",
                content=result.to_observation(),
                name=name,
                tool_call_id=call_id,
                turn=state.turn,
            )
        )
        is_ok = isinstance(result, ToolSuccess)
        outcome.tool_calls.append(
            ToolCallInfo(
                id=call_id,
                name=name,
                arguments=args,
                ok=is_ok,
                error_code=None if is_ok else result.code.value,
            )
        )
        yield StreamChunk(
            type=StreamChunkType.TOOL_RESULT,
            index=index,
            tool_name=name,
            tool_ok=is_ok,
            tool_error_code=None if is_ok else result.code.value,
        )
        await self._audit_tool_by_name(req, state, name, call_id, raw_args, result)

    async def _compose(
        self,
        state: Any,
        memory: ShortTermMemory,
        memories: list[str],
        ctx: ToolContext,
        budget: RunBudget,
        outcome: RunOutcome,
        activation: Any | None,
        start_index: int,
    ) -> AsyncIterator[StreamChunk]:
        index = start_index
        budget.charge_iteration()
        sys_prompt = self.extension.build_system_prompt(ctx, state, memories, activation)
        messages = await self._prepare_llm_messages(sys_prompt, memory, ctx)
        turn: StreamedTurn | None = None
        streamed = ""
        with span("llm.turn", model=self.model, phase="compose"):
            async for kind, payload in self._llm.stream_turn(
                messages, tools=None, timeout=budget.llm_timeout()
            ):
                if kind == "content":
                    streamed += payload
                    yield StreamChunk(type=StreamChunkType.CONTENT, index=index, delta=payload)
                    index += 1
                else:
                    turn = payload
        if turn is None:
            raise LLMUnavailable("模型未返回任何内容")
        budget.charge_tokens(turn.prompt_tokens, turn.completion_tokens)
        outcome.text = turn.content or streamed
        outcome.finish_reason = turn.finish_reason or "stop"

    async def _invoke_with_metrics(
        self, name: str, raw_arguments: str | dict[str, Any], ctx: ToolContext
    ) -> ToolSuccess | ToolFailure:
        started = time.perf_counter()
        with span("tool.invoke", tool=name, session_id=ctx.session_id):
            result = await self.extension.registry.invoke(name, raw_arguments, ctx)
        if self._metrics:
            elapsed = (time.perf_counter() - started) * 1000
            self._metrics.observe_latency_ms(f"tool_{name}", elapsed)
            ok = isinstance(result, ToolSuccess)
            self._metrics.record_success(f"tool_{name}", ok)
            if not ok:
                self._metrics.increment_counter(f"tool_error_{result.code.value}")
        return result

    # ================================================================= 确认门与写拦截
    def _is_write(self, name: str) -> bool:
        try:
            return self.extension.registry.get(name).needs_confirmation
        except ToolError:
            return False

    async def _gate_write_call(
        self,
        call: ToolCallAccumulator,
        ctx: ToolContext,
        req: RunRequest,
        state: Any,
    ) -> tuple[ToolSuccess | ToolFailure, PendingAction | None]:
        spec = self.extension.registry.get(call.name)

        missing_scopes = req.principal.missing_scopes(spec.required_scopes)
        if missing_scopes:
            return (
                ToolFailure.from_error(
                    call.name,
                    ToolError(
                        ToolErrorCode.PERMISSION_DENIED,
                        f"当前用户无权执行该操作：缺少 {', '.join(s.value for s in missing_scopes)}",
                        hint="向用户说明权限不足，建议联系管理员。",
                    ),
                ),
                None,
            )

        try:
            args = self.extension.registry.parse_arguments(spec, call.arguments, ctx)
        except ToolError as err:
            return ToolFailure.from_error(call.name, err), None

        precondition_err, metadata = await self.extension.check_write_precondition(spec, args, ctx)
        if precondition_err is not None:
            return precondition_err, None

        preview = spec.preview(args, ctx) if spec.preview else f"即将执行 {spec.name}"
        idempotency_key = self.extension.build_idempotency_key(spec, ctx)

        raw_dumped = args.model_dump(mode="json")
        if self.extension.strip_injected_on_store():
            stored_arguments = {
                k: v for k, v in raw_dumped.items() if k not in spec.injected_fields
            }
        else:
            stored_arguments = raw_dumped

        action = PendingAction(
            tool_name=spec.name,
            arguments=stored_arguments,
            preview=preview,
            session_id=state.session_id,
            tenant_id=ctx.tenant_id,
            subject_id=req.principal.subject_id,
            trace_id=req.trace_id,
            idempotency_key=idempotency_key,
            draft_version=ctx.draft.version,
            draft_fingerprint=ctx.draft.fingerprint(),
            metadata=metadata,
        )
        await self._confirmations.put(action)

        audit_payload: dict[str, Any] = {
            "tool": spec.name,
            "arguments": action.arguments,
            "draft_fingerprint": action.draft_fingerprint,
        }
        if metadata.get("quotes") is not None:
            audit_payload["quotes"] = metadata.get("quotes")

        await safe_record(
            self._audit,
            AuditEvent(
                tenant_id=ctx.tenant_id,
                actor=req.principal.audit_actor,
                session_id=state.session_id,
                trace_id=req.trace_id,
                action=AuditAction.ACTION_PENDING,
                resource_type="pending_action",
                resource_id=action.action_id,
                policy_version=self.extension.policy_version,
                prompt_version=settings.prompt_version,
                payload=audit_payload,
            ),
        )
        add_event("confirm.pending", tool=spec.name, action_id=action.action_id)
        return self.extension.gate_notice_error(spec, action.action_id), action

    async def confirm_action(
        self,
        principal: Principal,
        request: ConfirmActionRequest,
        *,
        trace_id: str,
    ) -> ConfirmActionResponse:
        action = await self._confirmations.get(request.action_id, tenant_id=principal.tenant_id)
        if action is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="待确认操作不存在或已过期"
            )
        if action.subject_id != principal.subject_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN, detail="该操作由其他用户发起"
            )
        if action.expired:
            await self._confirmations.delete(action.action_id, tenant_id=principal.tenant_id)
            raise HTTPException(
                status_code=status.HTTP_410_GONE, detail=self.extension.confirm_timeout_detail
            )

        if request.decision is ConfirmDecision.REJECT:
            await self._confirmations.delete(action.action_id, tenant_id=principal.tenant_id)
            await safe_record(
                self._audit,
                AuditEvent(
                    tenant_id=principal.tenant_id,
                    actor=principal.audit_actor,
                    session_id=action.session_id,
                    trace_id=trace_id,
                    action=AuditAction.ACTION_REJECTED,
                    resource_type="pending_action",
                    resource_id=action.action_id,
                    outcome="rejected",
                    payload={"tool": action.tool_name, "note": request.note},
                ),
            )
            return ConfirmActionResponse(
                action_id=action.action_id,
                status=PendingActionStatus.REJECTED.value,
                message=self.extension.reject_message,
                session_id=action.session_id,
                trace_id=trace_id,
            )

        cached = await self._idempotency.get(action.idempotency_key, tenant_id=principal.tenant_id)
        if cached is not None:
            await self._confirmations.delete(action.action_id, tenant_id=principal.tenant_id)
            await safe_record(
                self._audit,
                AuditEvent(
                    tenant_id=principal.tenant_id,
                    actor=principal.audit_actor,
                    session_id=action.session_id,
                    trace_id=trace_id,
                    action=AuditAction.ACTION_REPLAYED,
                    resource_type="pending_action",
                    resource_id=action.action_id,
                    payload={"idempotency_key": action.idempotency_key},
                ),
            )
            return ConfirmActionResponse(
                action_id=action.action_id,
                status=PendingActionStatus.CONFIRMED.value,
                replayed=True,
                message=self.extension.replay_message,
                result=cached,
                session_id=action.session_id,
                trace_id=trace_id,
            )

        state = await self.extension.load_session_by_id(
            action.session_id, tenant_id=principal.tenant_id
        )
        if state is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=self.extension.session_expired_detail
            )
        if state.draft.fingerprint() != action.draft_fingerprint:
            await self._confirmations.delete(action.action_id, tenant_id=principal.tenant_id)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=self.extension.draft_changed_detail,
            )

        await self.extension.before_confirm_execute(action, state, principal, trace_id)

        profile = await resolve_profile(principal, self._profiles)
        dummy_req = RunRequest(
            principal=principal, user_text="", session_id=state.session_id, trace_id=trace_id
        )
        ctx = await self.extension.build_tool_context(dummy_req, state, profile)

        with span("confirm.execute", tool=action.tool_name, action_id=action.action_id):
            result = await self.extension.registry.invoke(action.tool_name, action.arguments, ctx)
        if isinstance(result, ToolFailure):
            await safe_record(
                self._audit,
                AuditEvent(
                    tenant_id=principal.tenant_id,
                    actor=principal.audit_actor,
                    session_id=state.session_id,
                    trace_id=trace_id,
                    action=AuditAction.TOOL_FAILED,
                    resource_type="tool",
                    resource_id=action.tool_name,
                    outcome=result.code.value,
                    payload=result.model_dump(mode="json"),
                ),
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"{self.extension.confirm_fail_prefix}：{result.message}",
            )

        self.extension.on_action_confirmed(action, result, state)
        await self._idempotency.put(
            action.idempotency_key, result.data, tenant_id=principal.tenant_id
        )
        await self._confirmations.delete(action.action_id, tenant_id=principal.tenant_id)

        memory = self._build_memory(state)
        memory.append(StoredMessage(role="assistant", content=result.rendered, turn=state.turn))
        if self._tree_store is not None:
            await self._tree_store.record_turn(
                state=state,
                memory_dump=memory.dump(),
                user_text=f"[confirm:{action.tool_name}]",
                assistant_text=result.rendered,
                domain=self.extension.name,
            )
        await self.extension.persist_session(state, memory)

        meta = self.extension.confirmed_audit_meta(action, result)
        await safe_record(
            self._audit,
            AuditEvent(
                tenant_id=principal.tenant_id,
                actor=principal.audit_actor,
                session_id=state.session_id,
                trace_id=trace_id,
                action=meta.action,
                resource_type=meta.resource_type,
                resource_id=meta.resource_id,
                policy_version=self.extension.policy_version,
                prompt_version=settings.prompt_version,
                payload={
                    "tool": action.tool_name,
                    "arguments": action.arguments,
                    "result": result.data,
                    "confirmed_fields": list(state.draft.confirmed_fields()),
                    "note": request.note,
                    "confirmed_at": datetime.now(timezone.utc).isoformat(),
                },
            ),
        )
        if self._metrics and meta.metric_name:
            self._metrics.increment_counter(meta.metric_name)

        return ConfirmActionResponse(
            action_id=action.action_id,
            status=PendingActionStatus.CONFIRMED.value,
            message=result.rendered,
            result=result.data,
            session_id=state.session_id,
            trace_id=trace_id,
        )

    async def run(self, req: RunRequest) -> RunOutcome:
        text_parts: list[str] = []
        outcome = RunOutcome(
            session_id=req.session_id or "",
            trace_id=req.trace_id,
            domain=self.extension.name,
        )
        final: StreamChunk | None = None
        tool_events: list[StreamChunk] = []

        async for chunk in self.stream(req):
            if chunk.type is StreamChunkType.CONTENT and chunk.delta:
                text_parts.append(chunk.delta)
            elif chunk.type is StreamChunkType.TOOL_RESULT:
                tool_events.append(chunk)
            elif chunk.type is StreamChunkType.DONE:
                final = chunk
            elif chunk.type is StreamChunkType.STATUS and chunk.session_id:
                outcome.session_id = chunk.session_id

        outcome.text = "".join(text_parts)
        if final is not None:
            outcome.session_id = final.session_id or outcome.session_id
            outcome.pending_action = final.pending_action
            outcome.degraded = bool(final.degraded)
            outcome.usage = final.usage or {}
            outcome.finish_reason = final.finish_reason or "stop"
            outcome.intent = final.intent or ""
            outcome.confidence = float(final.intent_confidence or 0.0)
            outcome.paradigm = final.paradigm or ""
            outcome.route_reason = final.route_reason or ""
            outcome.skill = final.skill
            outcome.skill_version = final.skill_version
            outcome.node_id = final.node_id
            outcome.steered = bool(final.steered)
        outcome.tool_calls = [
            ToolCallInfo(
                id="",
                name=ev.tool_name or "",
                ok=bool(ev.tool_ok),
                error_code=ev.tool_error_code,
            )
            for ev in tool_events
        ]
        return outcome

    async def mark_slots_confirmed(
        self, principal: Principal, session_id: str, fields: tuple[str, ...] | None
    ) -> tuple[str, ...]:
        state = await self.extension.load_session_by_id(session_id, tenant_id=principal.tenant_id)
        if state is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
        if state.subject_id and state.subject_id != principal.subject_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="该会话属于其他用户")
        changed = state.draft.confirm(fields)
        memory = self._build_memory(state)
        await self.extension.persist_session(state, memory)
        return changed

    async def _audit_tool_by_name(
        self,
        req: RunRequest,
        state: Any,
        name: str,
        call_id: str,
        raw_arguments: str,
        result: ToolSuccess | ToolFailure,
    ) -> None:
        ok = isinstance(result, ToolSuccess)
        await safe_record(
            self._audit,
            AuditEvent(
                tenant_id=req.principal.tenant_id,
                actor=req.principal.audit_actor,
                session_id=state.session_id,
                trace_id=req.trace_id,
                action=AuditAction.TOOL_INVOKED if ok else AuditAction.TOOL_FAILED,
                resource_type="tool",
                resource_id=name,
                outcome="ok" if ok else result.code.value,
                policy_version=self.extension.policy_version,
                prompt_version=settings.prompt_version,
                payload={
                    "call_id": call_id,
                    "arguments": _safe_json(raw_arguments),
                    "result": result.data if ok else result.model_dump(mode="json"),
                },
            ),
        )


def _safe_json(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {"_raw": raw}
    except json.JSONDecodeError:
        return {"_raw": raw[:500]}
