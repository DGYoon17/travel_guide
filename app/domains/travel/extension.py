"""差旅业务域插件（TravelExtension）：实现 DomainExtension 协议并挂载到共享 AgentRuntime。"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import HTTPException, status

from app.config import settings
from app.core.agent.router import AgentRouter, Paradigm
from app.core.harness.budget import BudgetLimit, RunBudget
from app.core.harness.confirmation import ConfirmationStore, PendingAction
from app.core.intent.travel import TravelIntent, TravelIntentRecognizer, TravelIntentResult
from app.core.logging import get_logger
from app.core.memory.audit import AuditAction, AuditLog
from app.core.memory.long_term import MemoryKind
from app.core.memory.profile import SubjectProfile
from app.core.memory.short_term import ShortTermMemory
from app.core.memory.travel_session import (
    ConcurrentSessionUpdate,
    TravelSessionState,
    TravelSessionStore,
)
from app.core.memory.trip_draft import SLOT_LABELS, TripDraft
from app.core.prompt.travel_state import TravelStateMachine
from app.core.runtime.extension import ConfirmationAuditMeta
from app.core.runtime.types import RunOutcome, RunRequest, TurnPlan
from app.core.security.principal import Principal
from app.core.tools.coercion import business_today
from app.core.tools.errors import ToolError, ToolErrorCode, ToolFailure, ToolSuccess
from app.core.tools.registry import ToolRegistry
from app.core.tools.spec import ToolAccess, ToolContext, ToolSpec
from app.domain.travel.models import TravelPolicy, TravelerLevel
from app.domain.travel.policy import default_travel_policy
from app.domains.travel.planner import MCP_TOOL_NAMES, build_plan_steps
from app.domains.travel.prompts import TOOL_STATUS_TEXT, build_travel_system_prompt
from app.domains.travel.write_gate import (
    check_travel_write_precondition,
    revalidate_travel_quotes,
)
from app.infrastructure.observability.spans import span

logger = get_logger(__name__)


class TravelExtension:
    """企业差旅业务插件，零侵入接入 `AgentRuntime`。"""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        session_store: TravelSessionStore,
        confirmation_store: ConfirmationStore,
        audit: AuditLog | None = None,
        intent_recognizer: TravelIntentRecognizer | None = None,
        policy: TravelPolicy | None = None,
        knowledge: Any | None = None,
        supplier: Any | None = None,
        booking_repo: Any | None = None,
        long_term: Any | None = None,
        router: AgentRouter | None = None,
        mcp: Any | None = None,
        skill_registry: Any | None = None,
        skill_selector: Any | None = None,
    ) -> None:
        self._registry = registry
        self._sessions = session_store
        self._confirmations = confirmation_store
        self._audit = audit
        self._intent = intent_recognizer or TravelIntentRecognizer()
        self._policy = policy or default_travel_policy(version=settings.travel_policy_version)
        self._knowledge = knowledge
        self._supplier = supplier
        self._booking_repo = booking_repo
        self._long_term = long_term
        self._router = router or AgentRouter(
            confidence_threshold=settings.router_confidence_threshold
        )
        self._mcp = mcp
        if skill_registry is None and settings.skills_enabled:
            from app.core.skills.registry import SkillRegistry
            from app.core.skills.selector import SkillSelector

            reg = SkillRegistry(domain="travel")
            reg.load_dir(settings.skills_dir, tool_names=registry.names())
            self._skill_registry = reg
            self._skill_selector = skill_selector or SkillSelector(reg)
        else:
            self._skill_registry = skill_registry
            if skill_selector is None and skill_registry is not None:
                from app.core.skills.selector import SkillSelector

                self._skill_selector = SkillSelector(skill_registry)
            else:
                self._skill_selector = skill_selector

    @property
    def name(self) -> str:
        return "travel"

    @property
    def policy_version(self) -> str:
        return settings.travel_policy_version

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @registry.setter
    def registry(self, value: ToolRegistry) -> None:
        self._registry = value
        if self._skill_registry is not None and settings.skills_enabled:
            self._skill_registry.load_dir(settings.skills_dir, tool_names=value.names())

    @property
    def session_expired_detail(self) -> str:
        return "会话状态已过期，请重新生成方案"

    @property
    def confirm_timeout_detail(self) -> str:
        return "确认已超时，请重新生成方案"

    @property
    def draft_changed_detail(self) -> str:
        return "行程内容在确认前发生变化，请重新生成并确认"

    @property
    def reject_message(self) -> str:
        return "已取消本次操作，可以继续修改行程。"

    @property
    def replay_message(self) -> str:
        return "该操作此前已执行，返回原有结果。"

    @property
    def confirm_fail_prefix(self) -> str:
        return "执行失败"

    async def load_session(self, req: RunRequest) -> TravelSessionState:
        session_id = req.session_id or f"s_{uuid.uuid4().hex[:16]}"
        tenant = req.principal.tenant_id
        state = await self._sessions.load(session_id, tenant_id=tenant)
        if state is None:
            return TravelSessionState(
                session_id=session_id,
                tenant_id=tenant,
                subject_id=req.principal.subject_id,
                draft=TripDraft(
                    session_id=session_id,
                    tenant_id=tenant,
                    subject_id=req.principal.subject_id,
                ),
            )
        if state.subject_id and state.subject_id != req.principal.subject_id:
            logger.warning(
                "session.subject_mismatch",
                session_id=session_id,
                expected=state.subject_id,
                actual=req.principal.subject_id,
            )
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="该会话属于其他用户")
        return state

    async def load_session_by_id(self, session_id: str, tenant_id: str) -> TravelSessionState | None:
        return await self._sessions.load(session_id, tenant_id=tenant_id)

    async def persist_session(self, state: TravelSessionState, memory: ShortTermMemory) -> None:
        state.memory = memory.dump()
        try:
            await self._sessions.save(state)
        except ConcurrentSessionUpdate as exc:
            logger.warning(
                "session.concurrent_update", session_id=state.session_id, error=str(exc)
            )

    async def build_tool_context(
        self, req: RunRequest, state: TravelSessionState, profile: SubjectProfile
    ) -> ToolContext:
        return ToolContext(
            principal=req.principal,
            profile=profile,
            draft=state.draft,
            policy=self._policy,
            session_id=state.session_id,
            trace_id=req.trace_id,
            today=business_today(),
            audit=self._audit,
            policy_version=settings.travel_policy_version,
            turn=state.turn,
            knowledge=self._knowledge,
            supplier=self._supplier,
            booking_repo=self._booking_repo,
            mcp=self._mcp,
        )

    async def plan_turn(
        self, req: RunRequest, state: TravelSessionState, ctx: ToolContext
    ) -> TurnPlan:
        with span("intent.recognize", text_length=len(req.user_text)):
            try:
                intent_result = await self._intent.recognize(req.user_text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("intent.failed", error=str(exc))
                intent_result = TravelIntentResult(TravelIntent.UNKNOWN, 0.35)

        intent = intent_result.intent
        machine = TravelStateMachine(state.conversation_state)
        state.conversation_state = machine.transition(req.user_text, intent=intent)

        with span(
            "agent.route",
            intent=intent.value,
            confidence=intent_result.confidence,
        ) as current:
            decision = self._router.route(
                intent, intent_result.confidence, req.user_text, state.draft
            )
            if current is not None:
                current.set_attribute("paradigm", decision.paradigm.value)
                current.set_attribute("route.reason", decision.reason)
                current.set_attribute("trip.complexity", decision.complexity)

        direct_step: tuple[str, dict[str, Any]] | None = None
        if decision.paradigm is Paradigm.DIRECT:
            if intent is TravelIntent.POLICY:
                direct_step = (
                    "get_travel_policy",
                    {"city": state.draft.value("destination_city")},
                )
            elif intent is TravelIntent.RAG:
                direct_step = (
                    "search_travel_knowledge",
                    {"query": req.user_text, "top_k": 5},
                )

        plan_steps = (
            build_plan_steps(ctx) if decision.paradigm is Paradigm.PLAN_EXECUTE else []
        )

        return TurnPlan(
            intent_value=intent.value,
            intent_obj=intent,
            confidence=intent_result.confidence,
            paradigm=decision.paradigm.value,
            route_reason=decision.reason,
            clarification_text=(
                AgentRouter.clarification(state.draft)
                if decision.paradigm is Paradigm.CLARIFY
                else ""
            ),
            direct_step=direct_step,
            plan_steps=plan_steps,
            optional_step_names=MCP_TOOL_NAMES,
            plan_abort_tool="plan_trip",
            emit_route_fields=True,
        )

    def select_skill(
        self, plan: TurnPlan, user_text: str, state: TravelSessionState, ctx: ToolContext
    ) -> Any | None:
        if not settings.skills_enabled or self._skill_selector is None:
            return None
        return self._skill_selector.select(
            intent=plan.intent_value,
            user_text=user_text,
            draft=state.draft,
            conv_state=state.conversation_state.value,
            tenant_id=ctx.tenant_id,
            shadow=settings.skills_shadow_mode,
        )

    def allowed_tools(
        self, state: TravelSessionState, activation: Any | None = None
    ) -> list[dict[str, Any]]:
        machine = TravelStateMachine(state.conversation_state)
        allowed = {ToolAccess(v) for v in machine.allowed_access()}
        tools = self._registry.function_definitions(access_levels=allowed)
        if activation is not None and not getattr(activation, "shadow", False):
            skill = activation.skill
            if skill.tools is not None:
                permitted = set(skill.tools) - set(skill.forbidden_tools)
                tools = [t for t in tools if t["function"]["name"] in permitted]
            elif skill.forbidden_tools:
                forbidden = set(skill.forbidden_tools)
                tools = [t for t in tools if t["function"]["name"] not in forbidden]
        return tools

    def build_system_prompt(
        self,
        ctx: ToolContext,
        state: TravelSessionState,
        memories: list[str],
        activation: Any | None = None,
    ) -> str:
        skill_block = ""
        skill_catalog = ""
        if self._skill_registry is not None and settings.skills_enabled:
            from app.core.skills.prompt import format_skill_block, format_skill_catalog

            if activation is not None and not getattr(activation, "shadow", False):
                skill_block = format_skill_block(activation.skill)
            skill_catalog = format_skill_catalog(self._skill_registry.list_skills())

        return build_travel_system_prompt(
            ctx,
            state.conversation_state,
            memories,
            skill_block=skill_block,
            skill_catalog=skill_catalog,
        )

    async def recall_memories(self, req: RunRequest) -> list[str]:
        if self._long_term is None:
            return []
        with span("memory.recall", tenant_id=req.principal.tenant_id):
            try:
                records = await self._long_term.recall(
                    f"差旅偏好 {req.user_text}",
                    tenant_id=req.principal.tenant_id,
                    subject_id=req.principal.subject_id,
                    top_k=5,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("ltm.recall_failed", error=str(exc))
                return []
        return [str(getattr(r, "text", "")) for r in records if getattr(r, "text", "")]

    async def remember_if_needed(self, req: RunRequest, text: str) -> None:
        if self._long_term is None:
            return
        if not any(k in text for k in ("我习惯", "我喜欢", "我偏好", "我通常", "以后都", "默认")):
            return
        with span("memory.remember"):
            try:
                await self._long_term.remember(
                    text,
                    tenant_id=req.principal.tenant_id,
                    subject_id=req.principal.subject_id,
                    kind=MemoryKind.PREFERENCE,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("ltm.write_failed", error=str(exc))

    def tool_status_text(self, tool_name: str) -> str:
        return TOOL_STATUS_TEXT.get(tool_name, f"正在执行 {tool_name}")

    async def check_write_precondition(
        self, spec: ToolSpec, args: Any, ctx: ToolContext
    ) -> tuple[ToolFailure | None, dict[str, Any]]:
        return await check_travel_write_precondition(spec, args, ctx, self._supplier)

    def build_idempotency_key(self, spec: ToolSpec, ctx: ToolContext) -> str:
        plan_id = (ctx.draft.last_plan or {}).get("plan_id") or ctx.draft.draft_id
        return f"{ctx.tenant_id}:{ctx.profile.subject_id}:{spec.name}:{plan_id}:{ctx.draft.fingerprint()}"

    def strip_injected_on_store(self) -> bool:
        return True

    def gate_notice_error(self, spec: ToolSpec, action_id: str) -> ToolFailure:
        return ToolFailure.from_error(
            spec.name,
            ToolError(
                ToolErrorCode.CONFIRMATION_REQUIRED,
                "该操作需要用户显式确认后才会执行，当前尚未执行。",
                hint="不要声称已完成，也不要给出订单号。等待用户确认结果。",
                details={"action_id": action_id},
            ),
        )

    async def compose_confirmation_reply(
        self, action: PendingAction, ctx: ToolContext
    ) -> str:
        _ = ctx
        return action.preview

    async def before_confirm_execute(
        self,
        action: PendingAction,
        state: TravelSessionState,
        principal: Principal,
        trace_id: str,
    ) -> None:
        _ = state
        if action.tool_name == "book_trip":
            await revalidate_travel_quotes(
                action=action,
                principal=principal,
                trace_id=trace_id,
                supplier=self._supplier,
                confirmations=self._confirmations,
                audit=self._audit,
            )

    def on_action_confirmed(
        self, action: PendingAction, result: ToolSuccess, state: TravelSessionState
    ) -> None:
        _ = result
        state.draft.confirm()
        machine = TravelStateMachine(state.conversation_state)
        if action.tool_name == "book_trip":
            machine.mark_booked()
            state.conversation_state = machine.state
        else:
            state.conversation_state = machine.mark_completed()

    def confirmed_audit_meta(
        self, action: PendingAction, result: ToolSuccess
    ) -> ConfirmationAuditMeta:
        return ConfirmationAuditMeta(
            action=(
                AuditAction.APPROVAL_SUBMITTED
                if action.tool_name == "submit_travel_approval"
                else AuditAction.ACTION_CONFIRMED
            ),
            resource_type="travel_action",
            resource_id=str((result.data.get("approval") or {}).get("approval_no") or ""),
            metric_name=f"confirmed_{action.tool_name}",
        )

    async def degraded_reply(
        self, req: RunRequest, intent_obj: Any, ctx: ToolContext, *, reason: str
    ) -> str:
        _ = (req, intent_obj)
        level = TravelerLevel(ctx.profile.requester_level.value)
        domestic = self._policy.domestic_cabin.get(level)
        lines = [
            "模型服务暂时不可用，先按公司差旅制度给出确定性结论：",
            f"- 制度版本：{self._policy.version}",
            f"- 职级：{level.value}；国内舱位上限：{domestic.value if domestic else '以制度为准'}",
            f"- 提前预订：国内 {self._policy.advance_days_domestic} 天 / "
            f"国际 {self._policy.advance_days_international} 天",
            "- 具体报价、预订与审批请稍后重试；当前没有执行任何写操作。",
        ]
        logger.warning("response.degraded", reason=reason)
        return "\n".join(lines)

    def finalize_on_budget(
        self, limit: BudgetLimit, budget: RunBudget, outcome: RunOutcome, ctx: ToolContext
    ) -> str:
        lines = [f"{budget.describe(limit)}，先汇总目前已获得的结果："]
        succeeded = [tc for tc in outcome.tool_calls if tc.ok]
        if succeeded:
            lines.append("已完成的查询：" + "、".join(dict.fromkeys(tc.name for tc in succeeded)))
        if ctx.draft.summary_lines():
            lines.append("已收集的行程要素：")
            lines.extend(ctx.draft.summary_lines())
        if ctx.draft.last_plan:
            lines.append(f"当前方案合计：{ctx.draft.last_plan.get('total_cny')} 元")
        missing = ctx.draft.missing_required()
        if missing:
            lines.append("")
            lines.append(ctx.draft.missing_prompt())
        lines.append("")
        lines.append("补充上述信息后可继续；本轮尚未执行预订或提交审批。")
        return "\n".join(line for line in lines if line is not None)

    def compose_repair_giveup(self, failures: list[ToolFailure], ctx: ToolContext) -> str:
        fields: list[str] = []
        for failure in failures:
            for issue in failure.field_issues:
                label = SLOT_LABELS.get(issue.field, issue.field)
                detail = label + (f"（{issue.expected}）" if issue.expected else "")
                fields.append(detail)
        lines = ["需要你补充或澄清以下信息才能继续："]
        lines.extend(f"- {f}" for f in dict.fromkeys(fields) or ["行程要素"])
        if ctx.draft.summary_lines():
            lines.append("")
            lines.append("目前已记录：")
            lines.extend(ctx.draft.summary_lines())
        return "\n".join(lines)

    def compose_hard_failure(self, failures: list[ToolFailure]) -> str:
        lines = ["当前无法完成该操作："]
        for failure in failures:
            lines.append(f"- {failure.message}")
        lines.append("请稍后重试；若持续失败请联系差旅管理员。本轮未执行任何写操作。")
        return "\n".join(lines)
