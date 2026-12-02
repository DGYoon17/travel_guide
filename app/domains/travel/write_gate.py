"""差旅域写操作前置条件校验与确认前二次核价。"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from fastapi import HTTPException, status

from app.core.harness.confirmation import ConfirmationStore, PendingAction
from app.core.memory.audit import AuditAction, AuditEvent, AuditLog, safe_record
from app.core.security.principal import Principal
from app.core.tools.errors import ToolError, ToolErrorCode, ToolFailure
from app.core.tools.spec import ToolContext, ToolSpec
from app.core.tools.travel_builtin import PRICE_TOLERANCE
from app.infrastructure.observability.spans import add_event


async def check_travel_write_precondition(
    spec: ToolSpec,
    args: Any,
    ctx: ToolContext,
    supplier: Any | None,
) -> tuple[ToolFailure | None, dict[str, Any]]:
    plan = ctx.draft.last_plan

    if spec.name == "book_trip":
        if not plan:
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PRECONDITION_NOT_MET,
                        "当前会话没有可预订的行程方案。",
                        hint="先调用 plan_trip 生成方案，再预订。",
                    ),
                ),
                {},
            )
        if plan.get("status") == "booked":
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PERMISSION_DENIED,
                        "该方案已预订，请勿重复下单。",
                        hint="告知用户订单号，或让用户先取消再重订。",
                    ),
                ),
                {},
            )
        try:
            expires_at = datetime.fromisoformat(str(plan.get("expires_at")))
        except ValueError:
            expires_at = None
        if expires_at is not None and expires_at <= datetime.now(timezone.utc):
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PRECONDITION_NOT_MET,
                        "方案中的报价已过期。",
                        hint="重新调用 plan_trip 获取新报价后再预订。",
                    ),
                ),
                {},
            )
        blocking = [
            f
            for f in (plan.get("compliance") or {}).get("findings", [])
            if f.get("severity") == "block"
        ]
        if blocking:
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PRECONDITION_NOT_MET,
                        "方案存在阻塞项，不能直接预订：" + "；".join(f["message"] for f in blocking),
                        hint="先补齐证件信息或更换目的地。",
                    ),
                ),
                {},
            )
        if supplier is None:
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.UPSTREAM_ERROR,
                        "差旅供应方未接入，无法核价。",
                        hint="告知用户暂时无法预订。",
                    ),
                ),
                {},
            )
        quotes = []
        for segment in plan.get("segments", []):
            try:
                offer = await supplier.quote(segment["offer_id"])
            except Exception as exc:  # noqa: BLE001
                return (
                    ToolFailure.from_error(
                        spec.name,
                        ToolError(
                            ToolErrorCode.PRECONDITION_NOT_MET,
                            f"报价已失效：{exc}",
                            hint="重新调用 plan_trip 获取新报价后再预订。",
                        ),
                    ),
                    {},
                )
            quotes.append(
                {
                    "offer_id": offer.offer_id,
                    "price_cny": str(offer.price_cny),
                    "expires_at": offer.expires_at.isoformat(),
                }
            )
        return None, {"plan_id": plan.get("plan_id"), "quotes": quotes}

    if spec.name == "submit_travel_approval":
        if not plan:
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PRECONDITION_NOT_MET,
                        "还没有行程方案，无法提交审批。",
                        hint="先调用 plan_trip 生成方案。",
                    ),
                ),
                {},
            )
        blocking = [
            f
            for f in (plan.get("compliance") or {}).get("findings", [])
            if f.get("severity") == "block"
        ]
        if blocking:
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PRECONDITION_NOT_MET,
                        "行程存在阻塞项，不能提交审批：" + "；".join(f["message"] for f in blocking),
                        hint="先补齐证件信息或更换目的地。",
                    ),
                ),
                {},
            )
        if ctx.draft.submitted_approval_no:
            return (
                ToolFailure.from_error(
                    spec.name,
                    ToolError(
                        ToolErrorCode.PERMISSION_DENIED,
                        f"该行程已提交审批，单号 {ctx.draft.submitted_approval_no}。",
                        hint="告知用户已提交过，不要重复提交。",
                    ),
                ),
                {},
            )
        return None, {}

    if spec.name == "cancel_booking":
        booking_id = getattr(args, "booking_id", "")
        if booking_id and booking_id not in ctx.draft.booking_ids:
            try:
                record = await supplier.get_booking(booking_id) if supplier is not None else None
            except Exception:  # noqa: BLE001
                record = None
            if record is None or record.traveler_id != ctx.profile.subject_id:
                return (
                    ToolFailure.from_error(
                        spec.name,
                        ToolError(
                            ToolErrorCode.PERMISSION_DENIED,
                            "该订单不属于当前用户或不存在。",
                            hint="确认订单号；不要尝试取消他人订单。",
                        ),
                    ),
                    {},
                )
    return None, {}


async def revalidate_travel_quotes(
    *,
    action: PendingAction,
    principal: Principal,
    trace_id: str,
    supplier: Any | None,
    confirmations: ConfirmationStore,
    audit: AuditLog | None,
) -> None:
    if supplier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="差旅供应方未接入，无法完成核价。",
        )
    quotes = action.metadata.get("quotes") or []
    for quote in quotes:
        try:
            offer = await supplier.quote(quote["offer_id"])
        except Exception as exc:  # noqa: BLE001
            await confirmations.delete(action.action_id, tenant_id=principal.tenant_id)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"报价已失效，请重新生成方案（{exc}）",
            ) from exc
        old = Decimal(str(quote["price_cny"]))
        new = offer.price_cny
        if old > 0 and abs(new - old) / old > PRICE_TOLERANCE:
            await confirmations.delete(action.action_id, tenant_id=principal.tenant_id)
            add_event(
                "confirm.price_changed",
                offer_id=quote["offer_id"],
                old=str(old),
                new=str(new),
            )
            await safe_record(
                audit,
                AuditEvent(
                    tenant_id=principal.tenant_id,
                    actor=principal.audit_actor,
                    session_id=action.session_id,
                    trace_id=trace_id,
                    action=AuditAction.TOOL_FAILED,
                    resource_type="price_revalidation",
                    resource_id=quote["offer_id"],
                    outcome="price_changed",
                    payload={"old_price": str(old), "new_price": str(new)},
                ),
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"报价已变化（{old} → {new} 元），已中止本次预订。"
                    "请重新生成方案并按新价格确认。"
                ),
            )
