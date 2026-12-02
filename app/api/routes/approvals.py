"""写操作的确认执行接口（兼容差旅与采购双业务域）。"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from app.api.routes.chat import get_orchestrator
from app.core.security.auth import require_principal
from app.core.security.principal import Principal, Scope
from app.domain.schemas import ConfirmActionRequest, ConfirmActionResponse

router = APIRouter(tags=["approvals"])


def _resolve_action_orchestrator(request: Request, domain: str | None, tool_name: str | None) -> Any:
    orchestrators: dict[str, Any] = getattr(request.app.state, "orchestrators", {}) or {}
    if domain:
        return get_orchestrator(request, domain)
    if tool_name and orchestrators:
        for orch in orchestrators.values():
            if orch.extension.registry.has(tool_name):
                return orch
    return get_orchestrator(request)


@router.post("/approvals/confirm", response_model=ConfirmActionResponse)
async def confirm_action(
    body: ConfirmActionRequest,
    request: Request,
    response: Response,
    domain: Optional[str] = Query(None, description="可选业务域（未传时按待确认动作的工具名自动路由）"),
    principal: Principal = Depends(require_principal),
) -> ConfirmActionResponse:
    if not (
        principal.has_scope(Scope.TRIP_BOOK)
        or principal.has_scope(Scope.TRIP_APPROVE)
        or principal.has_scope(Scope.REQUISITION_SUBMIT)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="缺少执行确认所需的写权限（trip:book / trip:approve / requisition:submit）",
        )

    default_orch = get_orchestrator(request, domain)
    pending = await default_orch.runtime._confirmations.get(
        body.action_id, tenant_id=principal.tenant_id
    )
    target_orch = _resolve_action_orchestrator(
        request, domain, pending.tool_name if pending is not None else None
    )

    trace_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    response.headers["X-Trace-Id"] = trace_id
    return await target_orch.confirm_action(principal, body, trace_id=trace_id)


@router.post("/sessions/{session_id}/confirm-slots")
async def confirm_slots(
    session_id: str,
    request: Request,
    domain: Optional[str] = Query(None, description="可选业务域（travel / procurement）"),
    principal: Principal = Depends(require_principal),
) -> dict[str, list[str]]:
    if not (
        principal.has_scope(Scope.TRIP_DRAFT) or principal.has_scope(Scope.REQUISITION_DRAFT)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="缺少确认草稿要素所需权限",
        )
    orchestrator = get_orchestrator(request, domain)
    payload = await request.json() if await request.body() else {}
    raw_fields = payload.get("fields") if isinstance(payload, dict) else None
    fields = tuple(str(f) for f in raw_fields) if isinstance(raw_fields, list) else None
    changed = await orchestrator.mark_slots_confirmed(principal, session_id, fields)
    return {"confirmed": list(changed)}
