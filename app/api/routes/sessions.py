"""树状会话（Session Tree）多方案分支查看/切换与运行期 Steering 实时纠偏接口。"""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from app.core.memory.short_term import ShortTermMemory
from app.core.security.auth import require_scopes
from app.core.security.principal import Principal, Scope

router = APIRouter(tags=["sessions"])


class CheckoutBranchRequest(BaseModel):
    node_id: str = Field(..., min_length=1, description="要切换回溯的目标分支节点 ID")
    domain: Optional[str] = Field(None, description="业务域（默认使用系统主域）")


class SteerSessionRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="运行期实时补充约束或纠偏指令")
    mode: Literal["steer", "followup"] = Field(
        "steer",
        description="steer=在下一个工具安全边界立即注入；followup=待本轮结束后排入下一轮",
    )


def _resolve_orchestrator(request: Request, domain: str | None = None) -> Any:
    orchestrators: dict[str, Any] = getattr(request.app.state, "orchestrators", {}) or {}
    if domain and domain in orchestrators:
        return orchestrators[domain]
    orch = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="编排器未初始化",
        )
    return orch


@router.get("/sessions/{session_id}/tree")
async def get_session_tree(
    session_id: str,
    request: Request,
    principal: Principal = Depends(require_scopes(Scope.CHAT)),
) -> dict[str, Any]:
    tree_store = getattr(request.app.state, "tree_store", None)
    if tree_store is None:
        orch = _resolve_orchestrator(request)
        tree_store = getattr(orch.runtime, "_tree_store", None)
    if tree_store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="会话树存储未启用",
        )
    return await tree_store.list_tree(session_id, tenant_id=principal.tenant_id)


@router.post("/sessions/{session_id}/checkout")
async def checkout_session_branch(
    session_id: str,
    body: CheckoutBranchRequest,
    request: Request,
    principal: Principal = Depends(require_scopes(Scope.CHAT)),
) -> dict[str, Any]:
    orch = _resolve_orchestrator(request, body.domain)
    tree_store = getattr(request.app.state, "tree_store", None) or getattr(
        orch.runtime, "_tree_store", None
    )
    if tree_store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="会话树存储未启用",
        )
    state = await orch.extension.load_session_by_id(session_id, tenant_id=principal.tenant_id)
    if state is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    if state.subject_id and state.subject_id != principal.subject_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="该会话属于其他用户")

    node = await tree_store.checkout_into_state(
        state, node_id=body.node_id, tenant_id=principal.tenant_id
    )
    memory = ShortTermMemory()
    memory.load(state.memory)
    await orch.extension.persist_session(state, memory)
    return {
        "status": "checked_out",
        "session_id": session_id,
        "node": node.to_public_dict(),
    }


@router.post("/sessions/{session_id}/steer")
async def steer_session(
    session_id: str,
    body: SteerSessionRequest,
    request: Request,
    domain: Optional[str] = Query(None),
    principal: Principal = Depends(require_scopes(Scope.CHAT)),
) -> dict[str, Any]:
    steering = getattr(request.app.state, "steering_queue", None)
    if steering is None:
        orch = _resolve_orchestrator(request, domain)
        steering = getattr(orch.runtime, "_steering", None)
    if steering is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Steering 队列未初始化",
        )
    queued = await steering.push(
        session_id,
        body.message,
        tenant_id=principal.tenant_id,
        mode=body.mode,
    )
    return {
        "status": "queued",
        "session_id": session_id,
        "mode": body.mode,
        "queued_count": queued,
    }
