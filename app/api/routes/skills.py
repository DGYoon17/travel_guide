"""声明式技能（Skills）目录查询与热重载管理接口。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.security.auth import require_scopes
from app.core.security.principal import Principal, Scope

router = APIRouter(tags=["skills"])


@router.get("/skills")
async def list_skills(
    request: Request,
    principal: Principal = Depends(require_scopes(Scope.CHAT)),
) -> dict[str, Any]:
    _ = principal
    registries: dict[str, Any] = getattr(request.app.state, "skill_registries", {}) or {}
    out: dict[str, list[dict[str, Any]]] = {}
    for domain, reg in registries.items():
        out[domain] = [
            {
                "name": sk.name,
                "title": sk.title,
                "version": sk.version,
                "description": sk.description,
                "intents": sorted(sk.intents),
                "tools": sorted(sk.tools) if sk.tools is not None else None,
                "forbidden_tools": sorted(sk.forbidden_tools),
            }
            for sk in reg.list_skills()
        ]
    return {"domains": out}


@router.post("/skills/reload")
async def reload_skills(
    request: Request,
    principal: Principal = Depends(require_scopes(Scope.KNOWLEDGE_PUBLISH)),
) -> dict[str, Any]:
    _ = principal
    registries: dict[str, Any] = getattr(request.app.state, "skill_registries", {}) or {}
    if not registries:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="技能注册表未启用",
        )
    reports: dict[str, Any] = {}
    for domain, reg in registries.items():
        rep = reg.reload()
        reports[domain] = {"loaded": rep.loaded, "skipped": rep.skipped}
    return {"status": "reloaded", "reports": reports}
