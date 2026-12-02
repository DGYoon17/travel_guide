"""树状会话持久化（Session Tree）：支持差旅/采购多方案分支探索与一键 Checkout 回溯。

借鉴 `pi-agent` 的 JSONL 树状 `parentId` 会话思想并结合企业数据库持久化：
- 每一轮对话结束或确认门落定后，记录一个带 `parent_id` 的不可变 `SessionTreeNode`；
- 节点同时保存 L1 消息快照与 L2 结构化草稿快照（`TripDraft` / `RequisitionDraft`）；
- 用户可从任意历史节点分叉探索“方案 B（如高铁+四星酒店）”，再通过 `/checkout` 任意切回“方案 A”或“方案 B”发起预订。
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class SessionTreeNode:
    node_id: str
    session_id: str
    tenant_id: str
    subject_id: str
    parent_id: str | None
    domain: str
    turn: int
    user_text: str
    assistant_preview: str
    plan_id: str | None
    total_cny: str | None
    conversation_state: str
    draft_snapshot: dict[str, Any]
    memory_snapshot: dict[str, Any]
    created_at: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "domain": self.domain,
            "turn": self.turn,
            "user_text": self.user_text[:200],
            "assistant_preview": self.assistant_preview[:240],
            "plan_id": self.plan_id,
            "total_cny": self.total_cny,
            "conversation_state": self.conversation_state,
            "created_at": self.created_at,
        }


def _extract_plan_summary(draft: Any) -> tuple[str | None, str | None]:
    last_plan = getattr(draft, "last_plan", None)
    if isinstance(last_plan, dict) and last_plan:
        pid = last_plan.get("plan_id")
        total = last_plan.get("total_cny")
        return (str(pid) if pid else None, str(total) if total is not None else None)
    last_req = getattr(draft, "last_requisition", None)
    if isinstance(last_req, dict) and last_req:
        rid = last_req.get("draft_id") or last_req.get("requisition_id")
        total = last_req.get("total_cny")
        return (str(rid) if rid else None, str(total) if total is not None else None)
    return None, None


class InMemorySessionTreeStore:
    """进程内树状会话存储（默认开箱即用，单测与本地开发零依赖）。"""

    def __init__(self) -> None:
        self._nodes: dict[tuple[str, str], dict[str, SessionTreeNode]] = {}
        self._heads: dict[tuple[str, str], str] = {}

    async def ensure_schema(self) -> bool:
        return True

    async def record_turn(
        self,
        *,
        state: Any,
        memory_dump: dict[str, Any],
        user_text: str,
        assistant_text: str,
        domain: str = "travel",
        parent_node_id: str | None = None,
    ) -> SessionTreeNode:
        key = (state.tenant_id, state.session_id)
        bucket = self._nodes.setdefault(key, {})
        parent = parent_node_id if parent_node_id is not None else self._heads.get(key)
        if parent and parent not in bucket:
            parent = self._heads.get(key)

        plan_id, total_cny = _extract_plan_summary(state.draft)
        conv_val = (
            state.conversation_state.value
            if hasattr(state.conversation_state, "value")
            else str(state.conversation_state)
        )
        node = SessionTreeNode(
            node_id=f"n_{uuid.uuid4().hex[:12]}",
            session_id=state.session_id,
            tenant_id=state.tenant_id,
            subject_id=state.subject_id,
            parent_id=parent,
            domain=domain,
            turn=int(state.turn),
            user_text=user_text,
            assistant_preview=assistant_text,
            plan_id=plan_id,
            total_cny=total_cny,
            conversation_state=conv_val,
            draft_snapshot=copy.deepcopy(state.draft.model_dump(mode="json")),
            memory_snapshot=copy.deepcopy(memory_dump),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        bucket[node.node_id] = node
        self._heads[key] = node.node_id
        return node

    async def get_node(
        self, session_id: str, node_id: str, *, tenant_id: str
    ) -> SessionTreeNode | None:
        return self._nodes.get((tenant_id, session_id), {}).get(node_id)

    async def list_tree(self, session_id: str, *, tenant_id: str) -> dict[str, Any]:
        key = (tenant_id, session_id)
        bucket = self._nodes.get(key, {})
        nodes = [n.to_public_dict() for n in bucket.values()]
        return {
            "session_id": session_id,
            "head_node_id": self._heads.get(key),
            "node_count": len(nodes),
            "nodes": nodes,
        }

    async def checkout_into_state(
        self, state: Any, *, node_id: str, tenant_id: str
    ) -> SessionTreeNode:
        node = await self.get_node(state.session_id, node_id, tenant_id=tenant_id)
        if node is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"会话分支节点 {node_id} 不存在",
            )
        if node.subject_id and state.subject_id and node.subject_id != state.subject_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="无权切换到其他用户的会话节点",
            )
        draft_cls = type(state.draft)
        state.draft = draft_cls.model_validate(copy.deepcopy(node.draft_snapshot))
        state.memory = copy.deepcopy(node.memory_snapshot)
        state.turn = node.turn
        conv_cls = type(state.conversation_state)
        try:
            state.conversation_state = conv_cls(node.conversation_state)
        except Exception:  # noqa: BLE001
            pass
        self._heads[(tenant_id, state.session_id)] = node.node_id
        return node


class SqlSessionTreeStore(InMemorySessionTreeStore):
    """PostgreSQL 持久化的树状会话存储（同时维护进程内热缓存，DB 故障时优雅降级）。"""

    def __init__(self, engine: AsyncEngine) -> None:
        super().__init__()
        self._engine = engine
        self._db_ready = False

    async def ensure_schema(self) -> bool:
        try:
            async with self._engine.begin() as conn:
                await conn.execute(
                    text(
                        """
                        CREATE TABLE IF NOT EXISTS session_tree_nodes (
                            node_id VARCHAR(64) PRIMARY KEY,
                            session_id VARCHAR(64) NOT NULL,
                            tenant_id VARCHAR(64) NOT NULL,
                            subject_id VARCHAR(64) NOT NULL DEFAULT '',
                            parent_id VARCHAR(64),
                            domain VARCHAR(32) NOT NULL DEFAULT 'travel',
                            turn INTEGER NOT NULL DEFAULT 0,
                            user_text TEXT NOT NULL DEFAULT '',
                            assistant_preview TEXT NOT NULL DEFAULT '',
                            plan_id VARCHAR(64),
                            total_cny VARCHAR(64),
                            conversation_state VARCHAR(32) NOT NULL DEFAULT '',
                            draft_json TEXT NOT NULL,
                            memory_json TEXT NOT NULL,
                            created_at VARCHAR(64) NOT NULL
                        )
                        """
                    )
                )
                await conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS idx_session_tree_lookup "
                        "ON session_tree_nodes (tenant_id, session_id, created_at)"
                    )
                )
            self._db_ready = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_tree.sql_unavailable_degraded_to_memory", error=str(exc))
            self._db_ready = False
            return False

    async def record_turn(self, **kwargs: Any) -> SessionTreeNode:
        node = await super().record_turn(**kwargs)
        if not self._db_ready:
            return node
        try:
            async with self._engine.begin() as conn:
                await conn.execute(
                    text(
                        """
                        INSERT INTO session_tree_nodes (
                            node_id, session_id, tenant_id, subject_id, parent_id, domain,
                            turn, user_text, assistant_preview, plan_id, total_cny,
                            conversation_state, draft_json, memory_json, created_at
                        ) VALUES (
                            :node_id, :session_id, :tenant_id, :subject_id, :parent_id, :domain,
                            :turn, :user_text, :assistant_preview, :plan_id, :total_cny,
                            :conversation_state, :draft_json, :memory_json, :created_at
                        )
                        """
                    ),
                    {
                        "node_id": node.node_id,
                        "session_id": node.session_id,
                        "tenant_id": node.tenant_id,
                        "subject_id": node.subject_id,
                        "parent_id": node.parent_id,
                        "domain": node.domain,
                        "turn": node.turn,
                        "user_text": node.user_text,
                        "assistant_preview": node.assistant_preview,
                        "plan_id": node.plan_id,
                        "total_cny": node.total_cny,
                        "conversation_state": node.conversation_state,
                        "draft_json": json.dumps(node.draft_snapshot, ensure_ascii=False),
                        "memory_json": json.dumps(node.memory_snapshot, ensure_ascii=False),
                        "created_at": node.created_at,
                    },
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("session_tree.persist_failed", error=str(exc))
        return node


async def build_session_tree_store(engine: AsyncEngine | None) -> InMemorySessionTreeStore:
    if engine is not None:
        store = SqlSessionTreeStore(engine)
        await store.ensure_schema()
        return store
    return InMemorySessionTreeStore()


__all__ = [
    "InMemorySessionTreeStore",
    "SessionTreeNode",
    "SqlSessionTreeStore",
    "build_session_tree_store",
]
