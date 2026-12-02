"""运行期控制队列：Steering（执行中途安全边界纠偏）与 FollowUp（收敛后自动续接）。

借鉴 `pi-agent-core` 的 `steering` / `followUp` 双队列机制：
- 工具（例如慢速 12306 / 高德 / 航班 MCP 查询）正在执行时，用户发来的补充约束不暴力 kill 正在运行的协程，
  而是进入 `SteeringQueue`；当前工具刚结束、下一轮工具或 LLM 推理开始前，由 `AgentRuntime` 在安全边界原子排空并注入上下文。
- 支持 Redis 列表（多副本共享）与进程内队列（单机/单测零依赖）两种实现。
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class InMemorySteeringQueue:
    """进程内 Steering & FollowUp 队列。"""

    def __init__(self, *, max_per_session: int = 16) -> None:
        self._max = max_per_session
        self._steering: dict[tuple[str, str], deque[str]] = defaultdict(deque)
        self._followup: dict[tuple[str, str], deque[str]] = defaultdict(deque)

    async def push(
        self,
        session_id: str,
        message: str,
        *,
        tenant_id: str = "default",
        mode: str = "steer",
    ) -> int:
        cleaned = message.strip()
        if not cleaned:
            return 0
        key = (tenant_id, session_id)
        target = self._followup[key] if mode == "followup" else self._steering[key]
        if len(target) >= self._max:
            target.popleft()
        target.append(cleaned)
        return len(target)

    async def drain(
        self,
        session_id: str,
        *,
        tenant_id: str = "default",
        one_at_a_time: bool = False,
    ) -> list[str]:
        key = (tenant_id, session_id)
        q = self._steering.get(key)
        if not q:
            return []
        if one_at_a_time:
            return [q.popleft()]
        items = list(q)
        q.clear()
        return items

    async def pop_followup(self, session_id: str, *, tenant_id: str = "default") -> str | None:
        q = self._followup.get((tenant_id, session_id))
        if not q:
            return None
        return q.popleft()


class RedisSteeringQueue:
    """基于 Redis List 的多副本共享 Steering & FollowUp 队列（故障自动退化到内存）。"""

    def __init__(self, redis_client: Any, *, ttl_seconds: int | None = None) -> None:
        self._redis = redis_client
        self._ttl = ttl_seconds or settings.session_ttl_seconds
        self._fallback = InMemorySteeringQueue()

    @staticmethod
    def _key(tenant_id: str, session_id: str, mode: str) -> str:
        return f"agent:{mode}:{tenant_id}:{session_id}"

    async def push(
        self,
        session_id: str,
        message: str,
        *,
        tenant_id: str = "default",
        mode: str = "steer",
    ) -> int:
        cleaned = message.strip()
        if not cleaned:
            return 0
        if self._redis is None:
            return await self._fallback.push(
                session_id, cleaned, tenant_id=tenant_id, mode=mode
            )
        key = self._key(tenant_id, session_id, "followup" if mode == "followup" else "steer")
        try:
            length = await self._redis.rpush(key, cleaned)
            await self._redis.expire(key, self._ttl)
            return int(length)
        except Exception as exc:  # noqa: BLE001
            logger.warning("steering.redis_push_failed", error=str(exc))
            return await self._fallback.push(
                session_id, cleaned, tenant_id=tenant_id, mode=mode
            )

    async def drain(
        self,
        session_id: str,
        *,
        tenant_id: str = "default",
        one_at_a_time: bool = False,
    ) -> list[str]:
        if self._redis is None:
            return await self._fallback.drain(
                session_id, tenant_id=tenant_id, one_at_a_time=one_at_a_time
            )
        key = self._key(tenant_id, session_id, "steer")
        try:
            if one_at_a_time:
                item = await self._redis.lpop(key)
                return [str(item)] if item else []
            items: list[str] = []
            while True:
                item = await self._redis.lpop(key)
                if item is None:
                    break
                items.append(str(item))
            return items
        except Exception as exc:  # noqa: BLE001
            logger.warning("steering.redis_drain_failed", error=str(exc))
            return await self._fallback.drain(
                session_id, tenant_id=tenant_id, one_at_a_time=one_at_a_time
            )

    async def pop_followup(self, session_id: str, *, tenant_id: str = "default") -> str | None:
        if self._redis is None:
            return await self._fallback.pop_followup(session_id, tenant_id=tenant_id)
        key = self._key(tenant_id, session_id, "followup")
        try:
            item = await self._redis.lpop(key)
            return str(item) if item else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("steering.redis_followup_failed", error=str(exc))
            return await self._fallback.pop_followup(session_id, tenant_id=tenant_id)


def build_steering_queue(redis_client: Any | None = None) -> InMemorySteeringQueue | RedisSteeringQueue:
    if redis_client is not None:
        return RedisSteeringQueue(redis_client)
    return InMemorySteeringQueue()


__all__ = [
    "InMemorySteeringQueue",
    "RedisSteeringQueue",
    "build_steering_queue",
]
