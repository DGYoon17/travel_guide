"""双层消息管线：`AgentEnvelope[]` → `transform_context()` → `convert_to_llm()` → `Message[]`。

解决的核心工程痛点：
1. **UI/业务消息与模型消息解耦**：会话流中可携带 `ui_hint`、`approval_notice`、`audit_marker`
   等仅供前端或状态机消费的扩展消息，`convert_to_llm()` 在发往模型前统一过滤并映射为标准角色；
2. **大工具输出自动引用卸载（Artifact Offload）**：MCP 车次/航班查询或商品检索可能一次返回数千字符 JSON，
   直接在多轮历史里重放会迅速撑爆上下文窗口。`transform_context()` 将超长工具输出存入
   `ArtifactStore`，向模型仅暴露前段摘要 + 句柄 `artifact://<ref>`，大幅降低长对话 Token 消耗；
3. **原子消息组完整性保护**：继承 `ShortTermMemory` 的完整组过滤，杜绝孤立 `tool_call_id` 触发 400。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from app.config import settings
from app.core.memory.short_term import ShortTermMemory, StoredMessage
from app.core.tools.spec import ToolContext

EnvelopeKind = str  # "system" | "user" | "assistant" | "tool" | "ui_hint" | "internal_event"
TransformHook = Callable[["list[AgentEnvelope]", ToolContext], Awaitable["list[AgentEnvelope]"] | "list[AgentEnvelope]"]


@dataclass
class AgentEnvelope:
    """应用态扩展消息信封（对应 pi-agent 的 AgentMessage）。"""

    kind: EnvelopeKind
    role: str
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turn: int = 0
    artifact_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class InMemoryArtifactStore:
    """工具大输出引用卸载仓库（进程内实现，生产可替换为 Redis / S3）。"""

    def __init__(self, *, max_entries: int = 512) -> None:
        self._max_entries = max_entries
        self._items: dict[str, str] = {}

    def put(self, session_id: str, call_id: str, content: str) -> str:
        digest = hashlib.sha1(f"{session_id}:{call_id}:{len(content)}".encode()).hexdigest()[:12]
        ref = f"art_{digest}"
        if len(self._items) >= self._max_entries:
            oldest = next(iter(self._items))
            self._items.pop(oldest, None)
        self._items[ref] = content
        return ref

    def get(self, ref: str) -> str | None:
        return self._items.get(ref)

    def __len__(self) -> int:
        return len(self._items)


class ContextPipeline:
    """执行 `AgentEnvelope[] -> transform_context() -> convert_to_llm() -> list[dict]`。"""

    def __init__(
        self,
        *,
        artifact_store: InMemoryArtifactStore | None = None,
        offload_char_threshold: int | None = None,
        preview_head_chars: int = 900,
        preview_tail_chars: int = 300,
        extra_transforms: list[TransformHook] | None = None,
    ) -> None:
        self.artifacts = artifact_store or InMemoryArtifactStore()
        # 中文约 1.5~2 字符/token，阈值从配置派生。
        default_chars = max(600, settings.context_tool_offload_tokens * 2)
        self._threshold = (
            offload_char_threshold if offload_char_threshold is not None else default_chars
        )
        self._head = preview_head_chars
        self._tail = preview_tail_chars
        self._extra_transforms = list(extra_transforms or [])
        self.offloaded_count = 0

    @staticmethod
    def from_memory(
        system_prompt: str,
        memory: ShortTermMemory,
        extra_envelopes: list[AgentEnvelope] | None = None,
    ) -> list[AgentEnvelope]:
        envelopes: list[AgentEnvelope] = [
            AgentEnvelope(kind="system", role="system", content=system_prompt)
        ]
        for raw in memory.as_messages():
            role = str(raw.get("role") or "user")
            envelopes.append(
                AgentEnvelope(
                    kind=role,
                    role=role,
                    content=str(raw.get("content") or ""),
                    name=raw.get("name"),
                    tool_call_id=raw.get("tool_call_id"),
                    tool_calls=list(raw.get("tool_calls") or []),
                )
            )
        if extra_envelopes:
            envelopes.extend(extra_envelopes)
        return envelopes

    async def transform_context(
        self, envelopes: list[AgentEnvelope], ctx: ToolContext
    ) -> list[AgentEnvelope]:
        """在送入模型前对历史消息做无损裁剪、大工具结果卸载与自定义 Hook 变换。"""
        # 最新一轮（列表尾部连续的 tool 消息）保留更多细节，历史轮次的超长 tool 输出优先卸载摘要化。
        last_assistant_idx = -1
        for idx in range(len(envelopes) - 1, -1, -1):
            if envelopes[idx].role == "assistant" and envelopes[idx].tool_calls:
                last_assistant_idx = idx
                break

        transformed: list[AgentEnvelope] = []
        for idx, env in enumerate(envelopes):
            is_historical_tool = env.role == "tool" and (
                last_assistant_idx == -1 or idx < last_assistant_idx
            )
            # 对历史超长工具输出执行严格阈值卸载；对当轮极端超长输出（2 倍阈值）同样保护上下文上限。
            limit = self._threshold if is_historical_tool else self._threshold * 2
            if env.role == "tool" and len(env.content) > limit:
                ref = self.artifacts.put(
                    ctx.session_id, env.tool_call_id or f"idx_{idx}", env.content
                )
                self.offloaded_count += 1
                head = env.content[: self._head]
                tail = env.content[-self._tail :] if self._tail > 0 else ""
                omitted = len(env.content) - len(head) - len(tail)
                compact_text = (
                    f"{head}\n"
                    f"...[已卸载 {max(0, omitted)} 字符至 artifact://{ref}，核心要素已写入草稿快照]...\n"
                    f"{tail}"
                )
                transformed.append(
                    AgentEnvelope(
                        kind=env.kind,
                        role=env.role,
                        content=compact_text,
                        name=env.name,
                        tool_call_id=env.tool_call_id,
                        tool_calls=env.tool_calls,
                        turn=env.turn,
                        artifact_ref=ref,
                        metadata=dict(env.metadata),
                    )
                )
            else:
                transformed.append(env)

        for hook in self._extra_transforms:
            res = hook(transformed, ctx)
            if hasattr(res, "__await__"):
                transformed = await res  # type: ignore[assignment]
            else:
                transformed = res  # type: ignore[assignment]
        return transformed

    @staticmethod
    def convert_to_llm(envelopes: list[AgentEnvelope]) -> list[dict[str, Any]]:
        """过滤非模型态消息（如 `ui_hint` / `internal_event`），转换为标准 OpenAI 兼容结构。"""
        messages: list[dict[str, Any]] = []
        for env in envelopes:
            if env.kind in {"ui_hint", "internal_event"}:
                continue
            if env.role not in {"system", "user", "assistant", "tool"}:
                continue
            msg: dict[str, Any] = {"role": env.role, "content": env.content}
            if env.name:
                msg["name"] = env.name
            if env.tool_call_id:
                msg["tool_call_id"] = env.tool_call_id
            if env.tool_calls:
                msg["tool_calls"] = env.tool_calls
            messages.append(msg)
        return messages

    async def build_messages(
        self,
        *,
        system_prompt: str,
        memory: ShortTermMemory,
        ctx: ToolContext,
        extra_envelopes: list[AgentEnvelope] | None = None,
    ) -> list[dict[str, Any]]:
        raw = self.from_memory(system_prompt, memory, extra_envelopes=extra_envelopes)
        transformed = await self.transform_context(raw, ctx)
        return self.convert_to_llm(transformed)
