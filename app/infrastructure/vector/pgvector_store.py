"""轻量化向量存储后端：PostgreSQL (pgvector / JSONB 兜底) 与进程内向量存储。

设计目标：
1. 默认生产部署仅依赖 `PostgreSQL + Redis + App` 三个容器，免去中小规模业务维护
   `Milvus + etcd + MinIO` 的高内存与高运维成本；
2. 本地开发/单测在无外部数据库时可无缝退化到 `InMemoryDocumentStore` / `InMemoryVectorClient`；
3. 与原有 `MilvusDocumentStore` 和 `MilvusVectorClient` 保持完整接口兼容，
   百万级以上规模只需配置 `VECTOR_BACKEND=milvus` 并启用 `--profile milvus` 即可切换。
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.config import settings
from app.core.logging import get_logger
from app.domain.schemas import DocumentStatus

logger = get_logger(__name__)

COLLECTION_NAME = "travel_knowledge"


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _inner_product(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


# --------------------------------------------------------------------------- 进程内轻量后端（开发/单测/降级兜底）


@dataclass
class InMemoryDocumentStore:
    """进程内知识库向量存储，接口完全兼容 MilvusDocumentStore / PgDocumentStore。"""

    collection_name: str = COLLECTION_NAME
    embedding_dim: int = field(default_factory=lambda: settings.embedding_dim)
    _docs: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)
    _connected: bool = field(default=True, init=False)

    @property
    def backend_name(self) -> str:
        return "memory"

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        self._connected = True
        return True

    async def ensure_schema(self) -> bool:
        self._connected = True
        return True

    def insert_vector(
        self,
        doc_id: str,
        title: str,
        doc_type: str,
        content: str,
        vector: list[float],
        *,
        tenant_id: str = "default",
        status: str = DocumentStatus.DRAFT.value,
        policy_version: str = "",
        effective_from: str = "",
    ) -> None:
        if len(vector) != self.embedding_dim:
            raise RuntimeError(f"向量维度 {len(vector)} 与定义 {self.embedding_dim} 不一致")
        self._docs[doc_id] = {
            "id": doc_id,
            "tenant_id": tenant_id[:64],
            "title": title[:512],
            "doc_type": doc_type[:32],
            "status": status[:16],
            "policy_version": policy_version[:64],
            "effective_from": effective_from[:16],
            "content": content[:65530],
            "embedding": list(vector),
        }

    async def ainsert_vector(self, *args: Any, **kwargs: Any) -> None:
        self.insert_vector(*args, **kwargs)

    def set_status(self, doc_id: str, status: str, *, tenant_id: str = "default") -> bool:
        doc = self._docs.get(doc_id)
        if doc is None or doc.get("tenant_id") != tenant_id:
            return False
        doc["status"] = status[:16]
        return True

    async def aset_status(self, doc_id: str, status: str, *, tenant_id: str = "default") -> bool:
        return self.set_status(doc_id, status, tenant_id=tenant_id)

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        *,
        tenant_id: str | None = None,
        statuses: tuple[str, ...] = (DocumentStatus.ACTIVE.value,),
    ) -> list[dict[str, Any]]:
        scored: list[tuple[float, dict[str, Any]]] = []
        allowed = set(statuses) if statuses else None
        for doc in self._docs.values():
            if allowed is not None and doc["status"] not in allowed:
                continue
            if tenant_id is not None and doc["tenant_id"] != tenant_id:
                continue
            score = _cosine_similarity(vector, doc["embedding"])
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "id": doc["id"],
                "score": round(score, 6),
                "title": doc["title"],
                "doc_type": doc["doc_type"],
                "status": doc["status"],
                "policy_version": doc["policy_version"],
                "content": str(doc["content"])[:2000],
            }
            for score, doc in scored[:top_k]
        ]

    async def asearch(
        self,
        vector: list[float],
        top_k: int = 5,
        *,
        tenant_id: str | None = None,
        statuses: tuple[str, ...] = (DocumentStatus.ACTIVE.value,),
    ) -> list[dict[str, Any]]:
        return self.search(vector, top_k=top_k, tenant_id=tenant_id, statuses=statuses)


class InMemoryVectorClient:
    """进程内长期记忆向量客户端，兼容 `MilvusVectorClient` 的 `insert_rows` / `search_vectors`。"""

    def __init__(self, *, collection_name: str = "travel_memory") -> None:
        self._collection_name = collection_name
        self._rows: dict[str, dict[str, Any]] = {}

    async def insert_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        field_order: Sequence[str] = (),
    ) -> None:
        _ = field_order
        for row in rows:
            key = str(row.get("chunk_id") or row.get("id") or len(self._rows))
            self._rows[key] = dict(row)

    async def insert_vectors(
        self,
        embeddings: list[list[float]],
        texts: list[str],
        chunk_ids: list[str],
        intents: list[str] | None = None,
    ) -> None:
        intents = intents or [""] * len(texts)
        for cid, txt, intent, emb in zip(chunk_ids, texts, intents, embeddings):
            self._rows[cid] = {
                "chunk_id": cid,
                "text": txt,
                "intent": intent,
                "embedding": list(emb),
            }

    async def search_vectors(
        self,
        query_vector: list[float],
        *,
        top_k: int = 10,
        intent_filter: str | None = None,
        output_fields: list[str] | None = None,
        expr: str | None = None,
    ) -> list[dict[str, Any]]:
        pred = _parse_ltm_expr(expr)
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in self._rows.values():
            if intent_filter and row.get("intent") != intent_filter:
                continue
            if not pred(row):
                continue
            score = _inner_product(query_vector, row.get("embedding") or [])
            scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        fields = output_fields or ["chunk_id", "text", "intent"]
        results: list[dict[str, Any]] = []
        for score, row in scored[:top_k]:
            out: dict[str, Any] = {
                "id": row.get("chunk_id") or row.get("id"),
                "text": row.get("text", ""),
                "score": float(score),
            }
            for f in fields:
                if f not in {"text"}:
                    out[f] = row.get(f)
            results.append(out)
        return results


# --------------------------------------------------------------------------- PostgreSQL + pgvector 后端


class PgDocumentStore:
    """基于 PostgreSQL (`pgvector` 优先，缺失插件时自动退化为 JSONB 余弦检索) 的知识库存储。"""

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        collection_name: str = COLLECTION_NAME,
        embedding_dim: int | None = None,
    ) -> None:
        self._engine = engine
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim or settings.embedding_dim
        self._connected = False
        self._use_pgvector = False

    @property
    def backend_name(self) -> str:
        return "pgvector" if self._use_pgvector else "postgres_jsonb"

    @property
    def connected(self) -> bool:
        return self._connected

    async def ensure_schema(self) -> bool:
        try:
            async with self._engine.begin() as conn:
                try:
                    await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                    self._use_pgvector = True
                except Exception:  # noqa: BLE001
                    self._use_pgvector = False
            async with self._engine.begin() as conn:
                if self._use_pgvector:
                    await conn.execute(
                        text(
                            f"""
                            CREATE TABLE IF NOT EXISTS knowledge_documents (
                                id VARCHAR(64) PRIMARY KEY,
                                tenant_id VARCHAR(64) NOT NULL,
                                title VARCHAR(512) NOT NULL,
                                doc_type VARCHAR(32) NOT NULL,
                                status VARCHAR(16) NOT NULL,
                                policy_version VARCHAR(64) NOT NULL DEFAULT '',
                                effective_from VARCHAR(16) NOT NULL DEFAULT '',
                                content TEXT NOT NULL,
                                embedding vector({int(self.embedding_dim)}) NOT NULL,
                                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                            )
                            """
                        )
                    )
                else:
                    await conn.execute(
                        text(
                            """
                            CREATE TABLE IF NOT EXISTS knowledge_documents (
                                id VARCHAR(64) PRIMARY KEY,
                                tenant_id VARCHAR(64) NOT NULL,
                                title VARCHAR(512) NOT NULL,
                                doc_type VARCHAR(32) NOT NULL,
                                status VARCHAR(16) NOT NULL,
                                policy_version VARCHAR(64) NOT NULL DEFAULT '',
                                effective_from VARCHAR(16) NOT NULL DEFAULT '',
                                content TEXT NOT NULL,
                                embedding_json TEXT NOT NULL,
                                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                            )
                            """
                        )
                    )
                await conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS idx_knowledge_tenant_status "
                        "ON knowledge_documents (tenant_id, status)"
                    )
                )
            self._connected = True
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("pgvector.ensure_schema_failed", error=str(exc))
            self._connected = False
            return False

    async def ainsert_vector(
        self,
        doc_id: str,
        title: str,
        doc_type: str,
        content: str,
        vector: list[float],
        *,
        tenant_id: str = "default",
        status: str = DocumentStatus.DRAFT.value,
        policy_version: str = "",
        effective_from: str = "",
    ) -> None:
        if not self._connected:
            raise RuntimeError("PgDocumentStore not connected")
        if len(vector) != self.embedding_dim:
            raise RuntimeError(f"向量维度 {len(vector)} 与定义 {self.embedding_dim} 不一致")
        vec_literal = "[" + ",".join(f"{float(v):.8f}" for v in vector) + "]"
        params = {
            "id": doc_id,
            "tenant_id": tenant_id[:64],
            "title": title[:512],
            "doc_type": doc_type[:32],
            "status": status[:16],
            "policy_version": policy_version[:64],
            "effective_from": effective_from[:16],
            "content": content[:65530],
            "vec": vec_literal,
        }
        async with self._engine.begin() as conn:
            if self._use_pgvector:
                await conn.execute(
                    text(
                        """
                        INSERT INTO knowledge_documents
                            (id, tenant_id, title, doc_type, status, policy_version, effective_from, content, embedding)
                        VALUES
                            (:id, :tenant_id, :title, :doc_type, :status, :policy_version, :effective_from, :content, CAST(:vec AS vector))
                        ON CONFLICT (id) DO UPDATE SET
                            status = EXCLUDED.status,
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding
                        """
                    ),
                    params,
                )
            else:
                await conn.execute(
                    text(
                        """
                        INSERT INTO knowledge_documents
                            (id, tenant_id, title, doc_type, status, policy_version, effective_from, content, embedding_json)
                        VALUES
                            (:id, :tenant_id, :title, :doc_type, :status, :policy_version, :effective_from, :content, :vec)
                        ON CONFLICT (id) DO UPDATE SET
                            status = EXCLUDED.status,
                            content = EXCLUDED.content,
                            embedding_json = EXCLUDED.embedding_json
                        """
                    ),
                    params,
                )

    async def aset_status(self, doc_id: str, status: str, *, tenant_id: str = "default") -> bool:
        if not self._connected:
            raise RuntimeError("PgDocumentStore not connected")
        async with self._engine.begin() as conn:
            res = await conn.execute(
                text(
                    "UPDATE knowledge_documents SET status = :status "
                    "WHERE id = :id AND tenant_id = :tenant_id"
                ),
                {"id": doc_id, "status": status[:16], "tenant_id": tenant_id},
            )
            return bool(res.rowcount and res.rowcount > 0)

    async def asearch(
        self,
        vector: list[float],
        top_k: int = 5,
        *,
        tenant_id: str | None = None,
        statuses: tuple[str, ...] = (DocumentStatus.ACTIVE.value,),
    ) -> list[dict[str, Any]]:
        if not self._connected:
            return []
        where = ["1=1"]
        params: dict[str, Any] = {"top_k": int(top_k)}
        if tenant_id is not None:
            where.append("tenant_id = :tenant_id")
            params["tenant_id"] = tenant_id
        if statuses:
            placeholders = []
            for idx, st in enumerate(statuses):
                key = f"st_{idx}"
                placeholders.append(f":{key}")
                params[key] = st
            where.append(f"status IN ({', '.join(placeholders)})")
        where_sql = " AND ".join(where)

        async with self._engine.connect() as conn:
            if self._use_pgvector:
                params["vec"] = "[" + ",".join(f"{float(v):.8f}" for v in vector) + "]"
                rows = (
                    await conn.execute(
                        text(
                            f"""
                            SELECT id, title, doc_type, status, policy_version, content,
                                   1 - (embedding <=> CAST(:vec AS vector)) AS score
                            FROM knowledge_documents
                            WHERE {where_sql}
                            ORDER BY embedding <=> CAST(:vec AS vector)
                            LIMIT :top_k
                            """
                        ),
                        params,
                    )
                ).mappings().all()
                return [
                    {
                        "id": r["id"],
                        "score": float(r["score"] or 0.0),
                        "title": r["title"],
                        "doc_type": r["doc_type"],
                        "status": r["status"],
                        "policy_version": r["policy_version"],
                        "content": str(r["content"] or "")[:2000],
                    }
                    for r in rows
                ]

            rows = (
                await conn.execute(
                    text(
                        f"""
                        SELECT id, title, doc_type, status, policy_version, content, embedding_json
                        FROM knowledge_documents
                        WHERE {where_sql}
                        """
                    ),
                    {k: v for k, v in params.items() if k != "top_k"},
                )
            ).mappings().all()
            scored = []
            for r in rows:
                emb = json.loads(r["embedding_json"] or "[]")
                scored.append((_cosine_similarity(vector, emb), r))
            scored.sort(key=lambda item: item[0], reverse=True)
            return [
                {
                    "id": r["id"],
                    "score": float(score),
                    "title": r["title"],
                    "doc_type": r["doc_type"],
                    "status": r["status"],
                    "policy_version": r["policy_version"],
                    "content": str(r["content"] or "")[:2000],
                }
                for score, r in scored[:top_k]
            ]


class PgVectorClient:
    """基于 PostgreSQL (`pgvector` / JSONB 兜底) 的 L4 长期记忆存储客户端。"""

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        collection_name: str = "travel_memory",
        embedding_dim: int | None = None,
    ) -> None:
        self._engine = engine
        self._collection_name = collection_name
        self._dim = embedding_dim or settings.embedding_dim
        self._use_pgvector = False

    async def ensure_schema(self) -> bool:
        try:
            async with self._engine.begin() as conn:
                try:
                    await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                    self._use_pgvector = True
                except Exception:  # noqa: BLE001
                    self._use_pgvector = False
            async with self._engine.begin() as conn:
                if self._use_pgvector:
                    await conn.execute(
                        text(
                            f"""
                            CREATE TABLE IF NOT EXISTS ltm_memories (
                                chunk_id VARCHAR(64) PRIMARY KEY,
                                tenant_id VARCHAR(64) NOT NULL,
                                subject_id VARCHAR(64) NOT NULL DEFAULT '',
                                text TEXT NOT NULL,
                                intent VARCHAR(32) NOT NULL DEFAULT '',
                                policy_version VARCHAR(64) NOT NULL DEFAULT '',
                                expires_at_ts BIGINT NOT NULL DEFAULT 0,
                                embedding vector({int(self._dim)}) NOT NULL
                            )
                            """
                        )
                    )
                else:
                    await conn.execute(
                        text(
                            """
                            CREATE TABLE IF NOT EXISTS ltm_memories (
                                chunk_id VARCHAR(64) PRIMARY KEY,
                                tenant_id VARCHAR(64) NOT NULL,
                                subject_id VARCHAR(64) NOT NULL DEFAULT '',
                                text TEXT NOT NULL,
                                intent VARCHAR(32) NOT NULL DEFAULT '',
                                policy_version VARCHAR(64) NOT NULL DEFAULT '',
                                expires_at_ts BIGINT NOT NULL DEFAULT 0,
                                embedding_json TEXT NOT NULL
                            )
                            """
                        )
                    )
                await conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS idx_ltm_tenant_subject "
                        "ON ltm_memories (tenant_id, subject_id, expires_at_ts)"
                    )
                )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("pgvector.ltm_schema_failed", error=str(exc))
            return False

    async def insert_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        field_order: Sequence[str] = (),
    ) -> None:
        _ = field_order
        if not rows:
            return
        async with self._engine.begin() as conn:
            for row in rows:
                vec = row.get("embedding") or []
                vec_str = "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"
                params = {
                    "chunk_id": str(row.get("chunk_id") or ""),
                    "tenant_id": str(row.get("tenant_id") or ""),
                    "subject_id": str(row.get("subject_id") or ""),
                    "text": str(row.get("text") or ""),
                    "intent": str(row.get("intent") or ""),
                    "policy_version": str(row.get("policy_version") or ""),
                    "expires_at_ts": int(row.get("expires_at_ts") or 0),
                    "vec": vec_str,
                }
                if self._use_pgvector:
                    await conn.execute(
                        text(
                            """
                            INSERT INTO ltm_memories
                                (chunk_id, tenant_id, subject_id, text, intent, policy_version, expires_at_ts, embedding)
                            VALUES
                                (:chunk_id, :tenant_id, :subject_id, :text, :intent, :policy_version, :expires_at_ts, CAST(:vec AS vector))
                            ON CONFLICT (chunk_id) DO UPDATE SET
                                text = EXCLUDED.text,
                                expires_at_ts = EXCLUDED.expires_at_ts,
                                policy_version = EXCLUDED.policy_version,
                                embedding = EXCLUDED.embedding
                            """
                        ),
                        params,
                    )
                else:
                    await conn.execute(
                        text(
                            """
                            INSERT INTO ltm_memories
                                (chunk_id, tenant_id, subject_id, text, intent, policy_version, expires_at_ts, embedding_json)
                            VALUES
                                (:chunk_id, :tenant_id, :subject_id, :text, :intent, :policy_version, :expires_at_ts, :vec)
                            ON CONFLICT (chunk_id) DO UPDATE SET
                                text = EXCLUDED.text,
                                expires_at_ts = EXCLUDED.expires_at_ts,
                                policy_version = EXCLUDED.policy_version,
                                embedding_json = EXCLUDED.embedding_json
                            """
                        ),
                        params,
                    )

    async def search_vectors(
        self,
        query_vector: list[float],
        *,
        top_k: int = 10,
        intent_filter: str | None = None,
        output_fields: list[str] | None = None,
        expr: str | None = None,
    ) -> list[dict[str, Any]]:
        _ = output_fields
        filters = _extract_ltm_filters(expr)
        where = ["1=1"]
        params: dict[str, Any] = {"top_k": int(top_k)}
        if intent_filter:
            where.append("intent = :intent")
            params["intent"] = intent_filter
        if filters.get("tenant_id") is not None:
            where.append("tenant_id = :tenant_id")
            params["tenant_id"] = filters["tenant_id"]
        if filters.get("subject_id"):
            where.append("(subject_id = :subject_id OR subject_id = '')")
            params["subject_id"] = filters["subject_id"]
        if filters.get("expires_gt") is not None:
            where.append("expires_at_ts > :expires_gt")
            params["expires_gt"] = int(filters["expires_gt"])
        if filters.get("policy_version") is not None:
            where.append("policy_version = :policy_version")
            params["policy_version"] = filters["policy_version"]
        where_sql = " AND ".join(where)

        async with self._engine.connect() as conn:
            if self._use_pgvector:
                params["vec"] = "[" + ",".join(f"{float(v):.8f}" for v in query_vector) + "]"
                rows = (
                    await conn.execute(
                        text(
                            f"""
                            SELECT chunk_id, tenant_id, subject_id, text, intent, policy_version, expires_at_ts,
                                   (embedding <#> CAST(:vec AS vector)) * -1 AS score
                            FROM ltm_memories
                            WHERE {where_sql}
                            ORDER BY embedding <#> CAST(:vec AS vector)
                            LIMIT :top_k
                            """
                        ),
                        params,
                    )
                ).mappings().all()
                return [
                    {
                        "id": r["chunk_id"],
                        "chunk_id": r["chunk_id"],
                        "tenant_id": r["tenant_id"],
                        "subject_id": r["subject_id"],
                        "text": r["text"],
                        "intent": r["intent"],
                        "policy_version": r["policy_version"],
                        "score": float(r["score"] or 0.0),
                    }
                    for r in rows
                ]

            rows = (
                await conn.execute(
                    text(
                        f"""
                        SELECT chunk_id, tenant_id, subject_id, text, intent, policy_version, embedding_json
                        FROM ltm_memories
                        WHERE {where_sql}
                        """
                    ),
                    {k: v for k, v in params.items() if k != "top_k"},
                )
            ).mappings().all()
            scored = []
            for r in rows:
                emb = json.loads(r["embedding_json"] or "[]")
                scored.append((_inner_product(query_vector, emb), r))
            scored.sort(key=lambda item: item[0], reverse=True)
            return [
                {
                    "id": r["chunk_id"],
                    "chunk_id": r["chunk_id"],
                    "tenant_id": r["tenant_id"],
                    "subject_id": r["subject_id"],
                    "text": r["text"],
                    "intent": r["intent"],
                    "policy_version": r["policy_version"],
                    "score": float(score),
                }
                for score, r in scored[:top_k]
            ]


class VectorKnowledgeSearch:
    """兼容任意 DocumentStore（PgDocumentStore / InMemoryDocumentStore / MilvusDocumentStore）的知识检索器。"""

    def __init__(self, store: Any, embedder: Any) -> None:
        self._store = store
        self._embedder = embedder

    async def search_active(
        self, query: str, *, top_k: int, tenant_id: str
    ) -> list[dict[str, Any]]:
        if not getattr(self._store, "connected", False):
            return []
        vector = await self._embedder.embed_text(query)
        if hasattr(self._store, "asearch"):
            return await self._store.asearch(
                vector,
                top_k=top_k,
                tenant_id=tenant_id,
                statuses=(DocumentStatus.ACTIVE.value,),
            )
        return self._store.search(
            vector,
            top_k=top_k,
            tenant_id=tenant_id,
            statuses=(DocumentStatus.ACTIVE.value,),
        )


def _extract_ltm_filters(expr: str | None) -> dict[str, Any]:
    if not expr:
        return {}
    out: dict[str, Any] = {}
    if m := re.search(r'tenant_id\s*==\s*"([^"]*)"', expr):
        out["tenant_id"] = m.group(1)
    if m := re.search(r'subject_id\s*==\s*"([^"]+)"', expr):
        out["subject_id"] = m.group(1)
    if m := re.search(r"expires_at_ts\s*>\s*(\d+)", expr):
        out["expires_gt"] = int(m.group(1))
    if m := re.search(r'policy_version\s*==\s*"([^"]*)"', expr):
        out["policy_version"] = m.group(1)
    return out


def _parse_ltm_expr(expr: str | None):
    filters = _extract_ltm_filters(expr)

    def _match(row: dict[str, Any]) -> bool:
        if "tenant_id" in filters and row.get("tenant_id") != filters["tenant_id"]:
            return False
        if "subject_id" in filters:
            sub = row.get("subject_id", "")
            if sub not in {filters["subject_id"], ""}:
                return False
        if "expires_gt" in filters:
            exp = int(row.get("expires_at_ts") or (int(time.time()) + 1))
            if exp <= filters["expires_gt"]:
                return False
        if "policy_version" in filters and row.get("policy_version") != filters["policy_version"]:
            return False
        return True

    return _match


async def build_vector_stores(
    engine: AsyncEngine | None,
) -> tuple[Any, Any]:
    """根据 `settings.vector_backend` 初始化 (document_store, ltm_vector_client)。

    默认 `pgvector`：优先走 PostgreSQL，若本地未启动 PG 则自动优雅降级为进程内 `memory` 后端，
    保证开发态零外部依赖也能跑通 RAG 文档入库与 L4 偏好召回。
    """
    backend = settings.vector_backend.lower().strip()
    if backend == "milvus":
        from app.infrastructure.vector.milvus_client import (
            MilvusVectorClient,
            ensure_memory_collection,
        )
        from app.services.milvus_store import get_milvus_store

        doc_store = get_milvus_store()
        doc_store.connect()
        ltm_client = None
        if doc_store.connected and ensure_memory_collection(
            host=settings.milvus_host,
            port=settings.milvus_port,
            name=settings.ltm_collection,
            dim=settings.embedding_dim,
        ):
            ltm_client = MilvusVectorClient(
                host=settings.milvus_host,
                port=settings.milvus_port,
                collection_name=settings.ltm_collection,
            )
        return doc_store, ltm_client

    if backend == "pgvector" and engine is not None:
        pg_docs = PgDocumentStore(engine, embedding_dim=settings.embedding_dim)
        pg_ltm = PgVectorClient(
            engine,
            collection_name=settings.ltm_collection,
            embedding_dim=settings.embedding_dim,
        )
        docs_ok = await pg_docs.ensure_schema()
        ltm_ok = await pg_ltm.ensure_schema()
        if docs_ok and ltm_ok:
            logger.info("vector.backend_ready", backend=pg_docs.backend_name)
            return pg_docs, pg_ltm
        logger.warning("vector.pgvector_unavailable_degraded_to_memory")

    mem_docs = InMemoryDocumentStore(embedding_dim=settings.embedding_dim)
    mem_ltm = InMemoryVectorClient(collection_name=settings.ltm_collection)
    logger.info("vector.backend_ready", backend="memory")
    return mem_docs, mem_ltm


__all__ = [
    "InMemoryDocumentStore",
    "InMemoryVectorClient",
    "PgDocumentStore",
    "PgVectorClient",
    "VectorKnowledgeSearch",
    "build_vector_stores",
]
