from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

import redis.asyncio as redis
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.agent.orchestrator import ProcurementOrchestrator
from app.agent.travel_orchestrator import TravelOrchestrator
from app.api.routes import approvals as approval_routes
from app.api.routes import chat as chat_routes
from app.api.routes import documents as documents_routes
from app.api.routes import health as health_routes
from app.api.routes import observability as observability_routes
from app.api.routes import sessions as sessions_routes
from app.api.routes import skills as skills_routes
from app.config import settings
from app.core.agent.router import AgentRouter, BaselineRouter
from app.core.context.pipeline import ContextPipeline
from app.core.harness.confirmation import build_confirmation_store, build_idempotency_store
from app.core.intent.recognizer import IntentRecognizer
from app.core.intent.travel import TravelIntentRecognizer
from app.core.logging import configure_logging, get_logger
from app.core.memory.audit import InMemoryAuditLog, NullAuditLog
from app.core.memory.profile import ClaimsProfileProvider
from app.core.memory.session_store import build_session_store
from app.core.memory.session_tree import build_session_tree_store
from app.core.memory.summary import MemorySummarizer
from app.core.memory.travel_memory import TenantLongTermMemory
from app.core.memory.travel_session import build_travel_session_store
from app.core.runtime.queues import build_steering_queue
from app.core.security.auth import StaticTokenResolver
from app.core.skills.registry import SkillRegistry
from app.core.tools.builtin import build_default_registry
from app.core.tools.travel_builtin import build_travel_registry
from app.domain.procurement.policy import default_procurement_policy
from app.domain.travel.policy import default_travel_policy
from app.infrastructure.llm.circuit_breaker import get_llm_circuit_breaker
from app.infrastructure.llm.client import LLMClient
from app.infrastructure.mcp.hub import build_mcp_hub
from app.infrastructure.observability.metrics import MetricsCollector
from app.infrastructure.suppliers.mock_travel import MockTravelSupplier
from app.infrastructure.vector.pgvector_store import (
    VectorKnowledgeSearch,
    build_vector_stores,
)
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMService

logger = get_logger(__name__)


def _setup_tracing() -> None:
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:
        logger.warning("otel.sdk_missing")
        return

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": settings.app_name,
                "service.version": "0.2.0",
                "deployment.environment": settings.app_env,
            }
        )
    )

    endpoint = settings.otel_exporter_otlp_endpoint.strip()
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
            logger.info("otel.otlp_exporter_enabled", endpoint=endpoint)
        except ImportError:
            logger.warning(
                "otel.otlp_exporter_missing",
                hint="pip install opentelemetry-exporter-otlp-proto-http",
            )
    elif settings.otel_console_export:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        logger.info("otel.console_exporter_enabled")
    else:
        logger.info("otel.no_exporter_configured", hint="设置 OTEL_EXPORTER_OTLP_ENDPOINT 以导出 trace")

    trace.set_tracer_provider(provider)


def _instrument_app(app: FastAPI) -> None:
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="/api/v1/health")
        logger.info("otel.fastapi_instrumented")
    except ImportError:
        logger.info("otel.fastapi_instrumentation_missing")
    try:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        HTTPXClientInstrumentor().instrument()
        logger.info("otel.httpx_instrumented")
    except ImportError:
        logger.info("otel.httpx_instrumentation_missing")


async def _build_audit(engine: AsyncEngine | None) -> Any:
    if not settings.audit_enabled:
        if settings.is_production:
            logger.error("audit.disabled_in_production")
        return NullAuditLog()
    if engine is not None:
        try:
            from app.infrastructure.database.audit_repo import SqlAuditLog

            audit = SqlAuditLog(engine)
            await audit.ensure_schema()
            return audit
        except Exception as exc:  # noqa: BLE001
            logger.error("audit.sql_unavailable_degraded_to_memory", error=str(exc))
    else:
        logger.warning("audit.no_database_degraded_to_memory")
    return InMemoryAuditLog()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    _setup_tracing()

    app.state.metrics = MetricsCollector()
    app.state.principal_resolver = StaticTokenResolver.from_settings()
    app.state.llm_breaker = get_llm_circuit_breaker()

    # ---------------------------------------------------------------- Redis
    app.state.redis = None
    try:
        client = redis.from_url(settings.redis_url, decode_responses=True)
        await client.ping()
        app.state.redis = client
        logger.info("redis.connected")
    except Exception as exc:
        logger.warning("redis.unavailable", error=str(exc))
        app.state.redis = None

    # ---------------------------------------------------------------- Postgres
    app.state.db_engine: Optional[AsyncEngine] = None
    try:
        app.state.db_engine = create_async_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
        )
        logger.info("database.engine_created")
    except Exception as exc:
        logger.warning("database.engine_failed", error=str(exc))

    app.state.audit = await _build_audit(app.state.db_engine)

    # ---------------------------------------------------------------- 订单持久化
    app.state.booking_repo = None
    if app.state.db_engine is not None:
        try:
            from app.infrastructure.database.booking_repo import SqlBookingRepository

            repo = SqlBookingRepository(app.state.db_engine)
            await repo.ensure_schema()
            app.state.booking_repo = repo
            logger.info("booking.repo_ready")
        except Exception as exc:  # noqa: BLE001
            logger.warning("booking.repo_unavailable", error=str(exc))

    # ---------------------------------------------------------------- 轻量化向量存储（默认 pgvector / memory，兼容 milvus）
    doc_store, ltm_client = await build_vector_stores(app.state.db_engine)
    app.state.vector_store = doc_store
    app.state.milvus = doc_store  # 兼容旧探针与路由字段引用
    logger.info("vector_store.status", backend=getattr(doc_store, "backend_name", settings.vector_backend), connected=doc_store.connected)

    # ---------------------------------------------------------------- 会话树与运行期 Steering 队列
    app.state.tree_store = (
        await build_session_tree_store(app.state.db_engine)
        if settings.session_tree_enabled
        else None
    )
    app.state.steering_queue = build_steering_queue(app.state.redis)
    app.state.context_pipeline = ContextPipeline()

    # ---------------------------------------------------------------- 实时数据（MCP）
    app.state.mcp = None
    try:
        app.state.mcp = build_mcp_hub(settings)
        if app.state.mcp is None:
            logger.info("mcp.unavailable", hint="设置 MCP_GAODE_URL / MCP_12306_URL 可接入实时数据")
        else:
            logger.info(
                "mcp.hub_ready",
                servers=[config.name for config in app.state.mcp.servers],
                transports=[config.resolved_transport for config in app.state.mcp.servers],
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("mcp.hub_failed", error=str(exc))

    # ---------------------------------------------------------------- 多业务域工具与声明式 Skills 装载
    active_domains = [
        d.strip().lower() for d in settings.active_domains.split(",") if d.strip()
    ] or ["travel"]

    travel_registry = build_travel_registry(include_mcp=app.state.mcp is not None)
    procurement_registry = build_default_registry()
    app.state.tool_registry = travel_registry
    app.state.tool_names = travel_registry.names()
    app.state.supplier = MockTravelSupplier()

    app.state.skill_registries = {}
    if settings.skills_enabled:
        if "travel" in active_domains:
            tr_skills = SkillRegistry(domain="travel")
            tr_skills.load_dir(settings.skills_dir, tool_names=travel_registry.names())
            app.state.skill_registries["travel"] = tr_skills
        if "procurement" in active_domains:
            pr_skills = SkillRegistry(domain="procurement")
            pr_skills.load_dir(settings.skills_dir, tool_names=procurement_registry.names())
            app.state.skill_registries["procurement"] = pr_skills

    app.state.embedder = None
    app.state.orchestrator = None
    app.state.orchestrators = {}
    knowledge = None
    long_term = None
    try:
        app.state.embedder = EmbeddingService()
        if doc_store.connected:
            knowledge = VectorKnowledgeSearch(doc_store, app.state.embedder)
            if ltm_client is not None:
                long_term = TenantLongTermMemory(
                    ltm_client,
                    app.state.embedder.embed_text,
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning("embeddings.unavailable", error=str(exc))

    try:
        llm_service = LLMService(metrics=app.state.metrics)
        summarizer_client = LLMClient(
            api_key=settings.llm_api_key or "dummy",
            base_url=settings.llm_api_base,
            default_model=settings.llm_model,
        )
        shared_confirmations = build_confirmation_store(app.state.redis)
        shared_idempotency = build_idempotency_store(app.state.redis)
        shared_summarizer = MemorySummarizer(summarizer_client)
        shared_profiles = ClaimsProfileProvider()

        if "travel" in active_domains:
            app.state.orchestrators["travel"] = TravelOrchestrator(
                llm=llm_service,
                registry=travel_registry,
                session_store=build_travel_session_store(app.state.redis),
                confirmation_store=shared_confirmations,
                idempotency_store=shared_idempotency,
                audit=app.state.audit,
                metrics=app.state.metrics,
                intent_recognizer=TravelIntentRecognizer.with_llm(summarizer_client),
                summarizer=shared_summarizer,
                profile_provider=shared_profiles,
                policy=default_travel_policy(version=settings.travel_policy_version),
                knowledge=knowledge,
                supplier=app.state.supplier,
                booking_repo=app.state.booking_repo,
                long_term=long_term,
                mcp=app.state.mcp,
                router=(
                    BaselineRouter()
                    if settings.router_mode.lower() == "off"
                    else AgentRouter(confidence_threshold=settings.router_confidence_threshold)
                ),
                context_pipeline=app.state.context_pipeline,
                tree_store=app.state.tree_store,
                steering_queue=app.state.steering_queue,
                skill_registry=app.state.skill_registries.get("travel"),
            )

        if "procurement" in active_domains:
            app.state.orchestrators["procurement"] = ProcurementOrchestrator(
                llm=llm_service,
                registry=procurement_registry,
                session_store=build_session_store(app.state.redis),
                confirmation_store=shared_confirmations,
                idempotency_store=shared_idempotency,
                audit=app.state.audit,
                metrics=app.state.metrics,
                intent_recognizer=IntentRecognizer.with_llm(summarizer_client)
                if hasattr(IntentRecognizer, "with_llm")
                else IntentRecognizer(),
                summarizer=shared_summarizer,
                profile_provider=shared_profiles,
                policy=default_procurement_policy(),
                knowledge=knowledge,
                context_pipeline=app.state.context_pipeline,
                tree_store=app.state.tree_store,
                steering_queue=app.state.steering_queue,
                skill_registry=app.state.skill_registries.get("procurement"),
            )

        default_dom = settings.default_domain.lower().strip()
        app.state.orchestrator = app.state.orchestrators.get(default_dom) or next(
            iter(app.state.orchestrators.values()), None
        )
        logger.info(
            "orchestrators.ready",
            domains=sorted(app.state.orchestrators.keys()),
            default_domain=default_dom,
            provider=settings.llm_provider,
            model=settings.llm_model,
            long_term=long_term is not None,
            mcp=app.state.mcp is not None,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("orchestrator.init_failed", error=str(exc))

    if settings.auth_required and not settings.auth_tokens_json.strip() and not settings.auth_dev_token.strip():
        logger.error("startup.no_auth_tokens", hint="所有需鉴权接口将返回 401")

    yield

    mcp_hub = getattr(app.state, "mcp", None)
    if mcp_hub is not None:
        try:
            await mcp_hub.aclose()
        except Exception as exc:  # noqa: BLE001
            logger.warning("mcp.close_failed", error=str(exc))
    if app.state.redis is not None:
        await app.state.redis.aclose()
    engine = getattr(app.state, "db_engine", None)
    if engine is not None:
        await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, version="0.2.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-Id"],
        expose_headers=["X-Trace-Id"],
    )

    @app.middleware("http")
    async def trace_header(request: Request, call_next):
        trace_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.trace_id = trace_id
        response = await call_next(request)
        response.headers.setdefault("X-Trace-Id", trace_id)
        return response

    _instrument_app(app)

    app.include_router(health_routes.router, prefix="/api/v1")
    app.include_router(chat_routes.router, prefix="/api/v1")
    app.include_router(approval_routes.router, prefix="/api/v1")
    app.include_router(documents_routes.router, prefix="/api/v1")
    app.include_router(observability_routes.router, prefix="/api/v1")
    app.include_router(sessions_routes.router, prefix="/api/v1")
    app.include_router(skills_routes.router, prefix="/api/v1")

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "service": settings.app_name,
            "version": "0.2.0",
            "docs": "/docs",
            "domains": [d.strip() for d in settings.active_domains.split(",") if d.strip()],
        }

    return app


app = create_app()
