"""Pi-Style 架构重构专项测试集：

覆盖以下 6 大重构核心能力：
1. 核心运行时零业务耦合断言（`app/core/runtime`、`context`、`skills`、`session_tree` 绝不依赖具体业务域）；
2. `ContextPipeline` 双层消息管线（大工具输出自动引用卸载 + `ui_hint` 过滤）；
3. `Skills` 声明式加载、渐进式披露、动态工具白名单收敛与输出契约违规检测；
4. `SessionTree` 树状会话多方案分支探索与 `/checkout` 一键回溯（含跨用户隔离校验）；
5. `SteeringQueue` 运行期安全边界实时纠偏注入；
6. 轻量化向量存储（`InMemoryDocumentStore` / `InMemoryVectorClient`）与双业务域（差旅 + 采购）共享内核复用。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.agent.orchestrator import ProcurementOrchestrator
from app.agent.travel_orchestrator import RunRequest
from app.core.context.pipeline import AgentEnvelope, ContextPipeline
from app.core.memory.long_term import LongTermMemory, MemoryKind
from app.core.memory.short_term import ShortTermMemory, StoredMessage, ToolCallRef
from app.core.skills.contract import check_output_contract
from app.core.skills.registry import SkillRegistry
from app.core.skills.selector import SkillSelector
from app.core.tools.builtin import build_default_registry
from app.core.tools.travel_builtin import build_travel_registry
from app.domain.schemas import ConfirmActionRequest, ConfirmDecision, DocumentStatus, ToolCallInfo
from app.infrastructure.vector.pgvector_store import (
    InMemoryDocumentStore,
    InMemoryVectorClient,
    VectorKnowledgeSearch,
)
from tests.conftest import (
    COMPLETE_REQUISITION_ARGS,
    FakeLLM,
    ScriptedToolCall,
    ScriptedTurn,
    make_harness,
    make_principal,
    make_travel_harness,
    make_travel_principal,
    seed_trip,
)


def test_core_runtime_layers_have_zero_domain_imports() -> None:
    """架构防腐化测试：新增的业务无关底座层严禁反向 import 具体业务包（travel / procurement）。"""
    root = Path(__file__).resolve().parents[1]
    pure_core_dirs = [
        root / "app" / "core" / "runtime",
        root / "app" / "core" / "context",
        root / "app" / "core" / "skills",
    ]
    pure_files = [root / "app" / "core" / "memory" / "session_tree.py"]
    for d in pure_core_dirs:
        pure_files.extend(d.glob("*.py"))

    forbidden_prefixes = (
        "app.domains",
        "app.domain.travel",
        "app.domain.procurement",
        "app.agent",
    )
    for py_file in pure_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_file} 违反分层约束，直接导入了 {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{py_file} 违反分层约束，直接导入了 {node.module}"
                )


async def test_context_pipeline_offloads_large_historical_tool_outputs_and_filters_ui_hints() -> None:
    """验证 transformContext 自动卸载历史超长工具输出，且 convertToLlm 过滤非模型消息。"""
    memory = ShortTermMemory(max_tokens=16000, max_groups=24)
    # 第 1 轮历史工具返回超长 JSON（模拟 12306/航班列表大输出）
    huge_json = '{"flights": [' + ",".join(f'{{"id": "MU{i}", "price": 980}}' for i in range(120)) + "]}"
    memory.append(StoredMessage(role="user", content="查下周上海到北京航班", turn=1))
    memory.append(
        StoredMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCallRef(id="c_old", name="search_flights", arguments="{}")],
            turn=1,
        )
    )
    memory.append(
        StoredMessage(
            role="tool",
            content=huge_json,
            name="search_flights",
            tool_call_id="c_old",
            turn=1,
        )
    )
    memory.append(StoredMessage(role="assistant", content="共找到 120 个航班。", turn=1))
    # 第 2 轮当轮工具输出保持原样
    memory.append(StoredMessage(role="user", content="北京住宿标准多少", turn=2))
    memory.append(
        StoredMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCallRef(id="c_now", name="get_travel_policy", arguments="{}")],
            turn=2,
        )
    )
    memory.append(
        StoredMessage(
            role="tool",
            content='{"hotel_cap": 800}',
            name="get_travel_policy",
            tool_call_id="c_now",
            turn=2,
        )
    )

    h = make_travel_harness(FakeLLM([]))
    principal = make_travel_principal()
    state = await seed_trip(h.sessions, principal, session_id="s-ctx")
    from app.core.memory.profile import resolve_profile

    profile = await resolve_profile(principal, None)
    ctx = await h.orchestrator.extension.build_tool_context(
        RunRequest(principal=principal, user_text="test", session_id="s-ctx"), state, profile
    )

    pipeline = ContextPipeline(offload_char_threshold=500, preview_head_chars=120, preview_tail_chars=60)
    ui_only = [AgentEnvelope(kind="ui_hint", role="assistant", content="仅前端卡片展示")]
    llm_msgs = await pipeline.build_messages(
        system_prompt="SYS", memory=memory, ctx=ctx, extra_envelopes=ui_only
    )

    assert pipeline.offloaded_count == 1
    assert len(pipeline.artifacts) == 1
    assert all("仅前端卡片展示" not in m.get("content", "") for m in llm_msgs)
    old_tool_msg = next(m for m in llm_msgs if m.get("tool_call_id") == "c_old")
    assert "artifact://art_" in old_tool_msg["content"]
    assert len(old_tool_msg["content"]) < len(huge_json) // 3


def test_declarative_skills_loading_tool_convergence_and_contract_validation() -> None:
    """验证 SKILL.md 解析、按意图激活、工具白名单硬收敛与禁止虚假承诺契约检测。"""
    travel_tools = build_travel_registry(include_mcp=False)
    reg = SkillRegistry(domain="travel")
    report = reg.load_dir("skills", tool_names=travel_tools.names())
    assert {
        "policy-guidance",
        "trip-planning",
        "booking-gate",
        "trip-servicing",
        "travel-advisory",
    }.issubset(set(report.loaded))

    selector = SkillSelector(reg)
    act = selector.select(intent="policy", user_text="北京出差住宿差标多少")
    assert act is not None
    assert act.skill.name == "policy-guidance"

    # 验证窄技能动态工具收敛：写工具（book_trip / submit_travel_approval）物理上不会出现在 tools schema 中
    h = make_travel_harness(FakeLLM([]))
    state_dummy = h.orchestrator.extension
    from app.core.memory.travel_session import TravelSessionState
    from app.core.prompt.travel_state import TravelState

    st = TravelSessionState(
        session_id="s1", tenant_id="acme", subject_id="E1", conversation_state=TravelState.PLANNING
    )
    converged = state_dummy.allowed_tools(st, act)
    exposed_names = {t["function"]["name"] for t in converged}
    assert exposed_names == {"get_travel_policy", "check_travel_compliance", "search_travel_knowledge"}
    assert "book_trip" not in exposed_names

    # 验证输出契约：无工具证据报价格 + 声称“已出票”均会被精准捕获
    violations = check_output_contract(
        act.skill,
        "您的机票已出票，总价 1280 元。",
        tool_calls=[ToolCallInfo(id="1", name="get_travel_policy", ok=False)],
    )
    codes = {v.code for v in violations}
    assert "forbidden_claim" in codes
    assert "missing_tool_evidence" in codes


async def test_session_tree_multi_plan_branching_and_checkout() -> None:
    """模拟真实差旅多方案比选：从节点 A 分叉探索方案 B，再 checkout 回节点 A 验证草稿与上下文无损恢复。"""
    llm = FakeLLM(
        [
            ScriptedTurn(content="已记录方案A：上海飞北京，经济舱。"),
            ScriptedTurn(content="已切到分支方案B：改为上海飞深圳。"),
        ]
    )
    h = make_travel_harness(llm)
    principal = make_travel_principal()

    # 轮次 1：建立初始行程（上海 -> 北京）并生成节点 A
    await seed_trip(
        h.sessions,
        principal,
        session_id="s-tree",
        slots={
            "origin_city": "上海",
            "destination_city": "北京",
            "depart_date": "2027-04-10",
            "purpose": "client",
            "trip_type": "one_way",
            "cabin_class": "economy",
            "hotel_needed": False,
        },
    )
    out_a = await h.orchestrator.run(
        RunRequest(principal=principal, user_text="帮我规划一下行程", session_id="s-tree")
    )
    assert out_a.node_id is not None

    # 修改目的地为深圳，并显式指定从 out_a.node_id 分叉执行轮次 2（节点 B）
    state_b = await h.sessions.load("s-tree", tenant_id=principal.tenant_id)
    assert state_b is not None
    from app.core.memory.slots import SlotSource

    state_b.draft.slots.pop("destination_city", None)  # 允许模拟分支修改目的地
    state_b.draft.merge({"destination_city": "深圳"}, source=SlotSource.USER, turn=2)
    await h.sessions.save(state_b)

    out_b = await h.orchestrator.run(
        RunRequest(
            principal=principal,
            user_text="公司差旅住宿标准是多少",
            session_id="s-tree",
        )
    )
    assert out_b.node_id is not None and out_b.node_id != out_a.node_id

    tree_store = h.orchestrator.runtime._tree_store
    assert tree_store is not None
    tree_view = await tree_store.list_tree("s-tree", tenant_id=principal.tenant_id)
    assert tree_view["node_count"] == 2
    assert tree_view["head_node_id"] == out_b.node_id

    # Checkout 切回节点 A：目的地必须恢复为“北京”！
    current = await h.sessions.load("s-tree", tenant_id=principal.tenant_id)
    assert current is not None and current.draft.value("destination_city") == "深圳"
    await tree_store.checkout_into_state(
        current, node_id=out_a.node_id, tenant_id=principal.tenant_id
    )
    assert current.draft.value("destination_city") == "北京"

    # 跨用户越权 Checkout 必须返回 403
    intruder_state = await h.sessions.load("s-tree", tenant_id=principal.tenant_id)
    assert intruder_state is not None
    intruder_state.subject_id = "E_HACKER"
    with pytest.raises(HTTPException) as exc:
        await tree_store.checkout_into_state(
            intruder_state, node_id=out_a.node_id, tenant_id=principal.tenant_id
        )
    assert exc.value.status_code == 403


async def test_steering_queue_injects_constraint_at_safe_tool_boundary() -> None:
    """验证运行期向 SteeringQueue 投递纠偏指令后，AgentLoop 在工具执行结束后的安全边界注入下一轮 LLM。"""
    llm = FakeLLM(
        [
            ScriptedTurn(
                tool_calls=[ScriptedToolCall("get_travel_policy", {"city": "北京"})]
            ),
            ScriptedTurn(content="收到实时补充约束，已按不含红眼航班且预算 3000 元内调整建议。"),
        ]
    )
    h = make_travel_harness(llm)
    principal = make_travel_principal()

    steering = h.orchestrator.runtime._steering
    assert steering is not None
    await steering.push(
        "s-steer",
        "预算控制在 3000 元以内，不要红眼航班",
        tenant_id=principal.tenant_id,
    )

    outcome = await h.orchestrator.run(
        RunRequest(
            principal=principal,
            user_text="帮我查下明天去北京的机票",
            session_id="s-steer",
        )
    )
    assert outcome.steered is True
    # 第 2 次调用 LLM 的消息历史中必须包含安全边界注入的实时纠偏内容
    second_call_msgs = llm.calls[-1]
    assert any(
        "预算控制在 3000 元以内，不要红眼航班" in str(m.get("content", ""))
        for m in second_call_msgs
    )


async def test_lightweight_vector_store_and_dual_domain_reuse_end_to_end() -> None:
    """验证零 Milvus 依赖下的轻量向量检索/长期记忆，以及差旅+采购双业务域共享同一套 AgentRuntime。"""
    # 1) 轻量文档库 + 租户/发布态隔离
    doc_store = InMemoryDocumentStore(embedding_dim=4)
    doc_store.insert_vector(
        "d1",
        "差旅标准 2026",
        "travel_policy",
        "北京一线城市经理住宿上限 800 元/晚。",
        [1.0, 0.0, 0.0, 0.0],
        tenant_id="acme",
        status=DocumentStatus.DRAFT.value,
    )
    # 未发布（DRAFT）不可被检索
    assert doc_store.search([1.0, 0.0, 0.0, 0.0], tenant_id="acme") == []
    assert doc_store.set_status("d1", DocumentStatus.ACTIVE.value, tenant_id="acme") is True

    class DummyEmbedder:
        async def embed_text(self, text: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0] if "北京" in text or "靠窗" in text else [0.0, 1.0, 0.0, 0.0]

    ks = VectorKnowledgeSearch(doc_store, DummyEmbedder())
    hits = await ks.search_active("北京住宿标准", top_k=3, tenant_id="acme")
    assert len(hits) == 1 and hits[0]["id"] == "d1"
    assert await ks.search_active("北京住宿标准", top_k=3, tenant_id="other_tenant") == []

    # 2) 轻量长期记忆 L4 写入与按租户召回
    ltm_client = InMemoryVectorClient()
    ltm = LongTermMemory(
        ltm_client,  # type: ignore[arg-type]
        DummyEmbedder().embed_text,
        tenant_id="acme",
        subject_id="E10086",
        policy_version="2026.11-v1",
    )
    mem_id = await ltm.remember("我习惯坐靠窗座位，偏好亚朵酒店", kind=MemoryKind.PREFERENCE)
    assert mem_id is not None
    recalled = await ltm.recall("靠窗偏好", top_k=3)
    assert len(recalled) == 1 and "靠窗" in recalled[0].text

    # 3) 验证 ProcurementOrchestrator 与 TravelOrchestrator 底层共享同一个 AgentRuntime 类并完整跑通确认门
    proc_llm = FakeLLM(
        [
            ScriptedTurn(
                tool_calls=[
                    ScriptedToolCall("plan_purchase_requisition", dict(COMPLETE_REQUISITION_ARGS))
                ]
            ),
            ScriptedTurn(content="请购草稿已生成。"),
            ScriptedTurn(
                tool_calls=[ScriptedToolCall("submit_purchase_approval", {"confirm_note": "ok"})]
            ),
        ]
    )
    proc_h = make_harness(proc_llm)
    travel_h = make_travel_harness(FakeLLM([ScriptedTurn(content="差标上限 800 元。")]))
    assert type(proc_h.orchestrator.runtime) is type(travel_h.orchestrator.runtime)
    assert isinstance(proc_h.orchestrator, ProcurementOrchestrator)

    p_user = make_principal()
    r1 = await proc_h.orchestrator.run(
        RunRequest(principal=p_user, user_text="帮我规划采购设计协作软件", session_id="s-proc")
    )
    assert r1.domain == "procurement"
    assert r1.skill == "requisition-gate"
    assert r1.node_id is not None

    r2 = await proc_h.orchestrator.run(
        RunRequest(principal=p_user, user_text="提交采购审批", session_id="s-proc")
    )
    assert r2.finish_reason == "confirmation_required"
    assert r2.pending_action is not None

    confirmed = await proc_h.orchestrator.confirm_action(
        p_user,
        ConfirmActionRequest(action_id=r2.pending_action.action_id, decision=ConfirmDecision.CONFIRM),
        trace_id="t-proc-confirm",
    )
    assert confirmed.status == "confirmed"


def test_http_routes_skills_tree_checkout_and_steer(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证新增 HTTP 接口（/skills、/sessions/{id}/tree、/checkout、/steer 及 /chat?domain=procurement）端到端连通。"""
    from app.config import settings
    import app.main as main_mod

    monkeypatch.setattr(settings, "auth_dev_token", "test-dev-token")
    monkeypatch.setattr(settings, "vector_backend", "memory")

    app = main_mod.create_app()
    headers = {"Authorization": "Bearer test-dev-token"}
    with TestClient(app) as client:
        # 注入可预测的测试编排器到双域注册表
        travel_h = make_travel_harness(
            FakeLLM([ScriptedTurn(content="差标结论：经济舱，北京 800 元/晚。")])
        )
        proc_h = make_harness(FakeLLM([ScriptedTurn(content="采购结论：软件超过 8000 元需三方比价。")]))
        client.app.state.orchestrators = {
            "travel": travel_h.orchestrator,
            "procurement": proc_h.orchestrator,
        }
        client.app.state.orchestrator = travel_h.orchestrator
        client.app.state.tree_store = travel_h.orchestrator.runtime._tree_store
        client.app.state.steering_queue = travel_h.orchestrator.runtime._steering

        # 1) 查询双域技能列表
        skills_resp = client.get("/api/v1/skills", headers=headers)
        assert skills_resp.status_code == 200
        domains_payload = skills_resp.json()["domains"]
        assert "travel" in domains_payload and "procurement" in domains_payload

        # 2) 调用差旅域 /chat 并拿到 node_id 与 skill
        chat_tr = client.post(
            "/api/v1/chat",
            json={"message": "公司差旅住宿标准是多少", "session_id": "http-s1"},
            headers=headers,
        )
        assert chat_tr.status_code == 200
        tr_body = chat_tr.json()
        assert tr_body["domain"] == "travel"
        assert tr_body["skill"] == "policy-guidance"
        assert tr_body["node_id"]

        # 3) 查看会话树并执行 /steer 队列投递
        tree_resp = client.get("/api/v1/sessions/http-s1/tree", headers=headers)
        assert tree_resp.status_code == 200
        assert tree_resp.json()["node_count"] == 1

        steer_resp = client.post(
            "/api/v1/sessions/http-s1/steer",
            json={"message": "只看高铁方案", "mode": "steer"},
            headers=headers,
        )
        assert steer_resp.status_code == 200
        assert steer_resp.json()["queued_count"] == 1

        # 4) 同一 /chat 接口指定 domain="procurement" 无缝路由至采购插件
        chat_pr = client.post(
            "/api/v1/chat",
            json={
                "message": "请问公司软件采购制度是什么",
                "session_id": "http-proc-1",
                "domain": "procurement",
            },
            headers=headers,
        )
        assert chat_pr.status_code == 200
        assert chat_pr.json()["domain"] == "procurement"
