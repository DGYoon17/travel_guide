# TravelMind AI｜可插拔企业级 Agent 运行时与差旅/采购双域实践

面向企业强合规事务场景的无头（Headless）对话式 Agent 后端。系统借鉴 `pi-agent` 极简分层与插件化思想，将**业务无关的核心运行时（`AgentRuntime`）**与**可插拔领域扩展（`DomainExtension` + 声明式 `Skills`）**彻底解耦：

- **主业务域（`travel`）**：员工用自然语言查询差标、规划行程、按需调用 MCP 实时查询车次/路况/航班/天气、多方案分支比选并发起机酒预订与审批；
- **复用验证域（`procurement`）**：共享同一套 `AgentRuntime`、上下文管线、确认门、会话树与审计底座，零侵入承载企业采购寻源、制度校验与请购审批闭环。

技术栈：`FastAPI + AsyncIO + Pydantic v2 + Native Function Calling + Declarative Skills + PostgreSQL (pgvector) + Redis + MCP + OpenTelemetry`（可选 `--profile milvus` 扩展分布式向量集群）。

---

## 1. 核心工程亮点

- **内核与业务彻底解耦（`AgentRuntime` + `DomainExtension`）**：核心循环、双层上下文管线、技能引擎与会话树对具体业务域零依赖（由 AST 防腐化单测强制门禁），通过配置 `ACTIVE_DOMAINS=travel,procurement` 即插即用。
- **双层上下文管线（`transformContext` → `convertToLlm`）**：过滤 `ui_hint` 等非模型消息，自动将历史轮次超长工具返回（如长航班/车次 JSON）卸载至 `ArtifactStore` 并替换为 `artifact://` 摘要句柄，防止长对话上下文膨胀。
- **声明式技能层（`Skills`）与动态工具收敛**：内置 7 个 `SKILL.md`（差旅 5 个 P0 技能 + 采购 2 个技能），支持三层渐进披露、窄技能动态工具白名单收敛（工具 Schema 平均缩减 **63.6%~77.8%**）、输出契约校验与在线热重载（`POST /api/v1/skills/reload`）。
- **树状会话（Session Tree）与运行期 Steering 纠偏**：每次交互生成带 `parent_id` 且绑定 L2 草稿快照的会话树节点，支持差旅多方案分支比选与 `POST /api/v1/sessions/{id}/checkout` 一键回溯；长耗时工具链执行期间支持 `POST /api/v1/sessions/{id}/steer` 在安全边界无损注入实时补充约束。
- **确定性差标/采购制度引擎**：舱位、城市住宿上限、提前预订天数、采购比价门槛与审批链全部由确定性代码计算，模型只负责转述，杜绝数字幻觉。
- **写操作确认门 + 二次核价 + 组合回滚**：预订、取消、提交审批必须经独立接口 `/api/v1/approvals/confirm` 带 `action_id` 显式确认；执行前二次核价（波动 >2% 返回 `409` 中止），多航段预订任一失败自动回滚已成功订单。
- **实时数据（MCP）按需挂载**：12306 车次、高德自驾/酒店/天气、黄历与航班按需查询；未配置时不注册工具，超时/故障如实降级，绝不编造时刻与票价。
- **轻量化合理部署（3 容器默认栈）**：默认采用 `PostgreSQL (pgvector)` 承载制度知识库与 L4 长期记忆（本地无 DB 自动降级进程内存储），仅需 `app + postgres + redis` 三个容器即可完整运行；大规模场景可通过 `--profile milvus` 切换 Milvus 集群。

---

## 2. 多范式确定性编排

不是"所有请求都走一个自由 ReAct 循环"，而是按意图、置信度与槽位复杂度由确定性路由器（`app/core/agent/router.py`）选择执行路径：

| 范式 | 触发条件 | 执行方式 |
|---|---|---|
| `DIRECT` | 差标/制度问答、闲聊 | 单工具 + 一次生成，不进入多轮循环 |
| `REACT` | 槽位不全、预订/审批等写操作、单域检索 | 原生 function calling 循环 + 动态工具收敛 + 确认门 |
| `PLAN_EXECUTE` | 行程要素齐全的复合规划请求 | 模板流水线：查差标 → 搜航班 → 搜酒店 → 合规校验 → 出方案 →（可选）MCP 实时交通/天气增强 |
| `CLARIFY` | 意图置信度 `< 0.85` 或 `UNKNOWN` | 不调工具，确定性澄清追问 |

---

## 3. 记忆分层与树状回溯

| 层 | 内容 | 存储 | 关键约束 |
|---|---|---|---|
| L0 工作记忆 | 本轮 `tool_calls` 轨迹与 `ArtifactStore` 大输出句柄 | 进程内 | 超长历史工具输出经 `transformContext` 自动卸载摘要化 |
| L1 会话记忆 | 对话消息 + 结构化滚动摘要 | Redis | 按 `assistant+tool` 原子消息组裁剪；摘要位于不可裁剪的 `pinned` 区 |
| L2 结构化草稿 | `TripDraft` / `RequisitionDraft` + 方案快照 | Redis（CAS 版本号） | 已确认字段禁止模型静默改写；数字摘要强制溯源校验 |
| Tree 会话分支 | 节点 `parent_id` + L1/L2 完整快照 | PostgreSQL / 内存热缓存 | 支持多套行程方案分叉对比与 `/checkout` 无损回滚 |
| L3 主体画像 | 工号/部门/职级/成本中心/预算编码 | 服务端凭据与主数据 | 模型 Schema 不可见，执行时由服务端强制覆盖注入 |
| L4 长期偏好 | 航司/酒店/座位/餐食稳定偏好 | `pgvector`（默认）/ Milvus | 写入门槛判别 + PII 正则拦截 + TTL + 制度版本绑定 |
| L5 事实日志 | 审批、预订、核价失败、知识发布留痕 | PostgreSQL append-only | 只写不改、敏感键脱敏、附 `payload_sha256` |

---

## 4. 声明式技能层（Skills，已上线加载）

技能文件位于 `skills/<domain>/<skill-name>/SKILL.md`，在启动时经 `SkillRegistry` 校验工具存在性后自动装载：

| 业务域 | 技能名称 | 触发意图 | 工具收敛策略 |
|---|---|---|---|
| `travel` | `policy-guidance` 差标解读 | `policy`, `rag` | 硬白名单收敛为 3 个只读工具，物理屏蔽写工具 |
| `travel` | `trip-planning` 复合行程规划 | `trip_planning` | 开放规划与实时增强工具，禁用直接下单/退订 |
| `travel` | `booking-gate` 预订与审批门控 | `booking`, `approval` | 收敛为 5 个预订/审批相关工具 + 禁止未确认完成态表述契约 |
| `travel` | `trip-servicing` 订单查询与退改 | `trip_status` / 退改态 | 收敛为 4 个订单查询与退订改期工具 |
| `travel` | `travel-advisory` 实时交通与出行参考 | `flight_search`, `hotel_search` | 聚焦单品查询与 MCP 实时车次/路况/天气工具 |
| `procurement` | `procurement-policy-guidance` | `policy`, `rag` | 收敛为 2 个采购制度查询工具 |
| `procurement` | `requisition-gate` | `requisition_planning`, `approval` 等 | 请购草稿生成、供应商寻源与提交确认门控 |

---

## 5. 目录结构

```text
app/
├─ core/
│  ├─ runtime/                 # 业务无关内核：AgentRuntime、DomainExtension、SteeringQueue
│  ├─ context/                 # 双层上下文管线：transform_context 大输出卸载 + convert_to_llm
│  ├─ skills/                  # 声明式技能引擎：解析、选择器、渐进披露提示词、输出契约
│  ├─ memory/                  # L1 原子组窗口、结构化摘要、L2 槽位、SessionTree、L4 长期记忆、L5 审计
│  ├─ agent/router.py          # 四范式确定性路由器
│  ├─ harness/                 # 预算账本、确认门、幂等与降级
│  └─ tools/                   # ToolRegistry、参数修复闭环、MCP 客户端
├─ domains/
│  ├─ travel/                  # 差旅插件：TravelExtension、提示词、规划流水线、二次核价门控
│  └─ procurement/             # 采购插件：ProcurementExtension（跨业务域复用验证）
├─ agent/                      # 向后兼容编排门面（TravelOrchestrator / ProcurementOrchestrator）
├─ domain/                     # 差旅与采购领域模型及确定性政策引擎
├─ infrastructure/
│  ├─ vector/                  # pgvector / 进程内轻量向量库（默认）+ Milvus 适配器（可选）
│  ├─ mcp/                     # MCP 多服务网关（HTTP JSON-RPC + SSE 双传输）
│  ├─ database/                # PostgreSQL 审计与订单持久化
│  ├─ llm/                     # OpenAI 兼容客户端与连续失败熔断器
│  └─ observability/           # OpenTelemetry Spans 与指标收集
└─ api/routes/                 # chat / approvals / sessions(tree,checkout,steer) / skills / documents / health
skills/                        # 随镜像发布的差旅与采购 SKILL.md 清单
docs/                          # 01~08 完整架构设计、改造说明与面试答辩稿
evals/                         # 离线金标评测（确定性 + live 模型在环）
benchmarks/                    # 编排层与 HTTP/SSE 压测脚本
tests/                         # 238 项单测与架构防腐化测试
```

---

## 6. 快速启动与合理部署

### 6.1 本地开发（支持零外部中间件启动）
```powershell
uv venv --python 3.13 .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# 在 .env 中填入 DASHSCOPE_API_KEY（或 OPENAI_API_KEY）与 AUTH_DEV_TOKEN

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
> 未启动 Redis / PostgreSQL 时，系统会自动优雅降级为进程内会话、进程内向量库与内存审计，方便本地直接联调接口与单测。

### 6.2 生产轻量容器部署（默认 3 容器：`app + postgres(pgvector) + redis`）
```powershell
docker compose up -d
```
如需启用大规模分布式 Milvus 向量集群（`etcd + minio + milvus`）：
```powershell
$env:VECTOR_BACKEND="milvus"
docker compose --profile milvus up -d
```

### 6.3 测试与离线评测
```powershell
pytest -q                                        # 运行全量 238 项自动化测试
python scripts/smoke_travel.py                   # 25 项无依赖端到端冒烟检查
python -m evals.run_eval --mode deterministic    # 确定性金标与技能收敛率评测
```

---

## 7. 核心 API 示例

```json
// 1. 对话（可通过 domain 切换 travel / procurement，通过 parent_node_id 指定分支节点）
POST /api/v1/chat
{
  "message": "帮我安排下周三上海去北京出差，住一晚，预算 4000",
  "session_id": "demo-s1",
  "domain": "travel"
}

// 2. 运行期实时补充约束（Steering 安全边界注入）
POST /api/v1/sessions/demo-s1/steer
{
  "message": "改坐高铁二等座，不要红眼航班",
  "mode": "steer"
}

// 3. 查看多方案会话树与回溯切换分支
GET  /api/v1/sessions/demo-s1/tree
POST /api/v1/sessions/demo-s1/checkout
{
  "node_id": "n_...",
  "domain": "travel"
}

// 4. 显式确认写操作（自动识别差旅预订或采购审批）
POST /api/v1/approvals/confirm
{
  "action_id": "act_...",
  "decision": "confirm"
}

// 5. 查看与热重载声明式 Skills
GET  /api/v1/skills
POST /api/v1/skills/reload
```

---

## 8. 确定性评测基线

运行 `python -m evals.run_eval --mode deterministic` 实测结果：

| 指标 | 结果 |
|---|---|
| 意图快车道准确率 | `12/12` |
| 槽位解析准确率 | `6/6` |
| 差标规则召回率 | `6/6` |
| 审批链计算准确率 | `5/5` |
| 默认装载差旅 P0 技能数 | `5`（另含采购域 `2` 个复用技能） |
| 窄技能动态工具 Schema 缩减比例 | `63.6%`（开启 7 个 MCP 工具时达 `77.8%`） |
| 全量自动化单测门禁 | `238 passed` |

---

## 9. 设计与答辩文档索引

| 文档 | 内容 |
|---|---|
| [docs/08-Pi架构重构与双域复用说明.md](docs/08-Pi架构重构与双域复用说明.md) | **本次核心重构说明**：`AgentRuntime` 解耦、`ContextPipeline`、Skills 落地、会话树、Steering 与 3 容器轻量化部署 |
| [docs/07-Skills能力层设计与落地方案.md](docs/07-Skills能力层设计与落地方案.md) | 声明式技能层选型对比、渐进披露、工具收敛与契约设计原稿 |
| [docs/06-实时数据MCP集成说明.md](docs/06-实时数据MCP集成说明.md) | 12306/高德/航班/天气/黄历 MCP 双传输接入与降级策略 |
| [docs/05-面试答辩稿.md](docs/05-面试答辩稿.md) | 高频架构深挖问答、指标口径对齐与防御话术 |
| [docs/04-差旅Agent改造说明.md](docs/04-差旅Agent改造说明.md) | 差旅业务规则引擎、四范式路由与交易安全设计 |
| [docs/01-记忆与Harness改造纪要.md](docs/01-记忆与Harness改造纪要.md) | L0–L5 记忆分层与 Harness 基础建设纪要 |
