---
name: trip-planning
title: 复合差旅行程规划
domain: travel
version: 2026.12.1
description: 结合差标、机酒报价与实时交通天气生成合规行程方案与审批链
intents: [trip_planning]
triggers: ["规划行程|安排行程|出差方案|机票和酒店"]
forbidden_tools: [book_trip, cancel_booking]
required_slots: []
budget: {max_tool_calls: 10, max_tokens: 16000, timeout_seconds: 75}
output:
  style: structured
  forbid_claims: ["已出票", "已预订成功"]
  require_tool_evidence: true
---

## 适用场景
员工给出出发地、目的地、日期及出差事由，需要生成包含交通、住宿、总价、超标提示及审批链的完整行程方案。

## 作业步骤
1. 若核心必填要素缺失，一次仅追问最关键的 1~2 项，不盲目调用搜索工具。
2. 要素齐全后依次执行差标查询、航班/酒店检索、合规校验与 `plan_trip` 生成带有效期的方案快照。
3. 若接入了实时数据工具，补充城际高铁/自驾对比与目的地天气提示，并注明数据来源。

## 输出边界
- 清晰列出方案编号（`plan_id`）、分项报价、总金额、超标项及审批链节点。
- 提示员工确认无误后可发起预订或提交审批，切勿在规划阶段直接调用 `book_trip`。
