---
name: travel-advisory
title: 实时交通与出行参考
domain: travel
version: 2026.12.1
description: 按需查询机酒单品报价、12306 高铁车次、自驾里程过路费及目的地天气
intents: [flight_search, hotel_search]
triggers: ["高铁|火车|12306|自驾|过路费|天气|黄历|查航班|查酒店"]
forbidden_tools: [book_trip, submit_travel_approval, cancel_booking]
required_slots: []
budget: {max_tool_calls: 6, max_tokens: 10000, timeout_seconds: 50}
output:
  style: concise
  forbid_claims: ["已出票", "已预订"]
---

## 适用场景
员工单独查询航班/酒店候选，或咨询高铁车次、自驾路线、目的地天气与出行参考。

## 作业步骤
1. 根据员工诉求精准调用对应的航班、酒店或 MCP 实时工具，避免无关工具并发乱调。
2. 某项实时服务未配置或超时失败时，如实告知该项暂不可用，禁止凭常识编造时刻表或票价。

## 输出边界
- 清晰标注报价有效期或实时查询范围；传统文化黄历信息仅作参考，不得作为突破差标的依据。
