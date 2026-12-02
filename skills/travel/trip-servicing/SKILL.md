---
name: trip-servicing
title: 订单查询与退订改期
domain: travel
version: 2026.12.1
description: 查询既有差旅订单状态、退改签规则并引导取消订单确认
intents: [trip_status]
states: [changing, cancelling]
triggers: ["查订单|退票|取消订单|改签|改期"]
tools: [get_booking_status, cancel_booking, search_flights, search_hotels]
forbidden_tools: [book_trip, submit_travel_approval]
required_slots: []
budget: {max_tool_calls: 5, max_tokens: 8000, timeout_seconds: 40}
output:
  style: concise
  forbid_claims: ["已退款到账"]
---

## 适用场景
员工查询已预订订单详情、核实退改签手续费，或申请取消既有订单。

## 作业步骤
1. 先调用 `get_booking_status` 核实订单归属、状态及退改规则。
2. 若员工明确要求取消订单，调用 `cancel_booking` 进入写操作确认门，展示预计退票费与待确认摘要。
3. 若员工询问改期，可辅助检索新日期航班/酒店报价供对比。

## 输出边界
- 只能操作当前登录员工名下的订单；取消操作未经确认前不得声称已取消完成。
