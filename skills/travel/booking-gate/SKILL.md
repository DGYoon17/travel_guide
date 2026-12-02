---
name: booking-gate
title: 预订与出差审批门控
domain: travel
version: 2026.12.1
description: 执行机酒预订或提交出差审批前的核价、合规前置检查与确认门引导
intents: [booking, approval]
triggers: ["帮我订|立即预订|锁票|提交审批|发起申请"]
tools: [book_trip, submit_travel_approval, build_travel_request, get_booking_status, plan_trip]
forbidden_tools: [cancel_booking]
required_slots: []
budget: {max_tool_calls: 5, max_tokens: 10000, timeout_seconds: 45}
output:
  style: concise
  forbid_claims: ["已出票", "已完成出票", "已提交成功"]
---

## 适用场景
员工针对已生成的行程方案请求下单预订或发起 OA 出差审批。

## 作业步骤
1. 确认当前会话已存在未过期的 `plan_trip` 方案；若缺失或报价过期，先调用 `plan_trip` 刷新报价。
2. 调用 `book_trip` 或 `submit_travel_approval` 触发服务端确认门登记（生成 `action_id` 并锁定报价快照）。
3. 如实向员工展示待确认摘要、有效期与二次核价说明，引导员工通过确认控件显式确认。

## 输出边界
- 在员工通过独立确认接口完成确认前，严禁声称已出票、已扣款或伪造订单号/审批单号。
