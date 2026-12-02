---
name: procurement-policy-guidance
title: 采购制度与合规解答
domain: procurement
version: 2026.12.1
description: 解答企业集采标准、寻源比价门槛、预算编码要求及审批路径
intents: [policy, rag]
triggers: ["采购制度|集采|比价|招标|审批额度"]
tools: [check_procurement_policy, search_procurement_knowledge]
forbidden_tools: [submit_purchase_approval]
required_slots: []
budget: {max_tool_calls: 4, max_tokens: 8000, timeout_seconds: 40}
output:
  style: concise
  forbid_claims: ["已提交审批", "已批准"]
---

## 适用场景
员工咨询采购限额、寻源方式（直接采购/三方比价/公开招标）或检索采购管理制度原文。

## 作业步骤
1. 调用 `check_procurement_policy` 计算确定性合规要求与审批角色链。
2. 需要原文条款时调用 `search_procurement_knowledge` 检索已发布采购制度。

## 输出边界
- 明确标注制度版本号，不自行编造审批阈值。
