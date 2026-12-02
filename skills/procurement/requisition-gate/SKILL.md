---
name: requisition-gate
title: 请购单起草与提交门控
domain: procurement
version: 2026.12.1
description: 检索目录与供应商、生成采购申请草稿并通过确认门发起审批
intents: [requisition_planning, application, approval, catalog_search, supplier_search]
triggers: ["请购|买|采购申请|供应商|提交采购"]
tools: [plan_purchase_requisition, check_procurement_policy, search_procurement_catalog, search_suppliers, submit_purchase_approval]
required_slots: []
budget: {}
output:
  style: concise
  forbid_claims: ["已提交审批", "审批已通过"]
---

## 适用场景
员工发起软硬件/服务采购需求、检索合格供应商或申请提交采购审批单。

## 作业步骤
1. 采购要素齐全后先调用 `plan_purchase_requisition` 生成草稿并核验审批链。
2. 员工要求提交时调用 `submit_purchase_approval` 进入确认门，等待显式确认后方可执行。

## 输出边界
- 收到确认结果前严禁声称已提交或伪造审批单号。
