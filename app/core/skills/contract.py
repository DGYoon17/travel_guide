"""技能输出契约校验：把提示词里的“禁止声称已出票/必须有工具依据”转化为可观测断言。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from app.core.skills.model import Skill
from app.domain.schemas import ToolCallInfo

_CURRENCY_RE = re.compile(r"(?:¥|￥|\b\d+(?:\.\d+)?\s*元)")


@dataclass(frozen=True)
class ContractViolation:
    skill: str
    code: str
    detail: str


def check_output_contract(
    skill: Skill,
    answer: str,
    tool_calls: Sequence[ToolCallInfo],
) -> list[ContractViolation]:
    violations: list[ContractViolation] = []
    contract = skill.contract
    text = answer or ""

    for claim in contract.forbid_claims:
        if claim and claim in text:
            violations.append(
                ContractViolation(
                    skill=skill.name,
                    code="forbidden_claim",
                    detail=f"输出包含被禁止的未确认完成态表述：{claim}",
                )
            )

    if contract.require_tool_evidence and _CURRENCY_RE.search(text):
        has_ok_tool = any(tc.ok for tc in tool_calls)
        if not has_ok_tool:
            violations.append(
                ContractViolation(
                    skill=skill.name,
                    code="missing_tool_evidence",
                    detail="输出给出了具体金额数字，但本轮没有任何成功的工具调用作为依据",
                )
            )

    for required_term in contract.must_include:
        if required_term and required_term not in text:
            violations.append(
                ContractViolation(
                    skill=skill.name,
                    code="missing_required_section",
                    detail=f"输出缺少技能要求包含的要素：{required_term}",
                )
            )

    return violations
