"""确定性规则优先的 Skill 选择器（不篡改原有确定性范式路由，仅做能力披露与工具集收敛）。"""

from __future__ import annotations

from typing import Any

from app.core.skills.model import Skill, SkillActivation
from app.core.skills.registry import SkillRegistry


class SkillSelector:
    """按意图、对话阶段、租户范围、槽位就绪度与触发词评分选择最优单个技能。"""

    def __init__(self, registry: SkillRegistry) -> None:
        self._registry = registry

    def select(
        self,
        *,
        intent: str,
        user_text: str,
        draft: Any | None = None,
        conv_state: str = "",
        tenant_id: str = "default",
        shadow: bool = False,
    ) -> SkillActivation | None:
        intent_norm = (intent or "").lower().strip()
        state_norm = (conv_state or "").lower().strip()

        scored: list[tuple[int, Skill, str]] = []
        for skill in self._registry.list_skills():
            if skill.tenants and tenant_id not in skill.tenants:
                continue
            if skill.required_slots and draft is not None:
                if any(not draft.value(slot) for slot in skill.required_slots):
                    continue

            score = 0
            reasons: list[str] = []
            if skill.intents and intent_norm in skill.intents:
                score += 10
                reasons.append(f"intent={intent_norm}")
            if skill.states and state_norm in skill.states:
                score += 6
                reasons.append(f"state={state_norm}")
            if any(pat.search(user_text) for pat in skill.triggers):
                score += 5
                reasons.append("trigger_regex")

            # 若技能声明了 intents，则必须至少命中 intent、state 或 trigger 之一；
            # 若仅命中 trigger 但与显式限定的高危状态冲突则不乱激活。
            if score <= 0:
                continue
            if skill.intents and intent_norm not in skill.intents and score < 6:
                continue

            scored.append((score, skill, "+".join(reasons)))

        if not scored:
            return None

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_skill, reason = scored[0]
        _ = best_score
        return SkillActivation(skill=best_skill, reason=reason, shadow=shadow)
