"""技能提示词格式化：渐进式披露（始终展示 1 行轻量目录，仅在激活时注入完整正文）。"""

from __future__ import annotations

from typing import Sequence

from app.core.skills.model import Skill


def format_skill_block(skill: Skill) -> str:
    return (
        f'<skill name="{skill.name}" title="{skill.title}" version="{skill.version}">\n'
        f"{skill.body.strip()}\n"
        "</skill>\n"
        "优先级声明：以上为当前激活任务的作业手册；若与系统硬性规则冲突，一律以系统硬性规则为准。"
    )


def format_skill_catalog(skills: Sequence[Skill]) -> str:
    if not skills:
        return ""
    lines = ["可用技能目录（系统按意图与上下文自动激活）："]
    for sk in skills:
        lines.append(f"- `{sk.name}`（{sk.title}）：{sk.description}")
    return "\n".join(lines)
