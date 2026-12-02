"""声明式技能层（Skills）：YAML 清单 + 渐进式披露 + 动态工具集收敛 + 输出契约校验。"""

from app.core.skills.contract import ContractViolation, check_output_contract
from app.core.skills.model import (
    OutputContract,
    Skill,
    SkillActivation,
    SkillBudget,
    SkillError,
)
from app.core.skills.prompt import format_skill_block, format_skill_catalog
from app.core.skills.registry import LoadReport, SkillRegistry, parse_skill_md
from app.core.skills.selector import SkillSelector

__all__ = [
    "ContractViolation",
    "LoadReport",
    "OutputContract",
    "Skill",
    "SkillActivation",
    "SkillBudget",
    "SkillError",
    "SkillRegistry",
    "SkillSelector",
    "check_output_contract",
    "format_skill_block",
    "format_skill_catalog",
    "parse_skill_md",
]
