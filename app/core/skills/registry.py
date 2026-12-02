"""SKILL.md 解析、目录扫描、工具白名单静态校验与热重载注册表。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml

from app.core.logging import get_logger
from app.core.skills.model import OutputContract, Skill, SkillBudget, SkillError

logger = get_logger(__name__)

_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)\Z", re.DOTALL)


@dataclass
class LoadReport:
    loaded: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


def parse_skill_md(path: Path, *, default_domain: str = "travel") -> Skill:
    raw = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        raise SkillError(f"{path}: 缺少合法的 YAML front matter (--- ... ---)")

    yaml_text, body = match.group(1), match.group(2).strip()
    try:
        meta = yaml.safe_load(yaml_text) or {}
    except yaml.YAMLError as exc:
        raise SkillError(f"{path}: YAML 解析失败: {exc}") from exc

    if not isinstance(meta, dict):
        raise SkillError(f"{path}: front matter 必须是键值映射")

    name = str(meta.get("name") or "").strip()
    title = str(meta.get("title") or name).strip()
    version = str(meta.get("version") or "1.0.0").strip()
    description = str(meta.get("description") or "").strip()
    if not name or not description:
        raise SkillError(f"{path}: 必须提供非空的 name 与 description")
    if not body:
        raise SkillError(f"{path}: 技能正文不能为空")

    domain = str(meta.get("domain") or default_domain).strip()
    intents = frozenset(str(x).strip().lower() for x in (meta.get("intents") or []) if str(x).strip())
    states = frozenset(str(x).strip().lower() for x in (meta.get("states") or []) if str(x).strip())

    compiled_triggers: list[re.Pattern[str]] = []
    for pat in meta.get("triggers") or []:
        try:
            compiled_triggers.append(re.compile(str(pat), re.IGNORECASE))
        except re.error as exc:
            raise SkillError(f"{path}: 非法触发正则 {pat!r}: {exc}") from exc

    raw_tools = meta.get("tools")
    tools: frozenset[str] | None = None
    if isinstance(raw_tools, list):
        tools = frozenset(str(t).strip() for t in raw_tools if str(t).strip())

    forbidden_tools = frozenset(
        str(t).strip() for t in (meta.get("forbidden_tools") or []) if str(t).strip()
    )
    required_slots = tuple(
        str(s).strip() for s in (meta.get("required_slots") or []) if str(s).strip()
    )

    budget_raw = meta.get("budget") or {}
    budget = SkillBudget(
        max_tool_calls=(
            int(budget_raw["max_tool_calls"])
            if budget_raw.get("max_tool_calls") is not None
            else None
        ),
        max_tokens=(
            int(budget_raw["max_tokens"]) if budget_raw.get("max_tokens") is not None else None
        ),
        timeout_seconds=(
            float(budget_raw["timeout_seconds"])
            if budget_raw.get("timeout_seconds") is not None
            else None
        ),
    )

    output_raw = meta.get("output") or {}
    contract = OutputContract(
        style=str(output_raw.get("style") or "concise"),
        must_include=tuple(str(x) for x in (output_raw.get("must_include") or [])),
        forbid_claims=tuple(str(x) for x in (output_raw.get("forbid_claims") or [])),
        require_tool_evidence=bool(output_raw.get("require_tool_evidence", False)),
    )

    refs_dir = path.parent / "references"
    refs: dict[str, Path] = {}
    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.glob("*.md")):
            refs[ref_file.stem] = ref_file.resolve()

    tenants = frozenset(str(t).strip() for t in (meta.get("tenants") or []) if str(t).strip())

    return Skill(
        name=name,
        title=title,
        version=version,
        description=description,
        body=body,
        domain=domain,
        intents=intents,
        states=states,
        triggers=tuple(compiled_triggers),
        tools=tools,
        forbidden_tools=forbidden_tools,
        required_slots=required_slots,
        budget=budget,
        contract=contract,
        references=refs,
        tenants=tenants,
    )


class SkillRegistry:
    """按业务域管理已装载的声明式技能，支持原子热重载。"""

    def __init__(self, *, domain: str = "travel") -> None:
        self.domain = domain
        self._skills: dict[str, Skill] = {}
        self._root: Path | None = None
        self._known_tools: set[str] = set()

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def list_skills(self) -> list[Skill]:
        return list(self._skills.values())

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._skills))

    def load_dir(
        self,
        root: Path | str,
        *,
        tool_names: Iterable[str] | None = None,
        strict_tools: bool = False,
    ) -> LoadReport:
        root_path = Path(root)
        self._root = root_path
        known = set(tool_names) if tool_names is not None else set()
        self._known_tools = known
        report = LoadReport()
        if not root_path.exists():
            logger.info("skills.dir_not_found", path=str(root_path), domain=self.domain)
            return report

        staged: dict[str, Skill] = {}
        # 支持 `skills/<skill>/SKILL.md` 或 `skills/<domain>/<skill>/SKILL.md`
        candidates = sorted(root_path.glob("*/SKILL.md"))
        domain_sub = root_path / self.domain
        if domain_sub.is_dir():
            candidates = sorted(domain_sub.glob("*/SKILL.md"))

        for path in candidates:
            try:
                skill = parse_skill_md(path, default_domain=self.domain)
            except SkillError as exc:
                logger.warning("skill.invalid", path=str(path), error=str(exc))
                report.skipped[str(path)] = str(exc)
                continue

            if skill.domain != self.domain:
                continue

            if known and skill.tools is not None:
                unknown = set(skill.tools) - known
                if unknown:
                    if strict_tools:
                        msg = f"包含未注册工具: {sorted(unknown)}"
                        logger.error("skill.unknown_tools", skill=skill.name, tools=sorted(unknown))
                        report.skipped[skill.name] = msg
                        continue
                    # 非严格模式（例如 MCP 未配置时 MCP 工具不注册）：自动裁剪掉当前未启用的可选工具，
                    # 若裁剪后为空则跳过该技能，符合 MCP "未配置就不暴露" 的一致哲学。
                    effective = frozenset(set(skill.tools) & known)
                    if not effective:
                        report.skipped[skill.name] = "依赖的可选工具当前均未启用"
                        continue
                    skill = Skill(
                        name=skill.name,
                        title=skill.title,
                        version=skill.version,
                        description=skill.description,
                        body=skill.body,
                        domain=skill.domain,
                        intents=skill.intents,
                        states=skill.states,
                        triggers=skill.triggers,
                        tools=effective,
                        forbidden_tools=skill.forbidden_tools,
                        required_slots=skill.required_slots,
                        budget=skill.budget,
                        contract=skill.contract,
                        references=skill.references,
                        tenants=skill.tenants,
                        source=skill.source,
                    )

            staged[skill.name] = skill
            report.loaded.append(skill.name)

        self._skills = staged
        return report

    def reload(self) -> LoadReport:
        if self._root is None:
            return LoadReport()
        return self.load_dir(self._root, tool_names=self._known_tools)
