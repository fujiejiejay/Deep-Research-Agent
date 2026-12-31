"""Built-in, read-only research methods. Never resolve paths from user input."""
from functools import lru_cache
from importlib.resources import files
from typing import Literal

Skill = Literal["general", "literature-review", "paper-analysis", "technology-comparison",
                "industry-research", "competitor-analysis", "fact-checking"]
SkillRequest = Literal["auto"] | Skill

CATALOG = {
    "literature-review": ("academic", "文献综述", "多篇文献的研究脉络、共识与分歧"),
    "paper-analysis": ("academic", "论文分析", "解析特定论文的方法、实验和局限"),
    "technology-comparison": ("technical", "技术选型", "结合工程约束比较技术路线、框架或架构"),
    "industry-research": ("business", "行业研究", "市场规模、产业链与行业趋势"),
    "competitor-analysis": ("business", "竞品分析", "比较同类产品的定位、功能、定价和用户体验"),
    "fact-checking": ("information", "事实核查", "核实特定说法、数字或引语的真实性"),
}

ROUTING = (
    "若需要研究，按本轮主要任务选择一个skill。普通回答或不匹配时填general。"
    "根据任务目标判断，不能仅按领域词匹配。"
    + "。".join(f"{key}={hint}" for key, (_, _, hint) in CATALOG.items())
)

STAGES = {
    "brief": "规划", "plan": "规划", "replan": "规划",
    "query": "取证", "extract": "取证",
    "verify": "分析", "synthesize": "分析", "final_review": "分析",
    "compose": "报告",
}


def label(key: Skill) -> str:
    return "通用研究" if key == "general" else CATALOG[key][1]


@lru_cache(maxsize=len(CATALOG))
def _load(key: Skill) -> dict[str, str]:
    group, _, _ = CATALOG[key]
    text = files(__package__).joinpath(group, key, "SKILL.md").read_text(encoding="utf-8")
    return dict(section.strip().split("\n", 1) for section in text.split("\n## ")[1:])


def guidance(key: Skill | None, purpose: str) -> str:
    if not key or key == "general" or purpose not in STAGES:
        return ""
    step = _load(key)[STAGES[purpose]]
    return (f"\n研究方法（{label(key)}），仅采用与本题相关的建议，不扩大必答范围。遵守用户要求、检索范围、预算、证据规则和输出格式。"
            f"{step}")
