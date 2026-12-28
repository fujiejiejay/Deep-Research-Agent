"""通用深度调研 Agent 的黄金集评测器（eval.py）。

本文件 = 评测计划 + 黄金集 + 指标定义 + 评测骨架。当前为「设计态」，
未执行任何真实调研或模型判分；运行前需先完成 PLAN 中的准备步骤。

==========================================================
执行计划（PLAN）
==========================================================
阶段 0  准备
  - 启动 API + worker（python -m uvicorn ... / python -m deep_research.worker）
  - 黄金集关键事实已按官方口径改写，并标注来源机构、来源站点、as_of 与数值容差；
    执行前仍建议抽查 3–5 条，确认统计口径与发布时间。

阶段 1  采集（跑 agent，属于测试，暂不执行）
  - 对 GOLDEN_SET 每题提交一次「标准档」调研（depth=standard，预算见 RUN_BUDGET），
    或复用 scripts/benchmark.py 的快速档，看你要测哪种档位。
  - 记录 run_id、报告 markdown、usage / scheduling。

阶段 2  客观指标（无需模型，脚本直接算）
  - 报告产出率、端到端/活动时长、Token、检索数、模型调用数
  - 引用可回查率、来源权威占比、报告结构完整度

阶段 3  黄金集对齐 + 报告质量（LLM-as-judge，默认 deepseek-flash，与被测 high 档区分）
  - 关键事实召回率 recall、精确率 precision、F1、幻觉率
  - 报告质量 5 维 1-5 分：覆盖 / 相关 / 准确 / 结构 / 深度

阶段 4  汇总
  - 输出 eval-*.json / eval-*.csv，形成可复现、可写进简历的硬指标。

口径约定：
  - 「关键事实命中」= 报告中出现该事实且表述与标准一致（数值在容差内、无相反断言）。
  - 「幻觉」= 报告出现的关键数字/机构/因果无法在其引用材料中找到依据。
  - 判分必须声明裁判模型与 rubric，避免「自己夸自己」。
==========================================================
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from deep_research.services.sources import source_authority
from deep_research.settings import Settings

# ---------------------------------------------------------------------------
# 黄金集：10 题 × 5 条关键事实（初稿；数字为里程碑式表述，来源为权威机构）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    id: str
    text: str
    source: str
    source_url: str
    as_of: str
    tolerance: str = ""


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    domain: str
    question: str
    time_scope: str
    reference_answer: str
    facts: tuple[Fact, ...]


GOLDEN_SET: tuple[GoldenQuestion, ...] = (
    GoldenQuestion(
        "ev", "行业科技",
        "2023 年中国新能源汽车产业的产销、渗透率与出口表现如何？",
        "2023 全年",
        "2023 年中国新能源汽车产量 958.7 万辆、销量 949.5 万辆，连续 9 年全球第一；渗透率 31.6%；汽车出口 491 万辆，首次成为全球第一大汽车出口国，其中新能源汽车出口 120.3 万辆；比亚迪以 302.44 万辆销量居全球新能源车企第一。",
        (
            Fact("EV-1", "2023 年中国新能源汽车产量 958.7 万辆、销量 949.5 万辆，连续 9 年居全球第一", "中国汽车工业协会", "http://www.caam.org.cn/", "2024-01", "数值允许 ±1%"),
            Fact("EV-2", "2023 年中国新能源汽车渗透率为 31.6%", "中国汽车工业协会 / 乘联会", "http://www.caam.org.cn/", "2024-01", "±0.3 个百分点"),
            Fact("EV-3", "2023 年中国汽车出口 491 万辆，首次成为全球第一大汽车出口国", "海关总署 / 中国汽车工业协会", "http://www.customs.gov.cn/", "2024-01", "±1%"),
            Fact("EV-4", "2023 年中国新能源汽车出口 120.3 万辆", "中国汽车工业协会", "http://www.caam.org.cn/", "2024-01", "±1%"),
            Fact("EV-5", "比亚迪 2023 年新能源汽车销量 302.44 万辆，居全球新能源车企第一", "比亚迪公告 / 中国汽车工业协会", "https://www.byd.com/", "2024-01", "±1%"),
        ),
    ),
    GoldenQuestion(
        "hsr", "基础设施",
        "截至 2023 年底，中国高速铁路网规模与主要技术特征如何？",
        "截至 2023-12-31",
        "截至 2023 年底，中国高铁运营里程约 4.5 万公里，占全球高铁总里程三分之二以上，居世界第一；《中长期铁路网规划》提出“八纵八横”主通道；复兴号具有完全自主知识产权；京沪高铁复兴号按 350 公里/小时商业运营。",
        (
            Fact("HSR-1", "截至 2023 年底，中国高铁运营里程约 4.5 万公里，居世界第一", "中国国家铁路集团", "http://www.china-railway.com.cn/", "2024-01", "±0.2 万公里"),
            Fact("HSR-2", "中国高铁运营里程占全球高铁总里程三分之二以上", "中国国家铁路集团", "http://www.china-railway.com.cn/", "2024-01", "语义一致"),
            Fact("HSR-3", "《中长期铁路网规划》提出“八纵八横”高铁主通道", "国家铁路局 / 国家发展改革委", "https://www.nra.gov.cn/", "2016-07", "语义一致"),
            Fact("HSR-4", "复兴号是中国自主研发、具有完全自主知识产权的高速动车组", "中国国家铁路集团", "http://www.china-railway.com.cn/", "2023-12", "语义一致"),
            Fact("HSR-5", "京沪高铁复兴号实现 350 公里/小时商业运营", "中国国家铁路集团", "http://www.china-railway.com.cn/", "2017-09", "语义一致"),
        ),
    ),
    GoldenQuestion(
        "c919", "高端制造",
        "国产大飞机 C919 的研制、取证与商业运营进展如何（截至 2024 年底）？",
        "截至 2024-12-31",
        "C919 由中国商飞研制，是单通道干线客机，座级 158—192 座；2022 年 9 月 29 日取得中国民航局型号合格证；2023 年 5 月 28 日完成首次商业载客飞行（东航 MU9191，上海虹桥—北京首都）；截至 2024 年底已交付东航、国航、南航并开通商业航线。",
        (
            Fact("C919-1", "C919 由中国商飞研制，是单通道喷气式干线客机，座级 158—192 座", "中国商飞", "https://www.comac.cc/", "2024-12", "语义一致"),
            Fact("C919-2", "C919 于 2022 年 9 月 29 日取得中国民航局型号合格证（TC）", "中国民航局", "http://www.caac.gov.cn/", "2022-09", "日期精确"),
            Fact("C919-3", "2023 年 5 月 28 日 C919 完成首次商业载客飞行（东航 MU9191，上海虹桥—北京首都）", "中国东方航空 / 中国民航局", "https://www.ceair.com/", "2023-05", "日期精确"),
            Fact("C919-4", "2022 年 12 月 9 日全球首架 C919 交付中国东方航空", "中国商飞 / 中国东方航空", "https://www.comac.cc/", "2022-12", "日期精确"),
            Fact("C919-5", "截至 2024 年底，C919 已交付东航、国航、南航并开通商业航线", "公开交付记录 / 各航司公告", "http://www.caac.gov.cn/", "2024-12", "语义一致"),
        ),
    ),
    GoldenQuestion(
        "genai", "政策法规",
        "中国《生成式人工智能服务管理暂行办法》的发布、施行与核心监管要求是什么？",
        "2023-07 至 2023-08",
        "《生成式人工智能服务管理暂行办法》由国家网信办等七部门于 2023 年 7 月 13 日公布，2023 年 8 月 15 日起施行；要求对生成内容进行标识、对面向公众的服务履行安全评估/备案，强调发展与安全并重、包容审慎与分类分级监管。",
        (
            Fact("GENAI-1", "《生成式人工智能服务管理暂行办法》由国家网信办等七部门于 2023 年 7 月 13 日联合公布", "国家互联网信息办公室", "https://www.cac.gov.cn/", "2023-07", "日期精确"),
            Fact("GENAI-2", "该办法自 2023 年 8 月 15 日起施行", "国家互联网信息办公室", "https://www.cac.gov.cn/", "2023-08", "日期精确"),
            Fact("GENAI-3", "办法要求对生成内容进行标识，防范虚假信息传播", "《生成式人工智能服务管理暂行办法》", "https://www.cac.gov.cn/", "2023-08", "语义一致"),
            Fact("GENAI-4", "面向公众提供生成式人工智能服务需履行安全评估或备案等手续", "国家互联网信息办公室", "https://www.cac.gov.cn/", "2023-08", "语义一致"),
            Fact("GENAI-5", "办法强调发展与安全并重、包容审慎与分类分级监管", "《生成式人工智能服务管理暂行办法》", "https://www.cac.gov.cn/", "2023-08", "语义一致"),
        ),
    ),
    GoldenQuestion(
        "pop", "宏观经济",
        "2023 年中国人口总量、出生死亡与老龄化情况如何？",
        "2023 全年",
        "2023 年末全国人口 140967 万人，比上年末减少 208 万人；全年出生人口 902 万人、死亡人口 1110 万人，自然增长率 -1.48‰；60 岁及以上人口 29697 万人，占 21.1%；常住人口城镇化率 66.16%。",
        (
            Fact("POP-1", "2023 年末全国人口 140967 万人，比上年末减少 208 万人", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.1%"),
            Fact("POP-2", "2023 年出生人口 902 万人，死亡人口 1110 万人", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±1 万人"),
            Fact("POP-3", "2023 年人口自然增长率为 -1.48‰", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.05‰"),
            Fact("POP-4", "2023 年 60 岁及以上人口 29697 万人，占全国人口 21.1%", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.2 个百分点"),
            Fact("POP-5", "2023 年末常住人口城镇化率为 66.16%", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.2 个百分点"),
        ),
    ),
    GoldenQuestion(
        "lowalt", "政策产业",
        "中国低空经济的政策定位与主要载体是什么（截至 2024 年）？",
        "截至 2024-03",
        "2024 年政府工作报告首次写入“低空经济”，提出打造新增长引擎；2023 年中央经济工作会议提出打造低空经济等战略性新兴产业；eVTOL 是重要载体；亿航 EH216-S 于 2023 年先后取得民航局型号合格证和生产许可证。",
        (
            Fact("LOW-1", "2024 年政府工作报告首次写入“低空经济”，提出打造新增长引擎", "政府工作报告", "https://www.gov.cn/", "2024-03", "语义一致"),
            Fact("LOW-2", "2023 年中央经济工作会议提出打造低空经济等若干战略性新兴产业", "中央经济工作会议", "https://www.gov.cn/", "2023-12", "语义一致"),
            Fact("LOW-3", "eVTOL（电动垂直起降飞行器）是低空经济的重要载体", "中国民航局 / 行业文件", "http://www.caac.gov.cn/", "2024-03", "语义一致"),
            Fact("LOW-4", "2023 年 10 月，亿航 EH216-S 获得中国民航局型号合格证（TC），为全球首个载人无人驾驶 eVTOL 型号合格证", "中国民航局", "http://www.caac.gov.cn/", "2023-10", "日期精确"),
            Fact("LOW-5", "2023 年 12 月，亿航 EH216-S 获得中国民航局生产许可证（PC）", "中国民航局", "http://www.caac.gov.cn/", "2023-12", "日期精确"),
        ),
    ),
    GoldenQuestion(
        "5g", "基础设施",
        "截至 2023 年底，中国 5G 网络建设与用户发展情况如何？",
        "截至 2023-12-31",
        "截至 2023 年底，中国 5G 基站 337.7 万个、5G 移动电话用户 8.05 亿户，5G 基站占全球 60% 以上；5G 网络覆盖所有地级市城区并向县城、乡镇延伸；中国企业在 5G 标准必要专利声明中占比领先。",
        (
            Fact("5G-1", "截至 2023 年底，中国 5G 基站总数 337.7 万个", "工业和信息化部", "https://www.miit.gov.cn/", "2024-01", "±1%"),
            Fact("5G-2", "截至 2023 年底，5G 移动电话用户 8.05 亿户", "工业和信息化部", "https://www.miit.gov.cn/", "2024-01", "±1%"),
            Fact("5G-3", "中国 5G 基站数量占全球 60% 以上", "工业和信息化部 / GSMA", "https://www.miit.gov.cn/", "2024-01", "语义一致"),
            Fact("5G-4", "5G 网络已覆盖所有地级市城区，并向县城、乡镇延伸", "工业和信息化部", "https://www.miit.gov.cn/", "2024-01", "语义一致"),
            Fact("5G-5", "中国企业在 5G 标准必要专利声明中占比领先", "中国信息通信研究院", "http://www.caict.ac.cn/", "2024-01", "语义一致"),
        ),
    ),
    GoldenQuestion(
        "pv", "能源",
        "2023 年中国光伏新增装机与产业链地位如何？",
        "2023 全年",
        "2023 年中国光伏新增装机 216.88 GW，截至年底累计并网装机超过 600 GW；中国光伏组件产量占全球 80% 以上，多晶硅、硅片、电池片、组件各环节产能全球领先，并已进入平价上网阶段。",
        (
            Fact("PV-1", "2023 年中国光伏新增装机 216.88 GW", "国家能源局", "https://www.nea.gov.cn/", "2024-01", "±1%"),
            Fact("PV-2", "截至 2023 年底，中国光伏累计并网装机容量超过 600 GW", "国家能源局", "https://www.nea.gov.cn/", "2024-01", "语义一致"),
            Fact("PV-3", "中国光伏组件产量占全球 80% 以上", "中国光伏行业协会", "http://www.chinapv.org.cn/", "2024-02", "语义一致"),
            Fact("PV-4", "中国光伏已进入平价上网阶段", "国家能源局", "https://www.nea.gov.cn/", "2024-01", "语义一致"),
            Fact("PV-5", "多晶硅、硅片、电池片、组件各环节产能全球领先", "中国光伏行业协会", "http://www.chinapv.org.cn/", "2024-02", "语义一致"),
        ),
    ),
    GoldenQuestion(
        "gdp", "宏观经济",
        "2023 年中国宏观经济的主要指标与结构特征是什么？",
        "2023 全年",
        "2023 年中国 GDP 126.06 万亿元，同比增长 5.2%；CPI 同比上涨 0.2%；货物进出口总额 41.76 万亿元；城镇调查失业率平均 5.2%；最终消费支出是拉动经济增长的主要动力。",
        (
            Fact("GDP-1", "2023 年中国 GDP 126.06 万亿元，同比增长 5.2%", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.1 万亿元 / ±0.1 个百分点"),
            Fact("GDP-2", "2023 年居民消费价格指数（CPI）同比上涨 0.2%", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.1 个百分点"),
            Fact("GDP-3", "2023 年货物进出口总额 41.76 万亿元", "海关总署", "http://www.customs.gov.cn/", "2024-01", "±1%"),
            Fact("GDP-4", "2023 年全国城镇调查失业率平均 5.2%", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "±0.1 个百分点"),
            Fact("GDP-5", "最终消费支出是拉动经济增长的主要动力", "国家统计局", "https://www.stats.gov.cn/", "2024-01", "语义一致"),
        ),
    ),
    GoldenQuestion(
        "semi", "行业科技",
        "2023 年全球半导体市场格局与中国半导体产业位置如何？",
        "2023 全年",
        "2023 年全球半导体销售额 5268 亿美元，同比下降 8.2%；中国集成电路进口额约 3494 亿美元，是全球最大半导体消费市场之一；中芯国际是中国大陆最大晶圆代工企业；半导体设备、EDA 等领域国产替代持续推进。",
        (
            Fact("SEMI-1", "2023 年全球半导体销售额 5268 亿美元，同比下降 8.2%", "美国半导体行业协会（SIA）", "https://www.semiconductors.org/", "2024-02", "±1%"),
            Fact("SEMI-2", "2023 年中国集成电路进口额约 3494 亿美元", "海关总署", "http://www.customs.gov.cn/", "2024-01", "±1%"),
            Fact("SEMI-3", "中国是全球最大的半导体消费市场之一，约占全球三分之一", "SIA / 行业报告", "https://www.semiconductors.org/", "2024-02", "语义一致"),
            Fact("SEMI-4", "中芯国际是中国大陆最大的晶圆代工企业", "中芯国际 / 行业报告", "https://www.smics.com/", "2024-03", "语义一致"),
            Fact("SEMI-5", "半导体设备、EDA 等领域国产替代持续推进", "行业报告 / 权威媒体", "https://www.miit.gov.cn/", "2024-03", "语义一致"),
        ),
    ),
)


# ---------------------------------------------------------------------------
# 指标定义（口径 + 类型 + 算法说明）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Metric:
    name: str
    kind: str          # objective | judge_alignment | judge_quality
    definition: str
    formula: str


METRICS: tuple[Metric, ...] = (
    Metric("report_yield", "objective", "报告是否产出（1/0）", "status in {completed, partial}"),
    Metric("wall_seconds", "objective", "端到端墙钟时长", "submit -> terminal"),
    Metric("active_seconds", "objective", "累计活动执行时长", "scheduling.active_seconds"),
    Metric("tokens", "objective", "已确认模型 Token", "usage.tokens"),
    Metric("model_calls", "objective", "模型调用次数", "len(calls)"),
    Metric("searches", "objective", "检索/正文提取请求次数", "usage.searches"),
    Metric("citation_validity", "objective", "正文引用可回查率（%）", "正文 [E n] 全都能定位到原文 / 总数"),
    Metric("authority_ratio", "objective", "来源权威占比（official/media/web）", "按域名分级统计"),
    Metric("structure_completeness", "objective", "报告结构完整度（0-1）", "摘要/方法/章节/结论/局限/引用 命中数/6"),
    Metric("fact_recall", "judge_alignment", "关键事实召回率", "命中的关键事实 / 5"),
    Metric("fact_precision", "judge_alignment", "关键断言精确率", "正确且有依据的断言 / 核心断言总数"),
    Metric("f1", "judge_alignment", "关键事实 F1", "2 * P * R / (P + R)"),
    Metric("hallucination_rate", "judge_alignment", "幻觉率", "无依据/错误断言数 / 核心断言总数"),
    Metric("quality_coverage", "judge_quality", "覆盖度（1-5）", "关键事实覆盖 + 必答问题回答"),
    Metric("quality_relevance", "judge_quality", "相关性（1-5）", "是否切题、不跑偏"),
    Metric("quality_accuracy", "judge_quality", "准确性（1-5）", "数字/机构/因果是否与来源一致"),
    Metric("quality_structure", "judge_quality", "结构可读性（1-5）", "层次、引用、局限是否清晰"),
    Metric("quality_depth", "judge_quality", "深度（1-5）", "是否有分析、交叉验证、局限说明"),
)

# 一套预先声明的通过线，避免跑完再挑指标。
THRESHOLDS = {
    "report_yield": 0.8,
    "citation_validity": 95.0,
    "fact_recall": 0.6,
    "hallucination_rate": 0.1,
    "quality_average": 3.5,
}

# 评测档位（默认标准档，可被 CLI 覆盖）
RUN_BUDGET = {
    "max_search_calls": 30,
    "max_elapsed_seconds": 900,
    "max_parallel_tasks": 4,
    "max_replans": 2,
    "max_model_calls": 120,
}

# 判分模型刻意与被测 high 档区分：agent 用 pro 时，judge 用 flash，降低自评偏差。
JUDGE_MODEL = "deepseek-flash"

# ---------------------------------------------------------------------------
# 客观指标（无需模型）
# ---------------------------------------------------------------------------

def citation_validity(markdown: str) -> float:
    """正文每个 [E n] 是否都能在引用区定位到对应原文摘录。"""
    if not markdown:
        return 0.0
    body, marker, refs = markdown.partition("## 引用与原文")
    if not marker:
        body, marker, refs = markdown.partition("## References")
    labels = set(re.findall(r"\bE(\d+)\b", body))
    defined = set(re.findall(r"^- \*\*E(\d+)\*\*", refs, re.M))
    valid = len(labels & defined)
    return round(valid / len(labels) * 100, 1) if labels else 0.0


def structure_completeness(markdown: str) -> float:
    sections = ("## 摘要", "## 研究范围与方法", "## 结论", "## 冲突与局限", "## 引用与原文", "## 仍待核实")
    hits = sum(section in markdown for section in sections)
    return round(hits / len(sections), 3)


# ---------------------------------------------------------------------------
# LLM-as-judge（判分；默认不执行，仅定义 prompt 与调用接口）
# ---------------------------------------------------------------------------

def build_judge_prompt(question: str, facts: tuple[Fact, ...], markdown: str,
                       reference_answer: str = "") -> str:
    facts_text = "\n".join(
        f"F{i + 1} [{fact.id}] {fact.text}（来源：{fact.source}；截至：{fact.as_of}；容差：{fact.tolerance or '语义一致'}）"
        for i, fact in enumerate(facts)
    )
    reference = f"\n参考要点（仅供判定，不要求报告逐字复述）：\n{reference_answer}\n" if reference_answer else ""
    return (
        "你是深度调研报告的评审员。根据给定报告，逐条判断下列「关键事实」是否被报告覆盖且表述正确。\n"
        "「覆盖」= 报告出现该事实且与标准表述一致（数值在容差内、无相反断言）；\n"
        "「表述正确」= 未歪曲、未张冠李戴、未引入相反结论。\n\n"
        f"题目：{question}\n\n关键事实：\n{facts_text}\n{reference}\n报告：\n{markdown[:24000]}\n\n"
        "只输出 JSON，不要解释。格式：\n"
        '{"hits": ["F1","F3"], '
        '"precision": 0.0-1.0, '
        '"hallucinated": ["报告中断言1", "断言2"], '
        '"quality": {"coverage":1-5,"relevance":1-5,"accuracy":1-5,"structure":1-5,"depth":1-5}}'
    )


def _parse_json(raw: str) -> dict:
    """Accept plain JSON, fenced JSON, or JSON with surrounding prose."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def judge_report(
    question: str,
    facts: tuple[Fact, ...],
    markdown: str,
    client: Callable[[str], str] | None,
    reference_answer: str = "",
) -> dict:
    """返回 {recall, precision, f1, hallucination_rate, quality}。

    client 为一个可调用对象：接收 prompt，返回模型输出文本（JSON）。
    未提供 client 时返回空结构（设计态，不真正判分）。
    """
    if client is None:
        return {"recall": None, "precision": None, "f1": None, "hallucination_rate": None, "quality": {}}
    raw = client(build_judge_prompt(question, facts, markdown, reference_answer))
    try:
        payload = _parse_json(raw)
    except (ValueError, TypeError):
        return {"recall": None, "precision": None, "f1": None, "hallucination_rate": None, "quality": {}}
    hits = set(payload.get("hits", []))
    recall = len(hits) / len(facts) if facts else 0.0
    precision = float(payload.get("precision", 0.0))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "f1": round(f1, 3),
        "hallucination_rate": round(1.0 - precision, 3),
        "quality": payload.get("quality", {}),
    }


def default_judge_client(settings, model: str = JUDGE_MODEL) -> Callable[[str], str]:
    """用 openai 兼容接口调用指定的判分模型。"""
    def ask(prompt: str) -> str:
        url = settings.model_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {settings.model_api_key.get_secret_value()}"}
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2000,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        if model.lower().startswith("deepseek"):
            payload["thinking"] = {"type": "disabled"}
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        request.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.load(response)
        return data["choices"][0]["message"]["content"]
    return ask


# ---------------------------------------------------------------------------
# 评测骨架（采集 -> 客观指标 -> 判分 -> 汇总）；当前不自动执行
# ---------------------------------------------------------------------------

def evaluate_run(question: GoldenQuestion, run_id: str, markdown: str,
                 judge_client: Callable[[str], str] | None = None) -> dict:
    """对单个已跑完的 run 计算指标。markdown 从 API /report.md 取得。"""
    objective = {
        "citation_validity": citation_validity(markdown),
        "structure_completeness": structure_completeness(markdown),
    }
    judged = judge_report(question.question, question.facts, markdown, judge_client,
                          question.reference_answer)
    return {"id": question.id, "question": question.question, "run_id": run_id,
            "report_yield": 1.0 if markdown else 0.0,
            "objective": objective, **judged}


def _call(base: str, path: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    if os.getenv("EVAL_API_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["EVAL_API_TOKEN"]
    request = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def evaluate_payload(question: GoldenQuestion, detail: dict, report_payload: dict,
                     judge_client: Callable[[str], str] | None) -> dict:
    """Compute all objective metrics from a finished run payload."""
    markdown = report_payload.get("markdown") or ""
    citations = report_payload.get("citations") or {}
    claims = list((report_payload.get("claims") or {}).values())
    supported = [c for c in claims if c.get("verdict") == "supported"]
    traced = sum(any(link.get("relation") == "supports" and link.get("evidence_id") in citations
                     for link in claim.get("evidence", [])) for claim in supported)
    counts = Counter()
    for citation in citations.values():
        source = citation.get("source") if isinstance(citation, dict) else None
        url = source.get("url") if isinstance(source, dict) else ""
        counts[source_authority(url or "")] += 1
    total_citations = sum(counts.values())
    if markdown:
        judged = judge_report(question.question, question.facts, markdown, judge_client,
                              question.reference_answer)
    else:
        judged = {"recall": 0.0, "precision": 0.0, "f1": 0.0, "hallucination_rate": 0.0, "quality": {}}
    narrative = (report_payload.get("report") or {}).get("narrative") or {}
    usage = detail.get("usage") or {}
    scheduling = detail.get("scheduling") or {}
    return {
        "id": question.id,
        "question": question.question,
        "run_id": (detail.get("run") or {}).get("id"),
        "status": (detail.get("run") or {}).get("status"),
        "report_yield": 1.0 if markdown else 0.0,
        "active_seconds": round(scheduling.get("active_seconds") or 0, 1),
        "tokens": usage.get("tokens") or 0,
        "searches": usage.get("searches") or 0,
        "objective": {
            "citation_validity": citation_validity(markdown),
            "structure_completeness": structure_completeness(markdown),
            "claim_citation_coverage": round(traced * 100 / len(supported), 1) if supported else 0.0,
            "verification": (report_payload.get("report") or {}).get("verification"),
            "authority_ratio": round((counts["official"] + counts["media"]) / total_citations * 100, 1) if total_citations else None,
            "official": counts["official"],
            "media": counts["media"],
            "web": counts["web"],
            "citations": total_citations,
        },
        "report_chars": len(markdown),
        "sections": len(narrative.get("sections", [])) if narrative else len((report_payload.get("report") or {}).get("sections", [])),
        "unanswered": len((report_payload.get("report") or {}).get("unanswered_required_questions", [])),
        "quality": judged.get("quality") or {},
        "recall": judged.get("recall"),
        "precision": judged.get("precision"),
        "f1": judged.get("f1"),
        "hallucination_rate": judged.get("hallucination_rate"),
    }


def run_one(base: str, question: GoldenQuestion, args, judge_client) -> dict:
    started = time.monotonic()
    status, created = _call(base, "/api/runs", "POST", {
        "question": question.question,
        "depth": args.depth,
        "review_plan": False,
        "budget": args.budget,
    })
    if status not in (200, 202):
        return {"id": question.id, "question": question.question, "status": f"submit-{status}",
                "error": str(created)[:300], "report_yield": 0.0}
    run_id = created["id"]
    detail = {}
    while time.monotonic() - started <= args.timeout:
        status, detail = _call(base, "/api/runs/" + run_id)
        if status == 200 and (detail.get("run") or {}).get("status") in {"completed", "partial", "failed", "cancelled"}:
            break
        time.sleep(args.interval)
    wall = round(time.monotonic() - started, 1)
    detail = detail if isinstance(detail, dict) else {}
    if (detail.get("run") or {}).get("status") not in {"completed", "partial", "failed", "cancelled"}:
        return {"id": question.id, "question": question.question, "run_id": run_id,
                "status": "timeout", "wall_seconds": wall, "report_yield": 0.0}
    status, report_payload = _call(base, "/api/runs/" + run_id + "/report")
    report_payload = report_payload if status == 200 and isinstance(report_payload, dict) else {}
    _, calls_payload = _call(base, "/api/runs/" + run_id + "/calls")
    calls_payload = calls_payload if isinstance(calls_payload, dict) else {}
    row = evaluate_payload(question, detail, report_payload, judge_client)
    row.update({
        "run_id": run_id,
        "status": (detail.get("run") or {}).get("status"),
        "wall_seconds": wall,
        "model_calls": len(calls_payload.get("calls", [])),
    })
    return row


def summarize(rows: list[dict]) -> dict:
    """Aggregate per-question metrics; None values are ignored, not counted as zero."""
    def average(values):
        numbers = [value for value in values if isinstance(value, (int, float))]
        return round(sum(numbers) / len(numbers), 3) if numbers else None

    quality = [
        value for row in rows for value in (row.get("quality") or {}).values()
        if isinstance(value, (int, float))
    ]
    return {
        "n": len(rows),
        "judged": sum(row.get("recall") is not None and row.get("hallucination_rate") is not None
                      and bool(row.get("quality")) for row in rows),
        "report_yield": average([row.get("report_yield") for row in rows]),
        "citation_validity": average([(row.get("objective") or {}).get("citation_validity") for row in rows]),
        "authority_ratio": average([(row.get("objective") or {}).get("authority_ratio") for row in rows]),
        "structure_completeness": average([(row.get("objective") or {}).get("structure_completeness") for row in rows]),
        "fact_recall": average([row.get("recall") for row in rows]),
        "fact_precision": average([row.get("precision") for row in rows]),
        "f1": average([row.get("f1") for row in rows]),
        "hallucination_rate": average([row.get("hallucination_rate") for row in rows]),
        "quality_average": average(quality),
    }


def gate(summary: dict) -> dict:
    """Apply the pre-declared thresholds; missing metrics fail closed."""
    checks = {
        "report_yield": summary.get("report_yield"),
        "citation_validity": summary.get("citation_validity"),
        "fact_recall": summary.get("fact_recall"),
        "hallucination_rate": summary.get("hallucination_rate"),
        "quality_average": summary.get("quality_average"),
    }
    passed = {"judge_coverage": bool(summary.get("n")) and summary.get("judged") == summary.get("n")}
    for key, threshold in THRESHOLDS.items():
        value = checks.get(key)
        if key == "hallucination_rate":
            passed[key] = value is not None and value <= threshold
        else:
            passed[key] = value is not None and value >= threshold
    return {"checks": checks, "passed": passed, "all_passed": all(passed.values())}


def _flat_row(row: dict) -> dict:
    flat = {key: value for key, value in row.items() if key not in {"objective", "quality"}}
    flat.update({f"objective_{key}": value for key, value in (row.get("objective") or {}).items()})
    flat.update({f"quality_{key}": value for key, value in (row.get("quality") or {}).items()})
    return flat


def _write_results(out: Path, rows: list[dict], summary: dict | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"rows": rows}
    if summary is not None:
        payload["summary"] = summary
    out.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    flat = [_flat_row(row) for row in rows]
    if flat:
        fieldnames = list(dict.fromkeys(key for row in flat for key in row))
        with out.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat)


def main() -> None:
    parser = argparse.ArgumentParser(description="黄金集评测器")
    parser.add_argument("--run", action="store_true", help="真正提交调研并判分；不加则只打印计划")
    parser.add_argument("--recover", action="store_true", help="从已有结果 JSON 重新拉取报告并重算指标")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--questions", default="0,1,2,3,4,5,6,7,8,9", help="逗号分隔的题目序号")
    parser.add_argument("--depth", default="standard", choices=("quick", "standard", "deep"))
    parser.add_argument("--judge-model", default=JUDGE_MODEL, help="判分模型，默认 deepseek-flash")
    parser.add_argument("--timeout", type=int, default=1050, help="单题等待上限（秒）")
    parser.add_argument("--interval", type=float, default=10, help="轮询间隔（秒）")
    parser.add_argument("--max-searches", type=int, help="覆盖检索预算")
    parser.add_argument("--max-elapsed", type=int, help="覆盖单题执行时间预算（秒）")
    parser.add_argument("--max-model-calls", type=int, help="覆盖模型调用预算")
    parser.add_argument("--out", default="eval-results", help="结果文件名前缀（生成 .json/.csv）")
    args = parser.parse_args()
    args.budget = dict(RUN_BUDGET)
    if args.max_searches is not None:
        args.budget["max_search_calls"] = args.max_searches
    if args.max_elapsed is not None:
        args.budget["max_elapsed_seconds"] = args.max_elapsed
    if args.max_model_calls is not None:
        args.budget["max_model_calls"] = args.max_model_calls

    if args.recover:
        source = Path(args.out).with_suffix(".json")
        rows = json.loads(source.read_text(encoding="utf-8"))["rows"]
        by_id = {question.id: question for question in GOLDEN_SET}
        settings = Settings()
        judge_client = default_judge_client(settings, args.judge_model)
        for index, row in enumerate(rows):
            question = by_id.get(row.get("id"))
            run_id = row.get("run_id")
            if question is None or not run_id:
                continue
            status, detail = _call(args.base_url, "/api/runs/" + run_id)
            if status != 200 or not isinstance(detail, dict):
                continue
            status, report_payload = _call(args.base_url, "/api/runs/" + run_id + "/report")
            report_payload = report_payload if status == 200 and isinstance(report_payload, dict) else {}
            _, calls_payload = _call(args.base_url, "/api/runs/" + run_id + "/calls")
            calls_payload = calls_payload if isinstance(calls_payload, dict) else {}
            rebuilt = evaluate_payload(question, detail, report_payload, judge_client)
            rebuilt.update({
                "run_id": run_id,
                "status": (detail.get("run") or {}).get("status"),
                "wall_seconds": row.get("wall_seconds"),
                "model_calls": len(calls_payload.get("calls", [])),
            })
            rows[index] = rebuilt
            print(f"[recover] {question.id} -> {rebuilt['status']} / report={rebuilt['report_yield']}", flush=True)
        summary = summarize(rows)
        verdict = gate(summary)
        _write_results(Path(args.out).with_name(Path(args.out).name + "-recovered"), rows, summary)
        print("\n=== recovered summary ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return

    if args.run:
        settings = Settings()
        judge_client = default_judge_client(settings, args.judge_model)
        indexes = [int(value) for value in args.questions.split(",") if value.strip()]
        rows, out = [], Path(args.out)
        for index in indexes:
            question = GOLDEN_SET[index]
            print(f"\n[{index}] {question.id} · {question.question}", flush=True)
            row = run_one(args.base_url, question, args, judge_client)
            rows.append(row)
            print(json.dumps(_flat_row(row), ensure_ascii=False), flush=True)
            _write_results(out, rows)
        summary = summarize(rows)
        verdict = gate(summary)
        _write_results(out, rows, summary)
        print("\n=== summary ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("=== gate ===")
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return

    plan = {
        "stage": "design",
        "golden_set_size": len(GOLDEN_SET),
        "facts_per_question": 5,
        "metrics": [{"name": m.name, "kind": m.kind, "formula": m.formula} for m in METRICS],
        "thresholds": THRESHOLDS,
        "judge_model": args.judge_model,
        "run_budget": args.budget,
        "questions": [{"id": q.id, "domain": q.domain, "question": q.question,
                       "time_scope": q.time_scope, "reference_answer": q.reference_answer,
                       "facts": [{"id": f.id, "text": f.text, "source": f.source,
                                  "source_url": f.source_url, "as_of": f.as_of,
                                  "tolerance": f.tolerance} for f in q.facts]}
                      for q in GOLDEN_SET],
        "note": "关键事实已按官方口径改写；执行前建议抽查 3–5 条确认统计口径。",
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"黄金集：{len(GOLDEN_SET)} 题 × 5 条关键事实")
    for q in GOLDEN_SET:
        print(f"  [{q.id}] {q.domain} · {q.question}")
    print(f"\n指标共 {len(METRICS)} 项：")
    for m in METRICS:
        print(f"  - {m.name:24s} [{m.kind}] {m.formula}")
    print(f"\n判分模型：{args.judge_model}（与被测 high 档区分，降低自评偏差）")
    print(f"计划与黄金集已写入 {Path(args.out).with_suffix('.json')}。当前为设计态，未执行任何调研或判分。")


if __name__ == "__main__":
    main()
