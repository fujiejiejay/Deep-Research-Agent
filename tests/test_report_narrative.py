"""Narrative report composition from verified claims, with deterministic fallbacks."""
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

import test_mechanisms as mechanisms
from online_fixtures import make_provider
from deep_research.adapters.providers import ModelReply, ProviderError
from deep_research.domain.plan import PlanVersion
from deep_research.graph.nodes.verify_evidence import _review_task
from deep_research.graph.nodes.write_report import _compose
from deep_research.persistence.runs import now
from deep_research.services.reports import _requirement_question, build_report, render_markdown, report_claim_ids


class NarrativeReportTests(TestCase):
    setUp = mechanisms.EvidenceTests.setUp
    populate = mechanisms.EvidenceTests.populate

    def verified_report(self, count=4):
        task_id, _, _, _ = self.populate(count)
        self.ctx.provider = make_provider(self.application.settings)
        self.addCleanup(self.ctx.provider.close)
        _review_task(self.ctx, task_id)
        self.ctx.change(lambda record: record.plans.append(PlanVersion(
            id=uuid4(), run_id=record.run.id, version=1, task_ids=(task_id,), reason='test', created_at=now())))
        report = build_report(self.ctx.read())
        self.assertIsNotNone(report)
        return report

    def compose(self, payload):
        report = self.verified_report()
        self.ctx.provider = Mock()
        self.ctx.provider.ask.return_value = ModelReply(payload, (20, 10))
        return _compose(self.ctx, report)

    def test_valid_blocks_are_kept_and_invalid_refs_are_dropped(self):
        report = self.compose({
            'title': '实验方法与依据评估',
            'summary': [{'text': '这些证据共同说明了研究方法与实验依据的主要结论。', 'claim_refs': ['c1', 'c2']}],
            'sections': [{'title': '实验设计', 'blocks': [
                {'text': '现有证据显示该方法在公开基准上进行了可复现的实验评估。', 'claim_refs': ['c3']},
                {'text': '这条结论引用了不存在的编号，应该被丢弃。', 'claim_refs': ['c99']},
            ]}],
            'conclusion': [{'text': '总体来看，现有证据支持该方法已经过公开基准上的实验验证。', 'claim_refs': ['c1']}],
        })
        self.assertIsNotNone(report.narrative)
        self.assertEqual(report.title, '实验方法与依据评估')
        self.assertEqual(len(report.narrative.summary), 1)
        self.assertEqual(len(report.narrative.summary[0].claim_ids), 2)
        self.assertEqual(len(report.narrative.sections), 1)
        self.assertEqual(len(report.narrative.sections[0].blocks), 1)
        record = self.ctx.read()
        self.assertTrue(all(key in record.claims for key in report_claim_ids(report)))
        markdown = render_markdown(record, report)
        for heading in ('## 摘要', '## 研究范围与方法', '## 实验设计', '## 结论'):
            self.assertIn(heading, markdown)
        self.assertIn('**[', markdown)

    def test_model_failure_falls_back_to_verified_claim_list(self):
        report = self.verified_report()
        self.ctx.provider = Mock()
        self.ctx.provider.ask.side_effect = ProviderError('compose unavailable', usage=(0, 0))
        composed = _compose(self.ctx, report)
        self.assertIsNone(composed.narrative)
        markdown = render_markdown(self.ctx.read(), composed)
        self.assertNotIn('## 摘要', markdown)
        self.assertIn('## 结论摘要', markdown)

    def test_all_invalid_refs_are_rejected_instead_of_publishing_uncited_prose(self):
        report = self.compose({
            'summary': [{'text': '这条摘要引用了不存在的编号，不能进入报告。', 'claim_refs': ['c99']}],
            'sections': [{'title': '无效章节', 'blocks': [
                {'text': '这条正文同样引用了不存在的编号，不能进入报告。', 'claim_refs': ['c98']},
            ]}],
            'conclusion': [],
        })
        self.assertIsNone(report.narrative)

    def test_many_refs_are_trimmed_instead_of_rejecting_the_whole_report(self):
        report = self.verified_report(count=6)
        self.ctx.provider = Mock()
        self.ctx.provider.ask.return_value = ModelReply({
            'summary': [{'text': '这些证据共同说明了研究方法与实验依据的主要结论。', 'claim_refs': ['c1', 'c2', 'c3', 'c4', 'c5', 'c6']}],
            'sections': [{'title': '实验设计', 'blocks': [
                {'text': '现有证据显示该方法在公开基准上进行了可复现的实验评估。', 'claim_refs': ['c1', 'c2', 'c3', 'c4', 'c5']},
            ]}],
            'conclusion': [],
        }, (20, 10))
        composed = _compose(self.ctx, report)
        self.assertIsNotNone(composed.narrative)
        self.assertEqual(len(composed.narrative.summary[0].claim_ids), 6)
        self.assertEqual(len(composed.narrative.sections[0].blocks[0].claim_ids), 5)

    def test_requirement_label_keeps_only_the_question(self):
        self.assertEqual(
            _requirement_question('负责范围说明；必答事项：宁德时代2026年的量产节点是什么？'),
            '宁德时代2026年的量产节点是什么？',
        )
        self.assertEqual(_requirement_question('没有前缀的问题'), '没有前缀的问题')

    def test_legacy_report_without_narrative_still_validates(self):
        report = self.verified_report()
        self.assertIsNone(report.narrative)
        self.assertIn('## 结论摘要', render_markdown(self.ctx.read(), report))
