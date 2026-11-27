"""Regressions for malformed outputs observed from the real configured model."""
import os
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import Mock
import test_provider_responses as execution
from deep_research.adapters.providers import ModelReply
from deep_research.domain.run import ResearchBrief
from deep_research.graph.nodes.parse_request import parse_request
from deep_research.graph.nodes.plan_research import plan_research
from deep_research.persistence.runs import replace

class LiveContractTests(TestCase):
    setUp=execution.ExecutionTests.setUp

    def test_empty_brief_requirements_keep_a_core_target(self):
        self.ctx.provider=Mock()
        self.ctx.provider.ask.return_value=ModelReply({'question':'Core research target','required_questions':['  ']},(20,10))
        parse_request({},SimpleNamespace(context=self.ctx))
        self.assertEqual(self.ctx.read().run.brief.required_questions,('Core research target',))

    def test_invalid_covers_are_corrected_with_receipted_bounded_retry(self):
        self.ctx.change(lambda r:setattr(r,'run',replace(r.run,brief=ResearchBrief(question='Study',required_questions=('Goal',)))))
        self.ctx.provider=Mock()
        self.ctx.provider.ask.side_effect=[ModelReply({'tasks':[{'question':'Study','query':'source','covers':[1]}]},(20,10)),
            ModelReply({'tasks':[{'question':'Study','query':'source','covers':[0]}]},(20,10))]
        plan_research({},SimpleNamespace(context=self.ctx))
        record=self.ctx.read()
        self.assertEqual(len(record.tasks),1)
        self.assertEqual([c.status for c in record.model_calls],['invalid','succeeded'])
        self.assertEqual(record.charged_tokens,60)

    def test_forward_dependency_is_corrected_before_any_plan_is_saved(self):
        self.ctx.change(lambda r:setattr(r,'run',replace(r.run,brief=ResearchBrief(question='Study',required_questions=('Goal',)))))
        self.ctx.provider=Mock()
        self.ctx.provider.ask.side_effect=[ModelReply({'tasks':[{'question':'Study','query':'source','covers':[0],'depends_on':[0]}]},(20,10)),
            ModelReply({'tasks':[{'question':'Study','query':'source','covers':[0]}]},(20,10))]
        plan_research({},SimpleNamespace(context=self.ctx))
        record=self.ctx.read()
        self.assertEqual(len(record.plans),1);self.assertEqual(len(record.tasks),1)
        self.assertEqual([c.status for c in record.model_calls],['invalid','succeeded'])

@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL URL not configured')
class PostgresLiveContractTests(LiveContractTests):
    def setUp(self):
        from test_allocation import setup_postgres_execution
        setup_postgres_execution(self)
