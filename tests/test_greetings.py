"""First-turn chat and worker configuration regressions; all providers mocked."""
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import httpx
import test_conversations as fixtures
from online_fixtures import make_provider
from deep_research.adapters.providers import LiveProvider, ProviderError
from deep_research.domain.run import ResearchRun, RunStatus
from deep_research.persistence.runs import now
from deep_research.settings import Settings
from deep_research.worker import main, process_next


class GreetingTests(unittest.TestCase):
    setUp = fixtures.ConversationTests.setUp

    def run_greeting(self, legacy=False):
        if legacy:
            moment=now();run=ResearchRun(id=uuid4(),owner_id=self.application.settings.workspace_owner,user_question='你好',
                budget=self.application.settings.default_budget,status=RunStatus.QUEUED,created_at=moment,updated_at=moment)
            self.application.runs.create(run);run_id=str(run.id)
        else:
            response=self.client.post('/api/runs',json={'question':'你好'});self.assertEqual(response.status_code,202);run_id=response.json()['id']
        self.application.settings.tavily_api_key=None
        provider=make_provider(self.application.settings);self.addCleanup(provider.close)
        graph=Mock()
        self.assertTrue(process_next(self.application,provider,graph,None))
        graph.invoke.assert_not_called()
        data=self.client.get('/api/runs/'+run_id).json()
        self.assertEqual(data['run']['status'],'completed')
        self.assertEqual(data['usage']['searches'],0)
        self.assertEqual(data['tasks'],[])
        self.assertIn('你好',data['assistant_answer'])

    def test_new_greeting_works_without_tavily(self):self.run_greeting()
    def test_already_queued_legacy_greeting_is_recovered(self):self.run_greeting(legacy=True)

    def test_missing_mcp_url_fails_only_when_searching(self):
        settings=Settings(_env_file=None,model='test',model_api_key='fake',tavily_api_key=None)
        transport=Mock(spec=httpx.BaseTransport)
        provider=LiveProvider(settings,transport=transport);self.addCleanup(provider.close)
        with self.assertRaisesRegex(ProviderError,'RESEARCH_MCP_SERVER_URL'):provider.search('test')
        with self.assertRaisesRegex(ProviderError,'RESEARCH_MCP_SERVER_URL'):provider.extract([])
        transport.handle_request.assert_not_called()

    def test_wrong_glm_endpoint_is_diagnosed_before_any_request(self):
        settings=Settings(_env_file=None,model='glm-4.7-flash',model_api_key='fake',model_base_url='https://api.deepseek.com')
        with self.assertRaisesRegex(ValueError,'open.bigmodel.cn'):LiveProvider(settings)

    def test_preflight_does_not_assemble_or_claim_work(self):
        provider=Mock()
        with patch('deep_research.worker.logging.basicConfig'), patch('deep_research.worker.Settings',return_value=Settings(_env_file=None)), patch('deep_research.worker.provider_for',return_value=provider), patch('deep_research.worker.assemble') as assemble:
            main(['--check'])
            assemble.assert_not_called();provider.close.assert_called_once()
