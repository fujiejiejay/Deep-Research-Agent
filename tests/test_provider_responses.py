"""Model JSON failures, bounded retries, usage accounting, and online workflow with mocked HTTP."""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from online_fixtures import QUESTION, make_provider
from deep_research.adapters.providers import LiveProvider, ProviderError
from deep_research.bootstrap import assemble
from deep_research.domain.run import ResearchRun, RunStatus
from deep_research.graph.nodes.parse_request import ParsedRequest
from deep_research.persistence.runs import now
from deep_research.services.execution import Execution
from deep_research.settings import Settings
from deep_research.worker import process_next, worker_runtime


def response(content='{"question":"test"}', finish='stop', usage=True):
    body = {'choices': [{'message': {'content': content, 'reasoning_content': 'private reasoning'}, 'finish_reason': finish}]}
    if usage:
        body['usage'] = {'prompt_tokens': 20, 'completion_tokens': 10}
    return body


class ProviderTests(unittest.TestCase):
    def provider(self, body, **options):
        self.requests = []
        def handler(request):
            self.requests.append(json.loads(request.content))
            return httpx.Response(200, json=body)
        settings = Settings(_env_file=None, mode='live', model='test', model_api_key='fake', tavily_api_key='fake', **options)
        provider = LiveProvider(settings, transport=httpx.MockTransport(handler))
        self.addCleanup(provider.close)
        return provider

    def ask(self, provider):
        return provider.ask('brief', 'Return JSON', {}, ParsedRequest.model_json_schema(), 1200)

    def test_valid_json_and_default_compatibility(self):
        reply = self.ask(self.provider(response()))
        self.assertEqual(reply.payload, {'question': 'test'})
        self.assertEqual(reply.usage, (20, 10))
        self.assertNotIn('thinking', self.requests[0])

    def test_explicit_thinking_disabled_and_max_tokens(self):
        self.ask(self.provider(response(), model_thinking='disabled', model_token_parameter='max_tokens'))
        self.assertEqual(self.requests[0]['thinking'], {'type': 'disabled'})
        self.assertEqual(self.requests[0]['max_tokens'], 1200)
        self.assertNotIn('max_completion_tokens', self.requests[0])

    def test_blank_content_is_retryable_and_preserves_usage(self):
        for content in (None, '', '   '):
            with self.subTest(content=content):
                with self.assertRaises(ProviderError) as raised:
                    self.ask(self.provider(response(content)))
                self.assertTrue(raised.exception.retryable)
                self.assertEqual(raised.exception.usage, (20, 10))

    def test_invalid_json_is_retryable(self):
        with self.assertRaises(ProviderError) as raised:
            self.ask(self.provider(response('{bad json')))
        self.assertTrue(raised.exception.retryable)

    def test_array_is_not_an_object(self):
        with self.assertRaises(ProviderError) as raised:
            self.ask(self.provider(response('[]')))
        self.assertTrue(raised.exception.retryable)

    def test_truncation_is_diagnosed_without_repeating_same_limit(self):
        with self.assertRaises(ProviderError) as raised:
            self.ask(self.provider(response('', finish='length')))
        self.assertIn('Token', str(raised.exception))
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(raised.exception.usage, (20, 10))

    def test_reasoning_is_never_used_as_final_json(self):
        body = response('')
        body['choices'][0]['message']['reasoning_content'] = '{"question":"must not parse"}'
        with self.assertRaises(ProviderError):
            self.ask(self.provider(body))

    def test_content_filter_is_not_retried(self):
        with self.assertRaises(ProviderError) as raised:
            self.ask(self.provider(response('', finish='content_filter')))
        self.assertFalse(raised.exception.retryable)

    def test_missing_choices_is_wrapped(self):
        for body in ({}, {'choices': []}, {'choices': [None]}, {'choices': [{'message': None}]}):
            with self.subTest(body=body):
                with self.assertRaises(ProviderError) as raised:
                    self.ask(self.provider(body))
                self.assertTrue(raised.exception.retryable)

    def test_missing_usage_stays_unknown(self):
        self.assertIsNone(self.ask(self.provider(response(usage=False))).usage)

    def test_http_401_identifies_provider_without_leaking_secret(self):
        provider = self.provider(response())
        provider.client.close()
        provider.client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401, json={'error': 'private'})))
        for url, service in (('https://api.deepseek.com/chat/completions', '模型服务'),):
            with self.assertRaises(ProviderError) as raised:
                provider._post(url, {}, 'must-not-leak')
            self.assertIn(service, str(raised.exception))
            self.assertNotIn('must-not-leak', str(raised.exception))
            self.assertFalse(raised.exception.retryable)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        settings = Settings(_env_file=None, mode='live', data_dir=Path(self.tmp.name), model='test', model_api_key='fake', tavily_api_key='fake')
        self.application = assemble(settings)
        moment = now()
        run = ResearchRun(id=uuid4(), owner_id=settings.workspace_owner, user_question='test', budget=settings.default_budget,
                          status=RunStatus.QUEUED, created_at=moment, updated_at=moment)
        self.application.runs.create(run)
        record, lease = self.application.runs.claim(settings.workspace_owner)
        self.ctx = Execution(settings, self.application.runs, self.application.memory, None, None,
                             settings.workspace_owner, run.id, lease)

    def test_workspace_quota_and_model_prices(self):
        from decimal import Decimal
        from deep_research.services.execution import StopResearch
        from deep_research.settings import Price
        self.ctx.settings.monthly_token_limits[self.ctx.owner_id] = 1
        with self.assertRaises(StopResearch):
            self.call_with_responses([response()])
        self.assertEqual(self.calls, 0)
        self.assertFalse(self.ctx.read().model_calls)
        self.ctx.settings.monthly_token_limits[self.ctx.owner_id] = 1000000
        self.ctx.settings.prices["test"] = Price(input=2, output=4)
        self.call_with_responses([response()])
        record = self.ctx.read()
        self.assertEqual(record.charged_model_usd, Decimal("0.00008"))
        call = record.model_calls[0]
        self.ctx.settle(None, call.reserved_tokens, (20, 10), call_id=call.id)
        with self.application.database.transaction() as tx:
            self.assertEqual(tx.run("SELECT tokens FROM research_monthly_usage").fetchone()["tokens"], 30)

    def call_with_responses(self, bodies):
        self.calls = 0
        def handler(request):
            result = bodies[min(self.calls, len(bodies)-1)]
            self.calls += 1
            return httpx.Response(200, json=result)
        provider = LiveProvider(self.application.settings, transport=httpx.MockTransport(handler))
        self.addCleanup(provider.close)
        self.ctx.provider = provider
        with patch('deep_research.services.execution.time.sleep'):
            return self.ctx.ask('brief', 'Return JSON', {}, ParsedRequest)

    def test_transient_blank_response_recovers_and_counts_both_calls(self):
        reply = self.call_with_responses([response('   '), response()])
        self.assertEqual(reply.question, 'test')
        self.assertEqual(self.calls, 2)
        record = self.ctx.read()
        self.assertEqual(record.charged_tokens, 60)
        self.assertTrue(record.token_usage_complete)

    def test_permanent_invalid_json_stops_after_two_calls(self):
        with self.assertRaises(ProviderError):
            self.call_with_responses([response('{bad')])
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.ctx.read().charged_tokens, 60)

    def test_truncated_reply_is_settled_once(self):
        with self.assertRaises(ProviderError):
            self.call_with_responses([response('', finish='length')])
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.ctx.read().charged_tokens, 30)


class OnlineWorkflowTests(unittest.TestCase):
    def test_api_to_worker_to_published_report(self):
        with tempfile.TemporaryDirectory() as folder:
            application = assemble(Settings(_env_file=None, data_dir=Path(folder), model='test', model_api_key='fake', tavily_api_key='fake'))
            api = importlib.import_module('deep_research.api.app')
            with patch.object(api, 'assemble', return_value=application):
                with TestClient(api.app) as client:
                    health = client.get('/health').json()
                    self.assertEqual(health['status'], 'ok')
                    self.assertEqual(health['mode'], 'live')
                    self.assertFalse(health['worker']['ready'])
                    self.assertEqual(client.get('/').status_code, 200)
                    created = client.post('/api/runs', json={'question': QUESTION, 'review_plan': False})
                    self.assertEqual(created.status_code, 202)
                    run_id = created.json()['id']
                    with patch('deep_research.worker.provider_for', return_value=make_provider(application.settings)), worker_runtime(application) as (provider, graph, research_graph):
                        self.assertTrue(process_next(application, provider, graph, research_graph))
                        self.assertFalse(process_next(application, provider, graph, research_graph))
                    status = client.get(f'/api/runs/{run_id}').json()
                    self.assertEqual(status['run']['status'], 'completed', status.get('error'))
                    self.assertEqual(len(status['tasks']), 1)
                    report = client.get(f'/api/runs/{run_id}/report')
                    self.assertEqual(report.status_code, 200)
                    self.assertGreater(len(report.json()['citations']), 0)
                    self.assertEqual(report.json()['versions'][0]['cycle'], 1)
                    self.assertEqual(client.get(f'/api/runs/{run_id}/versions/1').text, report.json()['markdown'])
                    self.assertTrue(client.get(f'/api/runs/{run_id}/report.docx').content.startswith(b'PK'))
                    self.assertEqual(client.get(f'/api/runs/{run_id}/report.md').status_code, 200)
                    events = client.get(f'/api/runs/{run_id}/events')
                    self.assertEqual(events.status_code, 200)
                    self.assertIn('finished', events.text)


if __name__ == '__main__':
    unittest.main()
