"""Unlimited cumulative token budgets and provider-sized output for every node."""
import ast
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

import test_provider_responses as fixtures
from online_fixtures import QUESTION, make_provider
from deep_research.adapters.providers import LiveProvider
from deep_research.bootstrap import assemble
from deep_research.domain.run import ResearchBrief, ResearchBudget, ResearchRun, RunStatus
from deep_research.domain.task import AttemptStatus, EvidenceRequirement, ResearchTask, TaskAttempt, TaskBudget
from deep_research.graph.nodes.parse_request import ParsedRequest
from deep_research.graph.nodes.plan_research import plan_research
from deep_research.persistence.runs import now, replace
from deep_research.services.execution import StopResearch
from deep_research.settings import Settings


class UnlimitedBudgetTests(unittest.TestCase):
    setUp = fixtures.ExecutionTests.setUp

    def test_unlimited_run_can_reserve_more_than_old_total_budget(self):
        self.assertIsNone(self.ctx.read().run.budget.max_model_tokens)
        self.ctx.admit(None, tokens=2_000_000)
        self.assertEqual(self.ctx.read().charged_tokens, 2_000_000)

    def test_unlimited_attempt_can_reserve_more_than_old_task_budget(self):
        task_id, attempt_id = self.add_task(token_cap=None)
        self.ctx.admit(attempt_id, tokens=2_000_000)
        record = self.ctx.read()
        self.assertEqual(record.attempt_token_reservations[attempt_id], 2_000_000)

    def add_task(self, token_cap):
        task_id, attempt_id = uuid4(), uuid4()
        def store(record):
            record.tasks[task_id] = ResearchTask(id=task_id, run_id=self.ctx.run_id, question='test', scope={},
                budget=TaskBudget(max_model_tokens=token_cap, max_search_calls=8, max_elapsed_seconds=250, max_retrieval_rounds=3),
                requirements=(EvidenceRequirement(key='test', description='test'),), completion_condition='test')
            record.attempts[attempt_id] = TaskAttempt(id=attempt_id, task_id=task_id, number=1, status=AttemptStatus.RUNNING, started_at=now())
        self.ctx.change(store)
        return task_id, attempt_id

    def test_explicit_run_token_limit_still_applies(self):
        self.ctx.change(lambda r: setattr(r, 'run', replace(r.run, budget=replace(r.run.budget, max_model_tokens=100))))
        with self.assertRaises(StopResearch):
            self.ctx.admit(None, tokens=101)
        self.assertEqual(self.ctx.read().charged_tokens, 0)

    def test_explicit_task_token_limit_still_applies(self):
        _, attempt = self.add_task(token_cap=100)
        with self.assertRaises(StopResearch):
            self.ctx.admit(attempt, tokens=101)
        self.assertEqual(self.ctx.read().charged_tokens, 0)

    def ask_and_capture(self, attempt=None):
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=fixtures.response())
        self.application.settings.model_max_output_tokens = 393216
        self.application.settings.model_token_parameter = 'max_tokens'
        provider = LiveProvider(self.application.settings, transport=httpx.MockTransport(handler))
        self.addCleanup(provider.close)
        self.ctx.provider = provider
        self.ctx.ask('plan', 'Return JSON', {}, ParsedRequest, attempt)
        return requests[0]

    def test_unlimited_execution_sends_full_provider_capacity(self):
        self.assertEqual(self.ask_and_capture()['max_tokens'], 393216)
        self.assertEqual(self.ctx.read().charged_tokens, 30)

    def test_finite_run_budget_reduces_per_call_reservation(self):
        self.ctx.change(lambda r: setattr(r, 'run', replace(r.run, budget=replace(r.run.budget, max_model_tokens=10000))))
        request = self.ask_and_capture()
        self.assertGreater(request['max_tokens'], 0)
        self.assertLess(request['max_tokens'], 10000)
        self.assertEqual(self.ctx.read().charged_tokens, 30)

    def test_finite_task_budget_reduces_per_call_reservation(self):
        _, attempt = self.add_task(token_cap=10000)
        request = self.ask_and_capture(attempt)
        self.assertGreater(request['max_tokens'], 0)
        self.assertLess(request['max_tokens'], 10000)
        self.assertEqual(self.ctx.read().attempt_token_reservations[attempt], 30)

    def test_exhausted_finite_budget_prevents_submission(self):
        self.ctx.change(lambda r: setattr(r, 'run', replace(r.run, budget=replace(r.run.budget, max_model_tokens=1))))
        with self.assertRaises(StopResearch):
            self.ask_and_capture()
        self.assertEqual(self.ctx.read().charged_tokens, 0)

    def test_plan_inherits_unlimited_task_budget(self):
        self.ctx.provider = make_provider(self.application.settings)
        self.addCleanup(self.ctx.provider.close)
        self.ctx.change(lambda r: setattr(r, 'run', replace(r.run, brief=ResearchBrief(question=QUESTION, required_questions=('文档权限','价格','部署')))))
        plan_research({}, SimpleNamespace(context=self.ctx))
        tasks = self.ctx.read().tasks.values()
        self.assertEqual(len(tasks), 3)
        self.assertTrue(all(task.budget.max_model_tokens is None for task in tasks))


class ResumeBudgetTests(unittest.TestCase):
    def test_resume_upgrades_legacy_run_and_tasks_without_resetting_usage(self):
        self.check_resume(None, expected=None)

    def test_explicit_finite_resume_budget_is_respected(self):
        self.check_resume(200000, expected=200000)

    def check_resume(self, requested, expected):
        with tempfile.TemporaryDirectory() as folder:
            app = assemble(Settings(_env_file=None, data_dir=Path(folder)))
            moment = now()
            run = ResearchRun(id=uuid4(), owner_id=app.settings.workspace_owner, user_question=QUESTION,
                budget=replace(app.settings.default_budget, max_model_tokens=140000), status=RunStatus.FAILED,
                created_at=moment, updated_at=moment)
            app.runs.create(run)
            task_id = uuid4()
            def legacy(record):
                record.charged_tokens = 3826
                record.tasks[task_id] = ResearchTask(id=task_id, run_id=run.id, question='test', scope={},
                    budget=TaskBudget(max_model_tokens=50000, max_search_calls=8, max_elapsed_seconds=250, max_retrieval_rounds=3),
                    requirements=(EvidenceRequirement(key='test', description='test'),), completion_condition='test')
            app.runs.change(run.id, run.owner_id, legacy)
            api = importlib.import_module('deep_research.api.app')
            with patch.object(api, 'assemble', return_value=app):
                with TestClient(api.app) as client:
                    body = {} if requested is None else {'budget':replace(run.budget, max_model_tokens=requested).model_dump(mode='json')}
                    response = client.post(f'/api/runs/{run.id}/resume', json=body)
                    self.assertEqual(response.status_code, 202, response.text)
                    record = app.runs.get(run.id, run.owner_id)
                    self.assertEqual(record.run.budget.max_model_tokens, expected)
                    self.assertEqual(record.charged_tokens, 3826)
                    self.assertEqual(record.tasks[task_id].budget.max_model_tokens, None if expected is None else 50000)


class ModelConfigurationTests(unittest.TestCase):
    def test_budget_null_round_trip_and_legacy_numeric_values(self):
        cap = Settings(_env_file=None).default_budget
        self.assertIsNone(ResearchBudget.model_validate_json(cap.model_dump_json()).max_model_tokens)
        self.assertEqual(replace(cap, max_model_tokens=140000).max_model_tokens, 140000)
        for invalid in (0, -1):
            with self.assertRaises(ValidationError):
                replace(cap, max_model_tokens=invalid)

    def test_no_node_has_local_output_caps(self):
        import deep_research
        root = Path(deep_research.__file__).parent / 'graph' / 'nodes'
        calls = 0
        for file in root.rglob('*.py'):
            tree = ast.parse(file.read_text(encoding='utf-8-sig'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'ask':
                    calls += 1
                    self.assertLessEqual(len(node.args), 5, str(file))
                    self.assertFalse(any(k.arg == 'max_output' for k in node.keywords), str(file))
        self.assertGreater(calls, 5)


if __name__ == '__main__':
    unittest.main()
