"""Regression coverage for truncated research steps without using a paid API."""
from unittest import TestCase
from unittest.mock import Mock

import test_mechanisms as fixtures
from online_fixtures import make_provider
from deep_research.adapters.providers import ProviderError
from deep_research.graph.nodes.verify_evidence import _review_task
from deep_research.graph.nodes.research.nodes.extract_evidence import extract_evidence
from deep_research.services.research_modes import initialise, parameters
from deep_research.settings import Settings
from types import SimpleNamespace


class CompletionRecoveryTests(TestCase):
    setUp = fixtures.EvidenceTests.setUp
    populate = fixtures.EvidenceTests.populate

    def prepare(self, size):
        ids = self.populate(size)
        self.ctx.change(lambda r: initialise(r, self.ctx.settings, "standard", {}))
        provider = make_provider(self.ctx.settings)
        self.addCleanup(provider.close)
        self.ctx.provider = provider
        return ids

    def test_truncated_verification_splits_and_preserves_other_batches(self):
        task_id, _, _, _ = self.prepare(7)
        original = self.ctx.provider.ask
        batches = []
        def ask(purpose, instruction, data, schema, max_output):
            batches.append(len(data["findings"]))
            if len(batches) <= 2:
                raise ProviderError("too long", provider_code="output_length", usage=(40,20))
            return original(purpose, instruction, data, schema, max_output)
        self.ctx.provider.ask = ask
        _review_task(self.ctx, task_id)
        record = self.ctx.read()
        self.assertEqual(batches, [5,5,2,3,2])
        self.assertEqual(len(record.reviewed_findings), 7)
        self.assertEqual(len(record.claims), 7)
        self.assertIsNone(record.issue)
        self.assertEqual(record.active_reserved_tokens, 0)
        _review_task(self.ctx, task_id)
        self.assertEqual(len(batches), 5)

    def test_extraction_keeps_prior_evidence_when_even_reduced_input_truncates(self):
        task, aid, _, _ = self.prepare(1)
        self.ctx.provider.ask = Mock(side_effect=ProviderError("too long", provider_code="output_length", usage=(20,10)))
        # The original finding still needs another independent source.
        from deep_research.persistence.runs import replace
        def require_two(r):
            t = r.tasks[task]
            r.tasks[task] = replace(t, requirements=(replace(t.requirements[0], min_independent_sources=2),))
        self.ctx.change(require_two)
        extract_evidence({"task_id":str(task),"attempt_id":str(aid)},SimpleNamespace(context=self.ctx))
        r = self.ctx.read()
        self.assertEqual(len(r.model_calls), 4)
        self.assertEqual(len(r.notebooks[aid].findings), 1)
        self.assertEqual(len(r.evidence), 1)
        self.assertFalse(r.notebooks[aid].passages_read)
        self.assertEqual(r.active_reserved_tokens, 0)
        self.assertEqual(r.confirmed_output_tokens, 40)

    def test_structured_steps_and_recovery_do_not_consume_reasoning_budget(self):
        s = Settings(_env_file=None, model="deepseek-v4-pro",model_base_url="https://api.deepseek.com")
        for step in ["plan","verify","brief","extract","query","replan"]:
            self.assertEqual(parameters(s,"standard",step)[0], {"thinking":{"type":"disabled"}})
        self.assertEqual(parameters(s,"deep","verify")[0]["reasoning_effort"],"max")
        self.assertEqual(parameters(s,"standard","compose")[0]["reasoning_effort"],"high")
        self.assertEqual(parameters(s,"standard","compose",recovery=True)[0],{"thinking":{"type":"disabled"}})
        self.assertEqual(parameters(s,"standard","compose")[0]["reasoning_effort"],"high")
