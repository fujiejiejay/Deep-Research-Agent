"""Research policy tests use local HTTP fixtures, never a live provider."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import redis

import test_research_modes as modes
from online_fixtures import make_provider
from deep_research.adapters.providers import ModelReply, ProviderError
from deep_research.adapters.tiered import TieredProvider
from deep_research.persistence.provider_limits import ProviderLimits
from deep_research.persistence.runs import RunRepository
from deep_research.services.budget_policy import closing, output_cap
from deep_research.services.control import TASK_LIMITS
from deep_research.settings import Settings
from deep_research.worker import process_next, worker_runtime


def config(**kw):
    return Settings(_env_file=None, model_low="cheap", model_medium="strong", model_high="strong",
                    model_api_key="fake", **kw)


class PolicyTests(TestCase):
    def test_preserves_explicit_limits_and_routes_by_depth(self):
        self.assertEqual(Settings(_env_file=None).model_max_parallel_requests, 1)
        self.assertEqual(config(model_max_parallel_requests=1).model_max_parallel_requests, 1)
        self.assertEqual(config().model_max_parallel_requests, 4)
        provider = TieredProvider(config())
        self.addCleanup(provider.close)
        for purpose, level, target in (("query","deep","low"), ("plan","standard","low"),
                                        ("plan","deep","high"), ("verify","standard","high"),
                                        ("compose","quick","low"), ("compose","standard","high")):
            self.assertIs(provider.for_research(purpose, level), provider.tiers[target])

    def test_reserve_time_and_calls(self):
        budget = config().default_budget.model_copy(update={"max_elapsed_seconds": 100, "max_model_calls": 10})
        r = SimpleNamespace(research_mode="auto", plans=[1], run=SimpleNamespace(budget=budget),
                            elapsed_seconds=76, started_epoch=None, model_calls=[], claims={}, evidence={})
        self.assertTrue(closing(r))
        self.assertFalse(closing(r, "verify"))
        r.elapsed_seconds = 86
        self.assertTrue(closing(r, "synthesize"))
        self.assertFalse(closing(r, "compose"))
        r.elapsed_seconds = 96
        self.assertTrue(closing(r, "compose"))
        self.assertFalse(closing(r, "grounding"))
        r.elapsed_seconds = 12
        r.model_calls = [1] * 7
        self.assertTrue(closing(r))
        self.assertFalse(closing(r, "verify"))
        self.assertFalse(closing(r, "compose"))

    def test_resume_uses_remaining_time_not_original_deadlines(self):
        budget = config().default_budget.model_copy(update={"max_elapsed_seconds": 1040})
        r = SimpleNamespace(research_mode="auto", plans=[1], run=SimpleNamespace(budget=budget),
                            elapsed_seconds=940, resume_elapsed=940, started_epoch=None,
                            model_calls=[], claims={}, evidence={})
        self.assertFalse(closing(r))
        r.elapsed_seconds = 1016
        self.assertTrue(closing(r))
        self.assertFalse(closing(r, "verify"))
        r.elapsed_seconds = 1040
        self.assertTrue(closing(r, "grounding"))

    def test_tier_limits(self):
        for depth, limit in (("quick", 2), ("standard", 4), ("deep", 6)):
            self.assertEqual(TASK_LIMITS[depth][0], limit)
            r = SimpleNamespace(research_mode=depth, depth=depth)
            self.assertLess(output_cap(r,"extract",16384,{}),output_cap(r,"compose",16384,{}))
            self.assertEqual(output_cap(r,"extract",500,{},True),500)
            self.assertEqual(output_cap(r,"follow_up",16384,{}),16384)

    def test_redis_failure_does_not_retry_every_write(self):
        with patch("deep_research.persistence.runs.RedisQueue") as factory:
            factory.return_value.ping.side_effect = redis.TimeoutError()
            repo = RunRepository(SimpleNamespace(settings=config(queue_backend="redis")))
            self.assertFalse(repo._queue_ready())
            with patch.object(repo, "_claim_postgres", return_value=None), patch.object(repo, "_claim_redis") as claim:
                repo.claim("owner")
                repo.claim("owner")
                claim.assert_not_called()
                repo._queue_retry_at = 0
                repo.claim("owner")
                claim.assert_called_once()


class GraphPolicyTests(TestCase):
    setUp = modes.ModeApiTests.setUp
    create = modes.ModeApiTests.create
    context = modes.ModeApiTests.context

    def test_pool_slots_shared_across_workers(self):
        db = self.app.runs.database
        flash = ProviderLimits(db, config(model="cheap"), 0)
        pro = ProviderLimits(db, config(model="strong"), 0)
        other = ProviderLimits(db, config(model="strong"), 0)
        self.assertTrue(pro.acquire("pro:1"))
        self.assertTrue(other.acquire("pro:2"))
        self.assertFalse(pro.acquire("pro:3"))
        self.assertTrue(flash.acquire("low:1"))
        self.assertTrue(flash.acquire("low:2"))
        self.assertFalse(flash.acquire("low:3"))

    def test_bounded_truncation_retry(self):
        key = self.create("standard")
        ctx = self.context(key)
        from deep_research.graph.nodes.parse_request import ParsedRequest
        from unittest.mock import Mock
        ctx.provider = Mock()
        ctx.provider.ask.side_effect = [ProviderError("length", provider_code="output_length",usage=(30,30)),
                                        ModelReply({"question":"example"},(10,10))]
        ctx.settings.model_max_output_tokens = 8192
        answer = ctx.ask("brief","test",{},ParsedRequest)
        self.assertEqual(answer.question, "example")
        self.assertEqual([c.args[-1] for c in ctx.provider.ask.call_args_list], [1536,3072])
        self.assertEqual(ctx.read().confirmed_output_tokens, 40)

    def test_independent_tasks_search_and_verify_without_extra_decisions(self):
        key = self.create("standard")
        provider = make_provider(self.app.settings)
        original = provider.ask
        def ask(purpose, instruction, data, schema, max_output):
            if purpose == "brief":
                return ModelReply({"question":"研究方法与评估","required_questions":["研究方法","实验评估"]}, (20,10))
            if purpose == "plan":
                return ModelReply({"tasks":[{"question":"研究方法","covers":[0],"query":"methods"},
                                            {"question":"实验评估","covers":[1],"query":"evaluation","depends_on":[0]}]}, (20,10))
            return original(purpose, instruction, data, schema, max_output)
        provider.ask = ask
        with patch("deep_research.worker.provider_for", return_value=provider):
            with worker_runtime(self.app) as (p,g,rg):
                process_next(self.app,p,g,rg)
        data = self.client.get(f"/api/runs/{key}").json()
        self.assertEqual(data["run"]["status"], "completed", data.get("error"))
        self.assertEqual(data["question_coverage"]["covered"], 2)
        self.assertEqual(data["question_coverage"]["total"], 2)
        self.assertFalse(any(t["depends_on"] for t in data["tasks"]))
        self.assertEqual(data["usage"]["searches"], 2)
        self.assertNotIn("query", data["usage"]["stages"])
        self.assertEqual(data["stage"],"已完成")
