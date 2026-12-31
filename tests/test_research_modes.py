"""Mode contracts, request isolation, auto routing and bounded deep review."""
import importlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

from deep_research.adapters.providers import LiveProvider, ModelReply
from deep_research.bootstrap import assemble
from deep_research.domain.run import RunStatus
from deep_research.graph.nodes.final_review import final_review
from deep_research.persistence.runs import replace
from deep_research.services.control import ResearchOptions, resolve_budget
from deep_research.services.research_modes import initialise, parameters, select, PLANNING
from deep_research.services.conversations import handle_follow_up
from deep_research.settings import Settings
from online_fixtures import QUESTION, make_provider
import test_report_narrative as narrative_tests


class BudgetTests(TestCase):
    def test_profiles_and_partial_overrides(self):
        base = Settings(_env_file=None).default_budget.model_copy(update={"max_model_cost_usd":Decimal("1")})
        for mode, searches, seconds, cost in [("quick",8,300,"0.5"),("standard",30,900,"1"),("deep",60,1800,"2")]:
            budget = resolve_budget(ResearchOptions(research_mode=mode),base)
            self.assertEqual((budget.max_search_calls,budget.max_elapsed_seconds,budget.max_model_cost_usd),
                             (searches,seconds,Decimal(cost)))
        budget = resolve_budget(ResearchOptions(research_mode="deep",budget_overrides={"max_search_calls":4}),base)
        self.assertEqual((budget.max_search_calls,budget.max_elapsed_seconds),(4,1800))
        for body in ({"research_mode":"invalid"}, {"research_mode":"deep","depth":"quick"},
                     {"budget_overrides":{"max_search_calls":None}}):
            with self.assertRaises(ValidationError):
                ResearchOptions(**body)
        self.assertIsNone(ResearchOptions(depth="quick").requested_mode)

    def test_mode_protocols(self):
        cfg = Settings(_env_file=None,model="deepseek-v4-pro",model_base_url="https://api.deepseek.com")
        self.assertEqual([parameters(cfg,k)[0]["reasoning_effort"] for k in ("quick","standard","deep")],
                         ["low","high","max"])
        generic = cfg.model_copy(update={"model_base_url":"https://proxy.example"})
        self.assertEqual(parameters(generic,"deep"),({}, "instructions"))
        generic = generic.model_copy(update={"thinking_api":"effort"})
        self.assertEqual(parameters(generic,"deep")[0],{"reasoning_effort":"high"})


class ProviderIsolationTests(TestCase):
    def test_concurrent_overrides_restore_legacy_configuration(self):
        bodies = []
        def reply(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200,json={"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]})
        cfg = Settings(_env_file=None,model="deepseek-v4-pro",model_base_url="https://api.deepseek.com",
                       model_api_key="fake",model_thinking="disabled",model_max_parallel_requests=2)
        provider = LiveProvider(cfg,transport=httpx.MockTransport(reply))
        self.addCleanup(provider.close)
        def ask(level):
            with provider.thinking_scope(level):
                provider.ask("plan","test",{},{"type":"object"},100)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(ask,["quick","deep"]))
        # Quick structured planning has no reasoning field. Deep planning
        # must still retain its own effort even when both calls overlap.
        self.assertCountEqual([(b["thinking"]["type"], b.get("reasoning_effort")) for b in bodies],
                              [("disabled", None), ("enabled", "max")])
        provider.ask("plan","test",{},{"type":"object"},100)
        self.assertEqual(bodies[-1]["thinking"],{"type":"disabled"})
        self.assertNotIn("reasoning_effort",bodies[-1])
        self.assertEqual(provider.settings.model_thinking,"disabled")


class ModeApiTests(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.app = assemble(Settings(_env_file=None,data_dir=Path(folder.name),model="test",
                                     model_api_key="fake",tavily_api_key="fake"))
        api = importlib.import_module("deep_research.api.app")
        self.enterContext(patch.object(api,"assemble",return_value=self.app))
        self.client = self.enterContext(TestClient(api.app))

    def create(self, mode, **extra):
        response = self.client.post("/api/runs",json={"question":QUESTION,"research_mode":mode,
                                   "review_plan":False,**extra})
        self.assertEqual(response.status_code,202,response.text)
        return UUID(response.json()["id"])

    def context(self, key):
        from deep_research.services.execution import Execution
        record, lease = self.app.runs.claim(self.app.settings.workspace_owner)
        self.assertEqual(record.run.id,key)
        provider = make_provider(self.app.settings)
        self.addCleanup(provider.close)
        return Execution(self.app.settings,self.app.runs,self.app.memory,provider,None,
                         record.run.owner_id,key,lease)

    def test_auto_is_model_selected_once_and_preserves_explicit_limits(self):
        key = self.create("auto",budget_overrides={"max_search_calls":3,"max_elapsed_seconds":80})
        ctx = self.context(key)
        from deep_research.services.conversations import AutoFollowUpDecision
        response = {"research_mode":"deep","action":"research","research_question":QUESTION}
        provider = Mock()
        provider.ask.return_value = ModelReply(response,(20,10))
        ctx.provider = provider
        self.assertFalse(handle_follow_up(ctx))
        record = ctx.read()
        self.assertEqual((record.research_mode,record.mode_selected,record.depth),("auto","deep","deep"))
        self.assertEqual((record.run.budget.max_search_calls,record.run.budget.max_elapsed_seconds),(3,80))
        self.assertEqual(len(record.model_calls),1)
        self.assertIn("research_mode",AutoFollowUpDecision.model_json_schema()["required"])
        select(ctx,"quick")
        self.assertEqual(ctx.read().mode_selected,"deep")
        self.assertFalse(handle_follow_up(ctx))
        self.assertEqual(provider.ask.call_count,1)
        detail = self.client.get(f"/api/runs/{key}").json()
        self.assertEqual(detail["mode_effective"],"deep")
        self.assertEqual(detail["mode_budget_overrides"]["max_search_calls"],3)

    def test_auto_quick_choice_has_quick_resources(self):
        key=self.create("auto")
        ctx=self.context(key)
        provider=Mock()
        provider.ask.return_value=ModelReply({"research_mode":"quick","action":"answer","answer_kind":"chat",
                                             "answer":"你好"},(20,10))
        ctx.provider=provider
        self.assertTrue(handle_follow_up(ctx))
        record=ctx.read()
        self.assertEqual((record.mode_selected,record.run.budget.max_search_calls,
                          record.run.budget.max_elapsed_seconds),("quick",8,300))

    def test_manual_choice_cannot_be_overridden_by_intent_model(self):
        key = self.create("quick")
        ctx = self.context(key)
        provider = Mock()
        provider.ask.return_value = ModelReply({"research_mode":"deep","action":"research"},(20,10))
        ctx.provider=provider
        handle_follow_up(ctx)
        self.assertEqual((ctx.read().mode_selected,ctx.read().run.budget.max_search_calls),("quick",8))

    def test_cost_ceiling_and_resume_are_durable(self):
        self.app.settings.default_budget = replace(self.app.settings.default_budget,max_model_cost_usd=Decimal("1"))
        self.app.settings.research_max_cost_usd = 1.5
        key = self.create("deep")
        record = self.app.runs.get(key,self.app.settings.workspace_owner)
        self.assertEqual(record.run.budget.max_model_cost_usd,Decimal("1.5"))
        def finish(current):
            current.run = replace(current.run,status=RunStatus.PARTIAL)
        self.app.runs.change(key,record.run.owner_id,finish)
        response = self.client.post(f"/api/runs/{key}/resume",json={})
        self.assertEqual(response.status_code,202,response.text)
        record = self.app.runs.get(key,record.run.owner_id)
        self.assertEqual((record.mode_selected,record.depth),("deep","deep"))

    def test_full_graph_all_manual_modes_and_auto(self):
        from deep_research.worker import process_next, worker_runtime
        for mode in ("quick","standard","deep","auto"):
            with self.subTest(mode=mode):
                key = self.create(mode)
                with patch("deep_research.worker.provider_for",return_value=make_provider(self.app.settings)):
                    with worker_runtime(self.app) as (provider,graph,research_graph):
                        process_next(self.app,provider,graph,research_graph)
                detail = self.client.get(f"/api/runs/{key}").json()
                self.assertIn(detail["run"]["status"],["completed","partial"],detail.get("error"))
                calls= self.app.runs.get(key,self.app.settings.workspace_owner).model_calls
                expected="standard" if mode=="auto" else mode
                self.assertEqual(detail["mode_selected"],expected)
                self.assertEqual(sum(c.purpose=="final_review" for c in calls),int(mode=="deep"))
                if mode=="deep":
                    self.assertEqual(detail["deep_review"]["status"],"passed")

    def test_graph_supplements_once_then_finishes(self):
        from deep_research.worker import process_next, worker_runtime
        key=self.create("deep")
        provider=make_provider(self.app.settings)
        original=provider.ask
        reviews=[]
        def ask(purpose, instruction, data, schema, max_output):
            if purpose == "final_review":
                reviews.append(purpose)
                return ModelReply({"verdict":"needs_work","issues":["核实适用范围"],
                                   "follow_up_question":"核实方法适用的公开基准范围"},(20,10))
            return original(purpose,instruction,data,schema,max_output)
        provider.ask=ask
        with patch("deep_research.worker.provider_for",return_value=provider):
            with worker_runtime(self.app) as (p,g,rg):
                self.assertTrue(process_next(self.app,p,g,rg))
        record=self.app.runs.get(key,self.app.settings.workspace_owner)
        self.assertIn(record.run.status.value,["completed","partial"],record.error)
        self.assertTrue(record.deep_supplement_used)
        self.assertEqual(reviews,["final_review"])
        self.assertEqual(record.deep_review["status"],"supplement_verified")

    def test_planning_policy_and_lightweight_steps(self):
        key=self.create("deep")
        ctx=self.context(key)
        from deep_research.graph.nodes.parse_request import ParsedRequest
        provider=Mock()
        provider.ask.return_value=ModelReply({"question":"test"},(20,10))
        ctx.provider=provider
        ctx.ask("plan","plan",{},ParsedRequest)
        self.assertIn(PLANNING["deep"],provider.ask.call_args.args[1])
        ctx.ask("extract","extract",{},ParsedRequest)
        self.assertEqual(ctx.read().model_calls[-1].research_mode,"quick")


class DeepReviewTests(TestCase):
    setUp = narrative_tests.NarrativeReportTests.setUp
    populate = narrative_tests.NarrativeReportTests.populate
    verified_report = narrative_tests.NarrativeReportTests.verified_report

    def prepare(self, payload, overrides=None):
        report = self.verified_report(2)
        def setup(record):
            initialise(record,self.application.settings,"deep",overrides or {})
            record.report=report
        self.ctx.change(setup)
        provider=Mock()
        provider.ask.return_value=ModelReply(payload,(20,10))
        self.ctx.provider=provider
        return SimpleNamespace(context=self.ctx)

    def test_deep_review_passes_once(self):
        runtime=self.prepare({"verdict":"passed"})
        self.assertEqual(final_review({},runtime),{"action":"publish"})
        final_review({},runtime)
        self.assertEqual(self.ctx.provider.ask.call_count,1)
        self.assertEqual(self.ctx.read().deep_review["status"],"passed")

    def test_supplement_once_and_human_approval(self):
        runtime=self.prepare({"verdict":"needs_work","issues":["缺少边界条件证据"],
                              "follow_up_question":"查证方法的适用边界"})
        self.ctx.change(lambda r:setattr(r,"require_plan_review",True))
        self.assertEqual(final_review({},runtime),{"action":"review"})
        record=self.ctx.read()
        self.assertTrue(record.deep_supplement_used)
        self.assertEqual(record.plans[-1].review_status,"pending")
        self.assertEqual(len(record.pending_tasks),1)
        final_review({},runtime)
        self.assertEqual(len(self.ctx.read().pending_tasks),1)
        self.assertEqual(self.ctx.provider.ask.call_count,1)
        self.assertEqual(self.ctx.read().replan_count,1)

    def test_exhausted_budget_marks_partial_without_loop(self):
        runtime=self.prepare({"verdict":"needs_work","issues":["需要额外证据"],"follow_up_question":"查证边界"},
                             {"max_search_calls":0})
        self.assertEqual(final_review({},runtime),{"action":"publish"})
        record=self.ctx.read()
        self.assertEqual(record.report.coverage.value,"partial")
        self.assertFalse(record.deep_supplement_used)

    def test_failed_review_and_unknown_claim_do_not_publish_as_complete(self):
        runtime=self.prepare({"verdict":"needs_work","unsupported_claim_ids":["00000000-0000-0000-0000-000000000001"]})
        self.assertEqual(final_review({},runtime),{"action":"publish"})
        self.assertEqual(self.ctx.read().deep_review["status"],"unavailable")
        self.assertEqual(self.ctx.read().report.coverage.value,"partial")

    def test_cancelled_review_cannot_schedule_work(self):
        runtime=self.prepare({"verdict":"needs_work","issues":["gap"],"follow_up_question":"follow up"})
        self.ctx.change(lambda r:setattr(r,"cancel_requested",True))
        self.assertEqual(final_review({},runtime),{"action":"publish"})
        self.ctx.provider.ask.assert_not_called()
        self.assertFalse(self.ctx.read().deep_supplement_used)

    def test_unsupported_claim_is_removed_from_report(self):
        runtime=self.prepare({"verdict":"needs_work","issues":["结论超出材料"]})
        claim=next(iter(self.ctx.read().claims))
        self.ctx.provider.ask.return_value=ModelReply(
            {"verdict":"needs_work","issues":["结论超出材料"],"unsupported_claim_ids":[str(claim)]},(20,10))
        final_review({},runtime)
        record=self.ctx.read()
        self.assertEqual(record.claims[claim].verdict.value,"insufficient")
        self.assertIsNone(record.report.narrative)
        self.assertEqual(record.report.coverage.value,"partial")
