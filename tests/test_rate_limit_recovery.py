"""Regressions for the real 38-call/30-rate-limit incident; no outbound requests."""
import json
import time
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event,Lock
from dataclasses import replace as new_context
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import Mock,patch
from uuid import UUID,uuid4
import httpx
import test_provider_responses as execution
import test_mechanisms as mechanisms
import test_conversations as conversations
import test_research_control as controls
from online_fixtures import make_provider
from deep_research.adapters.providers import LiveProvider,ProviderError,ModelReply
from deep_research.domain.plan import PlanVersion
from deep_research.domain.report import ResearchReport,ReportSection
from deep_research.graph.nodes.verify_evidence import _review_task
from deep_research.graph.nodes.replan_research import replan_research
from deep_research.persistence.runs import now,replace
from deep_research.services.execution import StopResearch
from deep_research.services.reports import build_report
from deep_research.worker import worker_runtime,process_next

class ModelCoordinationTests(TestCase):
    setUp=execution.ExecutionTests.setUp

    def attach(self,handler,**options):
        settings=self.application.settings.model_copy(update={'model_min_interval_seconds':0,'model_rate_limit_cooldown_seconds':0,**options})
        provider=LiveProvider(settings,transport=httpx.MockTransport(handler));self.addCleanup(provider.close);self.ctx.provider=provider
        return provider

    def test_multiple_agents_share_a_single_model_slot(self):
        lock=Lock();active=0;maximum=0
        def handler(request):
            nonlocal active,maximum
            with lock:active+=1;maximum=max(maximum,active)
            time.sleep(.03)
            with lock:active-=1
            return httpx.Response(200,json=execution.response())
        self.attach(handler)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(self.ctx.ask,'brief','JSON',{},execution.ParsedRequest) for _ in range(3)]
            for f in futures:f.result(5)
        self.assertEqual(maximum,1)
        self.assertEqual(len(self.ctx.read().model_calls),3);self.assertEqual(self.ctx.read().charged_tokens,90)

    def test_continuous_429_pauses_all_stages_without_retry_fanout(self):
        requests=[]
        def handler(request):requests.append(request);return httpx.Response(429,json={'error':{'code':'1302'}})
        self.attach(handler)
        def ask(purpose):
            with self.assertRaises(ProviderError):self.ctx.ask(purpose,'JSON',{},execution.ParsedRequest)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(ask,p) for p in ['brief','query','verify']]
            for f in futures:f.result(5)
        self.assertEqual(len(requests),2)
        record=self.ctx.read();self.assertEqual(len(record.model_calls),2)
        self.assertEqual(record.provider_pause['status_code'],429);self.assertEqual(record.provider_pause['provider_code'],'1302')
        self.assertEqual(record.active_reserved_tokens,0);self.assertEqual(record.charged_tokens,0)

    def test_transient_429_respects_shared_cooldown_and_recovers(self):
        sent=[]
        def handler(request):
            sent.append(time.monotonic())
            return httpx.Response(429) if len(sent)==1 else httpx.Response(200,json=execution.response())
        self.attach(handler,model_rate_limit_cooldown_seconds=.04)
        self.ctx.ask('brief','JSON',{},execution.ParsedRequest)
        self.assertGreaterEqual(sent[1]-sent[0],.035)
        self.assertIsNone(self.ctx.read().provider_pause);self.assertEqual(self.ctx.read().charged_tokens,30)

    def test_long_retry_after_pauses_without_sleeping_or_sending_again(self):
        handler=Mock(return_value=httpx.Response(429,headers={'Retry-After':'120'}))
        self.attach(handler);start=time.monotonic()
        with self.assertRaises(ProviderError):self.ctx.ask('brief','JSON',{},execution.ParsedRequest)
        self.assertLess(time.monotonic()-start,1)
        self.assertEqual(handler.call_count,1);self.assertEqual(self.ctx.read().provider_pause['retry_after'],120)

    def test_cancelled_model_queue_does_not_reserve_or_send(self):
        entered=Event();release=Event();requests=[]
        def handler(request):requests.append(request);entered.set();release.wait(3);return httpx.Response(200,json=execution.response())
        self.attach(handler)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first=pool.submit(self.ctx.ask,'brief','JSON',{},execution.ParsedRequest)
            self.assertTrue(entered.wait(2))
            queued=pool.submit(self.ctx.ask,'query','JSON',{},execution.ParsedRequest)
            time.sleep(.03);self.ctx.change(lambda r:setattr(r,'cancel_requested',True))
            release.set();first.result(5)
            with self.assertRaises(StopResearch):queued.result(5)
        self.assertEqual(len(requests),1);self.assertEqual(len(self.ctx.read().model_calls),1)
        self.assertEqual(self.ctx.read().active_reserved_tokens,0)

    def test_schema_diagnostics_record_fields_without_model_input_values(self):
        self.ctx.provider=Mock()
        self.ctx.provider.ask.side_effect=[ModelReply({'question':['private-value']},(20,10)),ModelReply({'question':'ok'},(20,10))]
        self.ctx.ask('brief','JSON',{},execution.ParsedRequest)
        detail=self.ctx.read().model_calls[0].error
        self.assertIn('question',detail);self.assertIn('string_type',detail);self.assertNotIn('private-value',detail)

    def test_transient_rejection_does_not_consume_schema_correction(self):
        requests=[]
        def handler(request):
            requests.append(request)
            if len(requests)==1:return httpx.Response(429)
            return httpx.Response(200,json=execution.response('{"question":[]}' if len(requests)==2 else '{"question":"corrected"}'))
        self.attach(handler)
        answer=self.ctx.ask('brief','JSON',{},execution.ParsedRequest)
        self.assertEqual(answer.question,'corrected');self.assertEqual(len(requests),3)
        self.assertEqual([c.status for c in self.ctx.read().model_calls],['failed','invalid','succeeded'])
        self.assertEqual(self.ctx.read().charged_tokens,60)

class VerificationRecoveryTests(TestCase):
    setUp=execution.ExecutionTests.setUp
    populate=mechanisms.EvidenceTests.populate

    def test_same_failed_review_is_not_repeated_until_new_execution(self):
        task,_,_,_=self.populate(1);self.ctx.provider=Mock()
        self.ctx.provider.ask.side_effect=ProviderError('verification unavailable',usage=(0,0))
        _review_task(self.ctx,task);_review_task(self.ctx,task)
        self.assertEqual(self.ctx.provider.ask.call_count,1)
        provider=make_provider(self.application.settings);self.addCleanup(provider.close)
        restarted=new_context(self.ctx,provider=provider)
        _review_task(restarted,task)
        self.assertTrue(restarted.read().claims)

    def test_unverified_candidates_do_not_create_new_replanning_calls(self):
        task,_,_,_=self.populate(1)
        self.ctx.change(lambda r:r.plans.append(PlanVersion(id=uuid4(),run_id=r.run.id,version=1,task_ids=(task,),reason='test',created_at=now())))
        self.ctx.provider=Mock()
        result=replan_research({},SimpleNamespace(context=self.ctx))
        self.assertEqual(result['action'],'report');self.ctx.provider.ask.assert_not_called()

    def test_candidate_only_work_is_not_a_research_report(self):
        task,_,_,_=self.populate(1)
        self.ctx.change(lambda r:r.plans.append(PlanVersion(id=uuid4(),run_id=r.run.id,version=1,task_ids=(task,),reason='test',created_at=now())))
        self.assertIsNone(build_report(self.ctx.read()))

class ReportAvailabilityTests(TestCase):
    setUp=conversations.ConversationTests.setUp

    def test_failed_run_returns_diagnostics_instead_of_empty_report(self):
        root=self.client.post('/api/runs',json={'question':'research','review_plan':False}).json()['id']
        def legacy(record):
            record.run=replace(record.run,status='partial')
            record.issue='模型服务返回 HTTP 429'
            record.report=ResearchReport(id=uuid4(),run_id=record.run.id,plan_version_id=uuid4(),title='Empty old report',coverage='partial',
                sections=(ReportSection(kind='summary',title='Summary'),),created_at=now(),published_at=now(),markdown_ref='old')
        self.application.runs.change(UUID(root),self.application.settings.workspace_owner,legacy)
        data=self.client.get('/api/runs/'+root).json()
        self.assertIsNone(data['report']);self.assertFalse(data['diagnostics']['has_results'])
        self.assertEqual(self.client.get('/api/runs/'+root+'/report').status_code,409)
        self.assertEqual(self.client.get('/api/runs/'+root+'/report.md').status_code,409)

    def test_rate_limited_pipeline_is_deferred_before_spawning_tasks(self):
        root=self.client.post('/api/runs',json={'question':'research','review_plan':False}).json()['id']
        settings=self.application.settings.model_copy(update={'model_rate_limit_cooldown_seconds':0,'model_min_interval_seconds':0})
        handler=Mock(return_value=httpx.Response(429))
        provider=LiveProvider(settings,transport=httpx.MockTransport(handler))
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            process_next(self.application,*runtime)
        data=self.client.get('/api/runs/'+root).json()
        self.assertEqual(handler.call_count,1);self.assertEqual(data['run']['status'],'queued')
        self.assertIsNone(data['report']);self.assertEqual(data['tasks'],[]);self.assertTrue(data['provider_pause'])
        self.assertEqual(data['scheduling']['deferred_retries'],1)
        self.assertGreater(data['scheduling']['retry_in_seconds'],0)

@skipUnless(os.getenv('TEST_POSTGRES_URL'),'PostgreSQL URL not configured')
class PostgresModelCoordinationTests(ModelCoordinationTests):
    def setUp(self):
        from test_allocation import setup_postgres_execution
        setup_postgres_execution(self)

@skipUnless(os.getenv('TEST_POSTGRES_URL'),'PostgreSQL URL not configured')
class PostgresVerificationRecoveryTests(VerificationRecoveryTests):
    def setUp(self):
        from test_allocation import setup_postgres_execution
        setup_postgres_execution(self)

@skipUnless(os.getenv('TEST_POSTGRES_URL'),'PostgreSQL URL not configured')
class PostgresReportAvailabilityTests(ReportAvailabilityTests):
    setUp=controls.PostgresReviewTests.setUp
