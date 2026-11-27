"""Multi-agent scheduling, autonomous choices, handoffs, scoped recovery and novelty."""
import time
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import Mock, patch
from uuid import UUID,uuid4

import test_conversations as conversations
import test_provider_responses as execution
import test_mechanisms as mechanisms
import test_research_control as controls
from online_fixtures import make_provider,TEXT
from deep_research.adapters.providers import ModelReply,ProviderError
from deep_research.domain.plan import PlanVersion
from deep_research.domain.run import ResearchBrief
from deep_research.domain.task import ResearchTask,TaskBudget,EvidenceRequirement,TaskAttempt,TaskResult
from deep_research.graph.nodes.run_research import _research_task,_close_running,_begin
import deep_research.graph.nodes.run_research as runner
from deep_research.graph.nodes.research.build import build_research_graph
from deep_research.graph.nodes.research.nodes.plan_query import plan_query,QueryChoice
from deep_research.graph.nodes.research.nodes.assess_progress import assess_progress
from deep_research.graph.nodes.replan_research import replan_research
from deep_research.graph.nodes.verify_evidence import _review_task
from deep_research.persistence.checkpoints import open_checkpointer
from deep_research.persistence.records import ResearchNotes
from deep_research.persistence.runs import now,replace
from deep_research.services.execution import AttemptSuperseded
from deep_research.services.agent_progress import initialize_progress,record_progress
from deep_research.services.agent_protocol import accept_handoff
from deep_research.services.control import execution_done
from deep_research.worker import worker_runtime,process_next


class RollingSchedulerTests(TestCase):
    setUp=conversations.ConversationTests.setUp

    def create(self):
        response=self.client.post('/api/runs',json={'question':'并行协调研究','review_plan':False})
        self.assertEqual(response.status_code,202);return response.json()['id']

    def provider(self,tasks):
        provider=make_provider(self.application.settings);base=provider.ask
        def ask(purpose,instruction,data,schema,max_output):
            if purpose=='plan':return ModelReply({'tasks':tasks},(20,10))
            if purpose=='query':return ModelReply({'query':data['seed_query']},(20,10))
            return base(purpose,instruction,data,schema,max_output)
        provider.ask=ask
        return provider

    def task(self,question,query,**extra):return {'question':question,'query':query,'covers':[0],**extra}

    def test_downstream_starts_after_acceptance_without_waiting_for_unrelated_slow_task(self):
        root=self.create();slow=Event();downstream=Event();release=Event();order=[]
        provider=self.provider([self.task('Fast upstream','fast-root'),self.task('Slow independent','slow-root'),self.task('Downstream','child',depends_on=[0])])
        original_search,original_ask=provider.search,provider.ask
        def search(query):
            if query=='slow-root':slow.set();release.wait(5);order.append('slow-returned')
            return original_search(query)
        def ask(purpose,instruction,data,schema,max_output):
            if purpose=='query' and data.get('question')=='Downstream':
                record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
                upstream=next(t for t in record.tasks.values() if t.question=='Fast upstream')
                self.assertTrue(execution_done(record,upstream.id));order.append('downstream-started');downstream.set()
            return original_ask(purpose,instruction,data,schema,max_output)
        provider.search=search;provider.ask=ask
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future=executor.submit(process_next,self.application,*runtime)
                try:
                    self.assertTrue(slow.wait(3));self.assertTrue(downstream.wait(3),'A completed prerequisite must unlock its child while an unrelated search is blocked')
                finally:release.set()
                self.assertTrue(future.result(8))
        self.assertLess(order.index('downstream-started'),order.index('slow-returned'))
        data=self.client.get('/api/runs/'+root).json()
        self.assertEqual(data['run']['status'],'completed',data.get('error'))
        self.assertTrue(all(row['handoff']['state']=='accepted' for row in data['task_tree']))

    def test_retry_resumes_failed_body_step_without_searching_again(self):
        root=self.create();provider=self.provider([self.task('Recoverable task','body-query')]);searches=[];extracts=[]
        from deep_research.persistence.records import SearchHit
        def search(query):searches.append(query);return [SearchHit(url='https://example.org/paper',title='Paper')]
        def extract(hits):
            extracts.append(hits)
            if len(extracts)<=2:raise ProviderError('temporary extract outage',retryable=True,usage=(0,0))
            return [hit.model_copy(update={'text':TEXT}) for hit in hits]
        provider.search=search;provider.extract=extract
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            self.assertTrue(process_next(self.application,*runtime))
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        attempts=sorted(record.attempts.values(),key=lambda a:a.number)
        self.assertEqual(len(attempts),2);self.assertEqual(attempts[0].status.value,'failed')
        self.assertEqual(attempts[0].last_node,'read_sources');self.assertEqual(attempts[1].resumed_from_attempt,attempts[0].id)
        self.assertEqual(attempts[1].status.value,'succeeded');self.assertEqual(len(searches),1);self.assertEqual(len(extracts),3)
        self.assertEqual(record.charged_searches,4);self.assertEqual(record.run.status.value,'completed')

    def test_permanent_task_failure_does_not_abort_independent_work_or_retry(self):
        root=self.create();provider=self.provider([self.task('Bad task','bad'),self.task('Good task','good')]);base=provider.search;bad=[]
        def search(query):
            if query=='bad':bad.append(query);raise ProviderError('permanent denied',retryable=False,usage=(0,0),status_code=403)
            return base(query)
        provider.search=search
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:process_next(self.application,*runtime)
        data=self.client.get('/api/runs/'+root).json()
        self.assertEqual(data['run']['status'],'partial');self.assertEqual(len(bad),1)
        by_name={row['task']['question']:row for row in data['task_tree']}
        self.assertEqual(by_name['Good task']['handoff']['state'],'accepted')
        self.assertEqual(by_name['Bad task']['handoff']['state'],'failed');self.assertEqual(by_name['Bad task']['retries'],0)

    def test_unaccepted_handoff_blocks_dependent_task(self):
        root=self.create();provider=self.provider([self.task('Bad upstream','bad'),self.task('Dependent','dependent',depends_on=[0])]);base=provider.search;seen=[]
        def search(query):
            seen.append(query)
            if query=='bad':raise ProviderError('denied',retryable=False,usage=(0,0))
            return base(query)
        provider.search=search
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:process_next(self.application,*runtime)
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        downstream=next(t for t in record.tasks.values() if t.question=='Dependent')
        self.assertFalse(any(a.task_id==downstream.id for a in record.attempts.values()))
        self.assertTrue(any(m.kind=='blocked' and m.sender_task_id==downstream.id for m in record.agent_messages))
        self.assertEqual(record.run.status.value,'failed')
        self.assertIsNone(record.report)

    def test_retryable_failure_has_a_finite_task_retry_limit(self):
        root=self.create();provider=self.provider([self.task('Temporary failure','retry-query')]);calls=[]
        def search(query):calls.append(query);raise ProviderError('still unavailable',retryable=True,usage=(0,0))
        provider.search=search
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:process_next(self.application,*runtime)
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        self.assertEqual(len(record.attempts),2);self.assertEqual(len(calls),4)
        self.assertEqual(sum(record.task_retry_counts.values()),1);self.assertEqual(record.charged_searches,4)

    def test_unexpected_child_error_is_isolated(self):
        root=self.create();provider=self.provider([self.task('Broken task','broken'),self.task('Working task','working')]);base=provider.search
        def search(query):
            if query=='broken':raise ValueError('synthetic internal failure')
            return base(query)
        provider.search=search
        with self.assertLogs('deep_research.graph.nodes.run_research',level='ERROR'),patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:process_next(self.application,*runtime)
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        self.assertEqual(record.run.status.value,'partial')
        self.assertTrue(any(a.error and a.error.code=='agent_internal_error' for a in record.attempts.values()))
        self.assertTrue(any(result.handoff.state=='accepted' for result in record.results.values()))

    def test_timeout_recovery_fences_old_attempt_and_reuses_late_search_response(self):
        root=self.create();provider=self.provider([self.task('Slow recoverable','slow-recover')]);base=provider.search
        entered=Event();timed_out=Event();retry_started=Event();release=Event();calls=[]
        def search(query):
            calls.append(query)
            if len(calls)==1:
                owner=self.application.settings.workspace_owner
                def shorten(record):
                    key=next(iter(record.tasks));record.tasks[key]=replace(record.tasks[key],budget=replace(record.tasks[key].budget,max_elapsed_seconds=1))
                self.application.runs.change(UUID(root),owner,shorten);entered.set();release.wait(8)
            return base(query)
        def close(*args,**kwargs):_close_running(*args,**kwargs);timed_out.set()
        def begin(*args,**kwargs):
            attempt=_begin(*args,**kwargs)
            if attempt and attempt.number==2:retry_started.set()
            return attempt
        provider.search=search
        with patch.object(runner,'_close_running',side_effect=close),patch.object(runner,'_begin',side_effect=begin),patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future=executor.submit(process_next,self.application,*runtime)
                try:
                    self.assertTrue(entered.wait(3));self.assertTrue(timed_out.wait(4));self.assertTrue(retry_started.wait(3))
                finally:release.set()
                self.assertTrue(future.result(8))
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        attempts=sorted(record.attempts.values(),key=lambda a:a.number)
        self.assertEqual(len(attempts),2);self.assertEqual(attempts[0].error.code,'task_timeout')
        self.assertEqual(attempts[1].status.value,'succeeded');self.assertEqual(len(calls),1)
        self.assertFalse(record.notebooks[attempts[0].id].findings)
        self.assertEqual(record.results[attempts[1].id].handoff.state,'accepted')

    def test_stopped_inflight_task_cannot_publish_late_findings(self):
        root=self.create();provider=self.provider([self.task('Stop branch','stop-branch')]);base=provider.search
        entered=Event();closed=Event();release=Event()
        def search(query):entered.set();release.wait(6);return base(query)
        def close(*args,**kwargs):
            _close_running(*args,**kwargs)
            if kwargs.get('cancelled'):closed.set()
        provider.search=search
        with patch.object(runner,'_close_running',side_effect=close),patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future=executor.submit(process_next,self.application,*runtime)
                try:
                    self.assertTrue(entered.wait(3));record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
                    key=next(iter(record.tasks));self.assertEqual(self.client.post(f'/api/runs/{root}/tasks/{key}/stop').status_code,200)
                    self.assertTrue(closed.wait(3))
                finally:release.set()
                future.result(8)
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        self.assertTrue(all(a.status.value=='cancelled' for a in record.attempts.values()))
        self.assertFalse(record.evidence);self.assertEqual(record.task_retry_counts,{})


class AutonomousAgentTests(TestCase):
    setUp=execution.ExecutionTests.setUp
    populate=mechanisms.EvidenceTests.populate

    def new_task(self):
        other,_,sid,findings=self.populate(1);task=uuid4()
        def add(record):
            record.tasks[task]=replace(record.tasks[other],id=task,question='Need focused evidence')
            record.pending_tasks=[task]
        self.ctx.change(add)
        return task,other,sid,findings[0]

    def invoke(self,task):
        with open_checkpointer(self.application.settings) as saver:
            self.ctx.research_graph=build_research_graph(saver)
            return _research_task(self.ctx,task)

    def test_agent_requests_typed_help_and_cannot_self_accept(self):
        task,other,_,_=self.new_task();provider=Mock()
        provider.ask.return_value=ModelReply({'next_action':'ask_help','reason':'需要同伴确认缺失的输入条件','recipient_task_id':str(other)},(20,10));self.ctx.provider=provider
        attempt=self.invoke(task);record=self.ctx.read()
        self.assertEqual(record.results[attempt].stop_reason.value,'needs_help')
        self.assertEqual(record.results[attempt].handoff.state,'needs_help')
        self.assertTrue(any(m.kind=='help' and m.sender_task_id==task and m.receiver_task_id==other for m in record.agent_messages))
        provider.search.assert_not_called();self.assertFalse(execution_done(record,task))

    def test_finish_with_missing_requirements_remains_partial(self):
        task,_,_,_=self.new_task();self.ctx.provider=Mock()
        self.ctx.provider.ask.return_value=ModelReply({'next_action':'finish','reason':'现有资料不足，交回缺口'},(20,10))
        attempt=self.invoke(task)
        self.assertEqual(self.ctx.read().results[attempt].handoff.state,'partial')
        self.assertFalse(execution_done(self.ctx.read(),task))

    def test_reuse_action_uses_compact_shared_records_and_preserves_evidence(self):
        task,other,sid,finding=self.new_task();provider=Mock()
        def ask(purpose,instruction,data,schema,max_output):
            if purpose=='query':return ModelReply({'next_action':'reuse','source_ids':[str(sid)],'reason':'同伴已有对应原文'},(20,10))
            self.assertTrue(data['reuse_only']);self.assertEqual(data['sources'],[])
            return ModelReply({'findings':[],'reused_findings':[{'finding_id':str(finding.id),'requirement_key':'results'}]},(20,10))
        provider.ask.side_effect=ask;self.ctx.provider=provider
        attempt=self.invoke(task);record=self.ctx.read()
        self.assertEqual(record.notebooks[attempt].decisions[0].action,'reuse')
        self.assertEqual(record.notebooks[attempt].findings[0].evidence_ids,finding.evidence_ids)
        provider.search.assert_not_called();provider.extract.assert_not_called()
        self.assertEqual(record.results[attempt].handoff.state,'partial','Candidate reuse must still wait for verification')

    def test_read_action_cannot_fetch_model_invented_sources(self):
        task,_,sid,_=self.new_task();provider=Mock();calls=[]
        def ask(purpose,instruction,data,schema,max_output):
            calls.append(purpose)
            if purpose=='query':return ModelReply({'next_action':'read','source_ids':[str(uuid4())]},(20,10))
            return ModelReply({'findings':[]},(20,10))
        provider.ask.side_effect=ask;self.ctx.provider=provider
        self.invoke(task)
        provider.search.assert_not_called();provider.extract.assert_not_called()
        self.assertTrue(all(key in self.ctx.read().snapshots for note in self.ctx.read().notebooks.values() for key in note.snapshot_ids))

    def test_persisted_action_is_replayed_without_a_second_decision_call(self):
        task,_,_,_=self.new_task();aid=uuid4()
        self.ctx.change(lambda r:(r.attempts.update({aid:TaskAttempt(id=aid,task_id=task,number=1,status='running',started_at=now())}),r.notebooks.update({aid:ResearchNotes()})))
        self.ctx.provider=Mock();self.ctx.provider.ask.return_value=ModelReply({'next_action':'ask_help','reason':'缺少输入'},(20,10))
        state={'task_id':str(task),'attempt_id':str(aid),'round':1}
        first=plan_query(state,SimpleNamespace(context=self.ctx));second=plan_query(state,SimpleNamespace(context=self.ctx))
        self.assertEqual(first,second);self.assertEqual(self.ctx.provider.ask.call_count,1)

    def test_peer_acceptance_replies_to_a_help_request(self):
        task,other,_,_=self.new_task();self.ctx.provider=Mock()
        self.ctx.provider.ask.return_value=ModelReply({'next_action':'ask_help','reason':'请提供原文依据','recipient_task_id':str(other)},(20,10))
        self.invoke(task)
        provider=make_provider(self.application.settings);self.addCleanup(provider.close);self.ctx.provider=provider
        _review_task(self.ctx,other)
        def handoff(record):
            prior=next(a for a in record.attempts.values() if a.task_id==other)
            record.attempts[prior.id]=replace(prior,status='succeeded',finished_at=now())
            record.results[prior.id]=TaskResult(id=prior.id,task_id=other,attempt_id=prior.id,stop_reason='requirements_met',findings=tuple(record.notebooks[prior.id].findings))
            accept_handoff(record,prior.id)
        self.ctx.change(handoff)
        messages=self.ctx.read().agent_messages
        self.assertTrue(any(m.kind=='help' and m.handled for m in messages))
        self.assertTrue(any(m.kind=='handoff' and m.receiver_task_id==task and m.sender_task_id==other for m in messages))


class ProgressAndFenceTests(TestCase):
    setUp=execution.ExecutionTests.setUp
    populate=mechanisms.EvidenceTests.populate

    def test_exhausted_global_budget_reports_without_redispatching_pending_tasks(self):
        from deep_research.graph.nodes.schedule_tasks import schedule_tasks
        task,_,_,_=self.populate(0)
        def exhaust(record):
            record.run=replace(record.run,budget=replace(record.run.budget,max_model_tokens=1))
            record.charged_tokens=1
            record.pending_tasks=[task]
        self.ctx.change(exhaust)
        self.assertEqual(schedule_tasks({},SimpleNamespace(context=self.ctx))['action'],'report')
        self.assertEqual(runner.run_research({},SimpleNamespace(context=self.ctx)),{})
        self.assertEqual(self.ctx.read().pending_tasks,[task])

    def test_late_receipt_settles_but_expired_attempt_cannot_write_more_state(self):
        task,attempt,_,_=self.populate(0);entered=Event();release=Event();provider=Mock()
        def ask(*args):entered.set();release.wait(3);return ModelReply({'query':'safe'},(20,10))
        provider.ask.side_effect=ask;self.ctx.provider=provider
        def work():
            with self.ctx.bind_attempt(attempt):
                self.ctx.ask('query','Choose query',{},QueryChoice,attempt)
                self.ctx.change(lambda r:r.notebooks[attempt].queries.append('stale write'))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(work);self.assertTrue(entered.wait(2))
            try:_close_running(self.ctx,attempt)
            finally:release.set()
            with self.assertRaises(AttemptSuperseded):future.result(4)
        record=self.ctx.read();self.assertEqual(record.confirmed_input_tokens+record.confirmed_output_tokens,30)
        self.assertEqual(record.active_reserved_tokens,0);self.assertEqual(record.attempts[attempt].status.value,'failed')
        self.assertNotIn('stale write',record.notebooks[attempt].queries)

    def test_duplicate_finding_ids_and_paraphrases_do_not_reset_progress(self):
        task,old,sid,findings=self.populate(1);attempt=uuid4()
        def setup(record):
            record.tasks[task]=replace(record.tasks[task],requirements=(EvidenceRequirement(key='results',description='结果',min_independent_sources=2),))
            record.attempts[attempt]=TaskAttempt(id=attempt,task_id=task,number=2,status='running',started_at=now())
            record.notebooks[attempt]=ResearchNotes(snapshot_ids=[sid]);initialize_progress(record,task,attempt)
            record.notebooks[attempt].findings.append(replace(findings[0],id=uuid4(),text='Paraphrase of the same evidence'))
        self.ctx.change(setup)
        assess_progress({'task_id':str(task),'attempt_id':str(attempt),'round':1},SimpleNamespace(context=self.ctx))
        self.ctx.change(lambda r:r.notebooks[attempt].findings.append(replace(findings[0],id=uuid4(),text='Another paraphrase')))
        result=assess_progress({'task_id':str(task),'attempt_id':str(attempt),'round':2},SimpleNamespace(context=self.ctx))
        self.assertEqual(result['stop_reason'],'no_new_evidence')
        self.assertEqual([row.gain for row in self.ctx.read().notebooks[attempt].progress],[0,0])

    def test_plan_assessment_is_idempotent_and_stagnant_cycles_converge(self):
        task,aid,_,_=self.populate(0)
        def setup(record):
            record.notebooks[aid].queries=['known query']
            record.plans=[PlanVersion(id=uuid4(),run_id=record.run.id,version=1,task_ids=(task,),reason='initial',created_at=now())]
        self.ctx.change(setup);self.ctx.provider=Mock()
        self.ctx.provider.ask.return_value=ModelReply({'query':'known query'},(20,10))
        replan_research({},SimpleNamespace(context=self.ctx));replan_research({},SimpleNamespace(context=self.ctx))
        self.assertEqual(self.ctx.read().stagnant_plan_cycles,0)
        for version in [2,3]:
            def advance(record):
                record.plans.append(PlanVersion(id=uuid4(),run_id=record.run.id,version=version,previous_plan_id=record.plans[-1].id,
                    task_ids=(task,),reason='another cycle',created_at=now()))
            self.ctx.change(advance);self.ctx.provider.reset_mock();result=replan_research({},SimpleNamespace(context=self.ctx))
        self.assertEqual(self.ctx.read().stagnant_plan_cycles,2);self.ctx.provider.ask.assert_not_called()
        self.assertEqual(result['action'],'report')


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL URL not configured')
class PostgresRollingSchedulerTests(RollingSchedulerTests):
    setUp=controls.PostgresReviewTests.setUp


def setup_postgres_execution(case):
    from test_allocation import setup_postgres_execution as setup
    setup(case)


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL URL not configured')
class PostgresAutonomousAgentTests(AutonomousAgentTests):
    def setUp(self):setup_postgres_execution(self)


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL URL not configured')
class PostgresProgressAndFenceTests(ProgressAndFenceTests):
    def setUp(self):setup_postgres_execution(self)
