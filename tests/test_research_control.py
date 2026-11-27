"""Human approval, shared budgets and real task lineage; external services are mocked."""
import json
import os
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from fastapi.testclient import TestClient
import importlib

import test_conversations as conversations
import test_provider_responses as execution
import test_mechanisms as mechanisms
from online_fixtures import make_provider, QUESTION
from deep_research.adapters.providers import ModelReply
from deep_research.bootstrap import assemble
from deep_research.domain.plan import PlanVersion
from deep_research.domain.run import RunStatus
from deep_research.domain.task import EvidenceRequirement, TaskAttempt
from deep_research.graph.nodes.replan_research import replan_research
from deep_research.graph.nodes.schedule_tasks import schedule_tasks
from deep_research.persistence.records import ResearchNotes
from deep_research.persistence.runs import now, replace
from deep_research.services.control import elapsed, pause_clock, tree
from deep_research.services.evidence import gaps_for
from deep_research.services.execution import StopResearch
from deep_research.services.plans import stop_task
from deep_research.settings import Settings
from deep_research.worker import process_next, worker_runtime


class PlanReviewTests(TestCase):
    setUp = conversations.ConversationTests.setUp
    process = conversations.ConversationTests.process

    def create(self, **options):
        response = self.client.post('/api/runs',json={'question':QUESTION,**options})
        self.assertEqual(response.status_code,202,response.text)
        return response.json()['id']

    def data(self, root): return self.client.get('/api/runs/'+root).json()

    def body(self, data):
        return {'version':data['plan']['version'],'tasks':[{'id':t['id'],'question':t['question'],
            'query':t['initial_queries'][0],'depends_on':t['depends_on']} for t in data['tasks'] if t['id'] in data['plan']['task_ids']]}

    def test_default_waits_before_search_and_survives_restart_and_approval(self):
        root=self.create();self.process();data=self.data(root)
        self.assertEqual(data['run']['status'],'awaiting_plan');self.assertEqual(data['usage']['searches'],0)
        self.assertEqual(data['attempts'],[])
        self.assertFalse(process_next(self.application,Mock(),Mock(),Mock()))
        restarted=assemble(self.application.settings)
        try:self.assertEqual(restarted.runs.get(UUID(root),self.application.settings.workspace_owner).run.status,RunStatus.AWAITING_PLAN)
        finally:restarted.database.close()
        self.assertEqual(self.client.post('/api/conversations/'+root+'/messages',json={'question':'another'}).status_code,409)
        approved=self.client.post('/api/runs/'+root+'/plan/approve',json={'version':data['plan']['version']})
        self.assertEqual(approved.status_code,202,approved.text)
        self.process();result=self.data(root)
        self.assertEqual(result['run']['status'],'completed');self.assertGreater(result['usage']['searches'],0)
        self.assertEqual(result['task_tree'][0]['status'],'verified')
        history=self.client.get('/api/runs/'+root+'/plans').json()
        self.assertEqual(history[0]['review_status'],'approved');self.assertTrue(history[0]['approved_at'])

    def test_edit_keeps_old_snapshot_and_stale_approval_is_rejected(self):
        root=self.create();self.process();data=self.data(root);body=self.body(data)
        body['tasks'][0]['question']='仅检查实验结果';body['tasks'][0]['query']='benchmark experiments'
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,200)
        self.assertEqual(self.client.post('/api/runs/'+root+'/plan/approve',json={'version':1}).status_code,409)
        history=self.client.get('/api/runs/'+root+'/plans').json()
        self.assertEqual(len(history),2)
        self.assertEqual(history[0]['task_snapshots'][0]['question'],data['tasks'][0]['question'])
        self.assertEqual(history[1]['task_snapshots'][0]['question'],'仅检查实验结果')
        self.assertEqual(self.client.post('/api/runs/'+root+'/plan/approve',json={'version':2}).status_code,202)
        self.process();record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        self.assertIn('benchmark experiments',next(iter(record.notebooks.values())).queries)

    def test_dependency_cycle_and_empty_plan_are_rejected(self):
        root=self.create();self.process();data=self.data(root);body=self.body(data)
        body['tasks'][0]['depends_on']=[body['tasks'][0]['id']]
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,409)
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json={'version':1,'tasks':[]}).status_code,422)
        self.assertEqual(self.data(root)['plan']['version'],1)

    def test_cancel_waiting_plan_prevents_late_approval_and_delete_restores_history(self):
        root=self.create();self.process()
        self.assertEqual(self.client.post('/api/runs/'+root+'/cancel').status_code,202)
        self.assertEqual(self.client.post('/api/runs/'+root+'/plan/approve',json={'version':1}).status_code,409)
        self.client.delete('/api/conversations/'+root);self.client.post('/api/conversations/'+root+'/restore')
        self.assertEqual(self.data(root)['run']['status'],'cancelled')

    def test_presets_and_followup_options_reach_the_real_record(self):
        presets=self.client.get('/api/runs/options').json()['presets']
        self.assertEqual(presets['quick']['budget']['max_search_calls'],8)
        self.assertIsNone(presets['deep']['budget']['max_model_tokens'])
        root=self.create(depth='quick',review_plan=False);self.process()
        self.assertEqual(self.data(root)['run']['budget']['max_elapsed_seconds'],300)
        child=self.client.post('/api/conversations/'+root+'/messages',json={'question':'新增研究','depth':'deep','review_plan':True}).json()['id']
        self.process();data=self.data(child)
        self.assertEqual(data['depth'],'deep');self.assertEqual(data['run']['status'],'awaiting_plan')
        self.assertEqual(data['run']['budget']['max_search_calls'],60)

    def test_greeting_does_not_require_approval(self):
        root=self.client.post('/api/runs',json={'question':'你好','review_plan':True}).json()['id']
        self.process();data=self.data(root)
        self.assertEqual(data['run']['status'],'completed');self.assertFalse(data['plan'])

    def test_finite_resume_budget_is_not_silently_removed_and_time_is_cumulative(self):
        cap={**self.application.settings.default_budget.model_dump(),'max_model_tokens':100000,'max_elapsed_seconds':10}
        root=self.create(depth='standard',budget=cap);self.process();owner=self.application.settings.workspace_owner
        def stopped(record):
            record.run=replace(record.run,status=RunStatus.PARTIAL);record.elapsed_seconds=11
        self.application.runs.change(UUID(root),owner,stopped)
        self.assertEqual(self.client.post('/api/runs/'+root+'/resume',json={}).status_code,409)
        cap['max_elapsed_seconds']=100
        self.assertEqual(self.client.post('/api/runs/'+root+'/resume',json={'budget':cap}).status_code,202)
        record=self.application.runs.get(UUID(root),owner)
        self.assertEqual(record.run.budget.max_model_tokens,100000);self.assertEqual(record.elapsed_seconds,11)

    def test_split_plan_waits_for_second_approval_then_children_complete_parent(self):
        root=self.create();self.process()
        self.client.post('/api/runs/'+root+'/plan/approve',json={'version':1})
        provider=make_provider(self.application.settings);original=provider.ask
        def ask(purpose,instruction,data,schema,max_output):
            if purpose=='extract' and data['question']=='研究方法':return ModelReply({'findings':[]},(20,10))
            if purpose=='replan':return ModelReply({'query':'focused research','task_action':'split','reason':'原任务需要分开检查',
                'children':[{'question':'实验设计','query':'benchmark design','covers':[0]}, {'question':'复现结果','query':'replication results','covers':[0]}]},(20,10))
            return original(purpose,instruction,data,schema,max_output)
        provider.ask=ask
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            process_next(self.application,*runtime)
        data=self.data(root)
        self.assertEqual(data['run']['status'],'awaiting_plan',data.get('error'))
        self.assertEqual(data['plan']['version'],2);self.assertEqual(len(data['tasks']),3)
        searches=data['usage']['searches']
        self.assertEqual(len(data['attempts']),1)
        self.assertEqual(self.client.post('/api/runs/'+root+'/plan/approve',json={'version':2}).status_code,202)
        self.process();data=self.data(root)
        self.assertEqual(data['run']['status'],'completed',data.get('error'))
        self.assertGreater(data['usage']['searches'],searches)
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        parent=next(t for t in record.tasks.values() if t.parent_task_id is None)
        self.assertFalse(gaps_for(record,parent.id,verified=True))
        self.assertEqual(len(record.attempts),3)

    def test_concurrent_approvals_only_queue_once(self):
        root=self.create();self.process()
        def approve(index):return self.client.post('/api/runs/'+root+'/plan/approve',json={'version':1}).status_code
        with ThreadPoolExecutor(max_workers=2) as pool:statuses=list(pool.map(approve,range(2)))
        self.assertEqual(sorted(statuses),[202,409])
        self.assertEqual(self.application.runs.get(UUID(root),self.application.settings.workspace_owner).cycle,2)

    def test_plan_edit_can_narrow_scope_but_not_hide_a_dependency(self):
        root=self.create();self.process();owner=self.application.settings.workspace_owner
        record=self.application.runs.get(UUID(root),owner);first=next(iter(record.tasks.values()));second=replace(first,id=uuid4(),question='另一个问题',depends_on=(first.id,))
        def add(record):
            record.tasks[second.id]=second;record.pending_tasks.append(second.id)
            record.plans[-1]=replace(record.plans[-1],task_ids=(first.id,second.id),task_snapshots=(first,second))
        self.application.runs.change(UUID(root),owner,add)
        body=self.body(self.data(root));body['tasks']=body['tasks'][1:]
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,409)
        body['tasks'][0]['depends_on']=[]
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,200)
        record=self.application.runs.get(UUID(root),owner)
        self.assertEqual(record.task_dispositions[first.id],'removed');self.assertEqual(record.pending_tasks,[second.id])

    def test_finite_standard_cap_survives_default_resume(self):
        cap={**self.application.settings.default_budget.model_dump(),'max_model_tokens':100000}
        root=self.create(budget=cap);self.process();owner=self.application.settings.workspace_owner
        self.application.runs.change(UUID(root),owner,lambda r:setattr(r,'run',replace(r.run,status=RunStatus.PARTIAL)))
        self.assertEqual(self.client.post('/api/runs/'+root+'/resume',json={}).status_code,202)
        self.assertEqual(self.data(root)['run']['budget']['max_model_tokens'],100000)

    def test_edited_requirements_update_scope_and_duplicate_keys_are_rejected(self):
        root=self.create();self.process();data=self.data(root);body=self.body(data)
        requirement={**data['tasks'][0]['requirements'][0],'description':'只比较实验结果','min_independent_sources':2}
        body['tasks'][0]['requirements']=[requirement,requirement]
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,409)
        body['tasks'][0]['requirements']=[requirement]
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,200)
        self.assertEqual(self.data(root)['run']['brief']['required_questions'],['只比较实验结果'])

    def test_foreign_owner_cannot_read_or_approve_plan(self):
        root=self.create();self.process()
        self.application.settings.workspace_owner=uuid4()
        self.assertEqual(self.client.post('/api/runs/'+root+'/plan/approve',json={'version':1}).status_code,404)
        self.assertEqual(self.client.get('/api/runs/'+root+'/plans').status_code,404)


class SharedBudgetTests(TestCase):
    setUp = execution.ExecutionTests.setUp

    def test_concurrent_search_admission_never_exceeds_shared_cap(self):
        self.ctx.change(lambda r:setattr(r,'run',replace(r.run,budget=replace(r.run.budget,max_search_calls=3))))
        def reserve(index):
            try:self.ctx.admit(None,searches=1);return True
            except StopResearch:return False
        with ThreadPoolExecutor(max_workers=8) as pool: accepted=list(pool.map(reserve,range(8)))
        self.assertEqual(sum(accepted),3);self.assertEqual(self.ctx.read().charged_searches,3)

    def test_waiting_time_is_not_counted_and_elapsed_limit_blocks_new_requests(self):
        def pause(record):
            record.elapsed_seconds=5;record.started_epoch=time.time()-2;pause_clock(record)
        self.ctx.change(pause);record=self.ctx.read()
        self.assertAlmostEqual(elapsed(record),7,delta=.2)
        with patch('deep_research.services.control.time.time',return_value=time.time()+1000):
            self.assertAlmostEqual(elapsed(record),7,delta=.2)
        self.ctx.change(lambda r:setattr(r,'run',replace(r.run,budget=replace(r.run.budget,max_elapsed_seconds=6))))
        with self.assertRaises(StopResearch):self.ctx.admit(None,searches=1)
        self.assertEqual(self.ctx.read().charged_searches,0)

    def test_parallel_token_reservations_share_one_cap(self):
        self.ctx.change(lambda r:setattr(r,'run',replace(r.run,budget=replace(r.run.budget,max_model_tokens=3000))))
        def reserve(index):
            try:self.ctx.admit(None,tokens=1000);return True
            except StopResearch:return False
        with ThreadPoolExecutor(max_workers=8) as pool:accepted=list(pool.map(reserve,range(8)))
        self.assertEqual(sum(accepted),3);self.assertEqual(self.ctx.read().active_reserved_tokens,3000)


class DynamicTaskTests(TestCase):
    setUp = execution.ExecutionTests.setUp
    populate = mechanisms.EvidenceTests.populate

    def prepare(self, action='split'):
        task_id,aid,sid,findings=self.populate(0)
        def setup(record):
            record.attempts[aid]=replace(record.attempts[aid],status='succeeded',finished_at=now())
            record.tasks[task_id]=replace(record.tasks[task_id],requirements=(
                EvidenceRequirement(key='results',description='实验结果'),EvidenceRequirement(key='limits',description='适用限制')))
            record.plans=[PlanVersion(id=uuid4(),run_id=record.run.id,version=1,task_ids=(task_id,),reason='initial',created_at=now(),task_snapshots=(record.tasks[task_id],))]
        self.ctx.change(setup)
        children=[{'question':'实验效果','query':'benchmark results','covers':[0]}, {'question':'适用范围','query':'limitations','covers':[1]}]
        payload={'query':'focused evidence','task_action':action,'strategy':'new_sources','reason':'两个缺口需要分别取证','children':children}
        if action=='supplement': payload['children']=[{'question':'补充原文','query':'source results limits','covers':[0,1]}]
        provider=Mock();provider.ask.return_value=ModelReply(payload,(20,10));self.ctx.provider=provider
        return task_id,aid,payload

    def test_split_creates_real_children_with_inherited_requirements_and_schedule(self):
        parent,aid,_=self.prepare()
        result=replan_research({},SimpleNamespace(context=self.ctx));record=self.ctx.read()
        self.assertEqual(result['action'],'resume');self.assertEqual(len(record.tasks),3)
        self.assertEqual(record.task_dispositions[parent],'expanded')
        children=[t for t in record.tasks.values() if t.parent_task_id==parent]
        self.assertEqual({t.requirements[0].key for t in children},{'results','limits'})
        self.assertTrue(all(t.origin=='split' for t in children));self.assertEqual(len(record.plans[0].task_snapshots),1)
        ready=schedule_tasks({},SimpleNamespace(context=self.ctx))['ready_task_ids']
        self.assertEqual(set(ready),set(map(str,record.pending_tasks)))
        self.assertEqual(tree(record)[0]['status'],'expanded')

    def test_supplement_is_new_attempt_target_and_parent_keeps_coverage_gaps(self):
        parent,_,_=self.prepare('supplement');replan_research({},SimpleNamespace(context=self.ctx));record=self.ctx.read()
        child=next(t for t in record.tasks.values() if t.parent_task_id==parent)
        self.assertEqual(child.origin,'supplement');self.assertEqual(len(gaps_for(record,parent,verified=True)),2)
        self.assertEqual(record.pending_tasks,[child.id])

    def test_invalid_split_cannot_drop_an_uncovered_requirement(self):
        parent,_,payload=self.prepare();payload['children'][1]['covers']=[0]
        self.ctx.provider.ask.return_value=ModelReply(payload,(20,10))
        self.assertEqual(replan_research({},SimpleNamespace(context=self.ctx))['action'],'report')
        self.assertEqual(len(self.ctx.read().tasks),1)

    def test_user_stop_cascades_and_blocks_further_admission(self):
        parent,_,_=self.prepare();replan_research({},SimpleNamespace(context=self.ctx))
        record=self.ctx.read();child=next(t for t in record.tasks.values() if t.parent_task_id==parent);aid=uuid4()
        self.ctx.change(lambda r:r.attempts.update({aid:TaskAttempt(id=aid,task_id=child.id,number=1,status='running',started_at=now())}))
        self.ctx.change(lambda r:stop_task(r,parent,'用户停止'))
        with self.assertRaises(StopResearch):self.ctx.admit(aid,searches=1)
        self.assertFalse(self.ctx.read().pending_tasks)
        self.assertTrue(all(row['status']=='stopped' for row in tree(self.ctx.read())))

    def test_no_progress_stop_is_durable_and_does_not_fake_complete(self):
        parent,_,_=self.prepare();self.ctx.change(lambda r:r.no_progress_counts.update({parent:2}))
        replan_research({},SimpleNamespace(context=self.ctx));record=self.ctx.read()
        self.ctx.provider.ask.assert_not_called();self.assertEqual(record.task_dispositions[parent],'stopped')
        self.assertTrue(gaps_for(record,parent,verified=True))


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL URL not configured')
class PostgresReviewTests(PlanReviewTests):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        url=os.environ['TEST_POSTGRES_URL'];schema='test_control_'+uuid4().hex
        with psycopg.connect(url,autocommit=True) as conn:conn.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        def clean():
            with psycopg.connect(url,autocommit=True) as conn:conn.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
        self.addCleanup(clean)
        self.application=assemble(Settings(_env_file=None,data_dir=Path(self.folder.name),database_url=make_conninfo(url,options='-c search_path='+schema+',public'),model='test',model_api_key='fake',tavily_api_key='fake'))
        self.api=importlib.import_module('deep_research.api.app')
        mount=patch.object(self.api,'assemble',return_value=self.application);mount.start();self.addCleanup(mount.stop)
        self.client=TestClient(self.api.app);self.client.__enter__();self.addCleanup(self.client.__exit__,None,None,None)
