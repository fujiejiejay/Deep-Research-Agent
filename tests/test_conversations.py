"""Conversation persistence, ownership, routing, recovery and evidence references."""
import importlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
from fastapi.testclient import TestClient

from deep_research.adapters.providers import LiveProvider
from deep_research.bootstrap import assemble
from deep_research.domain.run import RunStatus
from deep_research.persistence.conversations import ConversationRepository
from deep_research.persistence.runs import LeaseLost, RunNotFound, replace
from deep_research.services.execution import Execution
from deep_research.settings import Settings
from deep_research.worker import process_next, worker_runtime
from online_fixtures import QUESTION, make_provider


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.application = assemble(Settings(_env_file=None, data_dir=Path(self.folder.name), model='test', model_api_key='fake', tavily_api_key='fake'))
        self.repo = ConversationRepository(self.application.database)
        self.api = importlib.import_module('deep_research.api.app')
        self.mount = patch.object(self.api, 'assemble', return_value=self.application); self.mount.start(); self.addCleanup(self.mount.stop)
        self.client = TestClient(self.api.app); self.client.__enter__(); self.addCleanup(self.client.__exit__, None,None,None)

    def create(self):
        response=self.client.post('/api/runs',json={'review_plan':False,'question':QUESTION});self.assertEqual(response.status_code,202)
        return response.json()['id']

    def process(self):
        with patch('deep_research.worker.provider_for', return_value=make_provider(self.application.settings)):
            with worker_runtime(self.application) as runtime:
                self.assertTrue(process_next(self.application,*runtime))

    def test_new_conversation_and_idempotent_schema_setup(self):
        root=self.create();self.application.database.setup()
        listed=self.client.get('/api/conversations').json()
        self.assertEqual([c['id'] for c in listed],[root])
        data=self.client.get('/api/conversations/'+root).json()
        self.assertEqual(len(data['turns']),1)
        self.assertEqual(data['turns'][0]['run']['user_question'],QUESTION)

    def test_existing_sqlite_database_is_migrated_without_rewriting_payload(self):
        # Create a pre-feature schema and prove migration preserves the saved run/report data.
        legacy=Path(self.folder.name)/'legacy';legacy.mkdir()
        con=sqlite3.connect(legacy/'research.sqlite')
        schema=(Path(self.api.__file__).parents[1]/'persistence/migrations/001_initial.sql').read_text(encoding='utf-8-sig')
        con.executescript(schema)
        con.execute('CREATE TABLE research_schema_versions(name TEXT PRIMARY KEY)')
        con.execute('INSERT INTO research_schema_versions VALUES (?)',('001_initial.sql',))
        con.execute('INSERT INTO research_runs(id,owner_id,mode,status,changed_at,payload) VALUES(?,?,?,?,?,?)',('old-id','owner','live','completed','2026-01-01','{"original":"unchanged"}'))
        con.commit();con.close()
        assemble(Settings(_env_file=None,data_dir=legacy))
        con=sqlite3.connect(legacy/'research.sqlite')
        self.assertEqual(con.execute('SELECT conversation_id,payload FROM research_runs').fetchone(),('old-id','{"original":"unchanged"}'));con.close()

    def test_busy_conversation_rejects_second_turn(self):
        root=self.create()
        self.assertEqual(self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'追问'}).status_code,409)

    def test_answer_reuses_sources_without_searching_or_new_research_tasks(self):
        root=self.create();self.process()
        first=self.client.get('/api/runs/'+root).json()
        result=self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'解释已有研究方法'})
        self.assertEqual(result.status_code,202);child=result.json()['id'];self.process()
        record=self.client.get('/api/runs/'+child).json()
        self.assertEqual(record['run']['status'],'completed')
        self.assertEqual(record['usage']['searches'],0)
        self.assertEqual(record['tasks'],[])
        turns=self.client.get('/api/conversations/'+root).json()['turns']
        self.assertEqual(len(turns),2)
        self.assertTrue(turns[1]['answer']);self.assertEqual(len(turns[1]['citations']),1)
        self.assertEqual(turns[1]['citations'][0]['source']['url'],'https://example.org/research')
        self.assertEqual(self.client.get('/api/runs/'+root).json()['report']['id'],first['report']['id'])
        self.assertEqual(len(self.client.get('/api/conversations').json()),1)

    def test_automatic_new_research_stays_in_original_conversation(self):
        root=self.create();self.process()
        response=self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'新增一些最新资料'})
        child=response.json()['id'];self.process()
        data=self.client.get('/api/runs/'+child).json()
        self.assertTrue(data['report']);self.assertGreater(data['usage']['searches'],0)
        self.assertEqual(data['conversation_id'],root)
        self.assertEqual(len(self.client.get('/api/conversations/'+root).json()['turns']),2)

    def test_legacy_research_hint_still_uses_model_intent(self):
        root=self.create();self.process()
        response=self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'继续研究新的方向','force_research':True})
        self.process()
        data=self.client.get('/api/runs/'+response.json()['id']).json()
        self.assertTrue(data['report'])

    def test_multiple_answer_turns_survive_new_application_instance(self):
        root=self.create();self.process()
        for question in ('解释实验方法','再总结一下'):
            self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':question});self.process()
        restarted=assemble(self.application.settings)
        records=ConversationRepository(restarted.database).turns(UUID(root),restarted.settings.workspace_owner)
        self.assertEqual(len(records),3)
        self.assertTrue(records[-1].assistant_answer)

    def test_delete_hides_all_turns_and_restore_retains_answers(self):
        root=self.create();self.process()
        child=self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'解释'}).json()['id'];self.process()
        self.assertEqual(self.client.delete('/api/conversations/'+root).status_code,204)
        self.assertEqual(self.client.get('/api/conversations').json(),[])
        self.assertEqual(self.client.get('/api/runs/'+child).status_code,404)
        self.assertEqual(self.client.get('/api/conversations/'+root).status_code,404)
        self.assertEqual(len(self.client.get('/api/conversations?deleted=true').json()),1)
        self.assertEqual(self.client.post('/api/conversations/'+root+'/restore').status_code,204)
        turns=self.client.get('/api/conversations/'+root).json()['turns']
        self.assertEqual(len(turns),2);self.assertTrue(turns[-1]['answer'])

    def test_delete_queued_turn_prevents_claim_and_restore_does_not_restart(self):
        root=self.create();self.client.delete('/api/conversations/'+root)
        self.assertIsNone(self.application.runs.claim(self.application.settings.workspace_owner))
        self.client.post('/api/conversations/'+root+'/restore')
        self.assertEqual(self.client.get('/api/runs/'+root).json()['run']['status'],'cancelled')
        self.assertIsNone(self.application.runs.claim(self.application.settings.workspace_owner))

    def test_delete_revokes_active_worker_read_write_and_renewal(self):
        from uuid import UUID
        root=self.create();record,lease=self.application.runs.claim(self.application.settings.workspace_owner)
        ctx=Execution(self.application.settings,self.application.runs,self.application.memory,None,None,record.run.owner_id,record.run.id,lease)
        self.client.delete('/api/conversations/'+root)
        with self.assertRaises(LeaseLost):ctx.read()
        with self.assertRaises(LeaseLost):ctx.change(lambda r:None)
        self.assertFalse(self.application.runs.renew(UUID(root),lease))

    def test_different_owner_cannot_read_delete_restore_or_append(self):
        from uuid import UUID
        root=self.create();stranger=uuid4()
        for method in ('turns','delete','restore'):
            with self.assertRaises(RunNotFound):getattr(self.repo,method)(UUID(root),stranger)
        with self.assertRaises(RunNotFound):self.repo.add_turn(UUID(root),stranger,'private')
        self.assertEqual(self.repo.list(stranger),[])
        self.assertEqual(len(self.client.get('/api/conversations').json()),1)

    def test_cannot_append_to_deleted_conversation(self):
        root=self.create();self.process();self.client.delete('/api/conversations/'+root)
        self.assertEqual(self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'追问'}).status_code,404)

    def test_empty_followup_is_rejected(self):
        root=self.create();self.process()
        self.assertEqual(self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'   '}).status_code,422)

    def test_unknown_citation_is_not_published(self):
        from deep_research.services.conversations import handle_follow_up
        from deep_research.adapters.providers import ProviderError
        from uuid import UUID
        root=self.create();self.process()
        child=self.repo.add_turn(UUID(root),self.application.settings.workspace_owner,'解释')
        record,lease=self.application.runs.claim(self.application.settings.workspace_owner)
        body={'choices':[{'message':{'content':json.dumps({'action':'answer','answer':'unsupported','citation_ids':['invented']})},'finish_reason':'stop'}],'usage':{'prompt_tokens':1,'completion_tokens':1}}
        provider=LiveProvider(self.application.settings,transport=httpx.MockTransport(lambda req:httpx.Response(200,json=body)))
        self.addCleanup(provider.close)
        ctx=Execution(self.application.settings,self.application.runs,self.application.memory,provider,None,record.run.owner_id,record.run.id,lease)
        with self.assertRaises(ProviderError):handle_follow_up(ctx)
        self.assertIsNone(self.application.runs.get(child.run.id,child.run.owner_id).assistant_answer)


    def test_concurrent_followups_only_accept_one_pending_turn(self):
        from concurrent.futures import ThreadPoolExecutor
        from deep_research.persistence.runs import InvalidTransition
        root=self.create();self.process()
        def submit(number):
            try:
                self.repo.add_turn(UUID(root),self.application.settings.workspace_owner,'追问'+str(number))
                return 'accepted'
            except InvalidTransition:
                return 'busy'
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(submit,range(2)))
        self.assertEqual(sorted(results),['accepted','busy'])

    def test_worker_exits_cleanly_if_conversation_deleted_during_provider_call(self):
        root=self.create();self.process()
        self.client.post('/api/conversations/'+root+'/messages',json={'review_plan':False,'question':'解释方法'})
        def handler(request):
            self.repo.delete(UUID(root),self.application.settings.workspace_owner)
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'action':'answer','answer':'deleted turn','citation_ids':[]})}}], 'usage':{'prompt_tokens':20,'completion_tokens':10}})
        provider=LiveProvider(self.application.settings,transport=httpx.MockTransport(handler))
        with patch('deep_research.worker.provider_for',return_value=provider), worker_runtime(self.application) as runtime:
            self.assertTrue(process_next(self.application,*runtime))
        self.assertEqual(self.client.get('/api/conversations').json(),[])
        self.assertIsNone(self.application.runs.claim(self.application.settings.workspace_owner))
