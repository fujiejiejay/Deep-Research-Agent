"""Every new unclassified message uses model intent, independent of keywords or UI hints."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID

import httpx
import test_conversations as fixtures
from online_fixtures import make_provider
from deep_research.adapters.providers import LiveProvider
from deep_research.persistence.runs import replace
from deep_research.worker import process_next, worker_runtime


class UnifiedIntentTests(unittest.TestCase):
    setUp=fixtures.ConversationTests.setUp
    process=fixtures.ConversationTests.process
    create=fixtures.ConversationTests.create

    def answer_provider(self):
        self.model_calls=[]
        def handler(request):
            self.model_calls.append(json.loads(request.content))
            return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'action':'answer','answer_kind':'chat','answer':'可以，我们直接聊。','citation_ids':[]})}}], 'usage':{'prompt_tokens':10,'completion_tokens':10}})
        provider=LiveProvider(self.application.settings,transport=httpx.MockTransport(handler));self.addCleanup(provider.close)
        return provider

    def test_old_research_kind_without_keywords_still_uses_model_intent(self):
        root=self.create()
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        self.application.runs.change(record.run.id,record.run.owner_id,lambda r:(setattr(r,'request_kind','research'),setattr(r,'run',replace(r.run,user_question='随便聊两句'))))
        graph=Mock()
        self.assertTrue(process_next(self.application,self.answer_provider(),graph,None))
        graph.invoke.assert_not_called()
        self.assertEqual(len(self.model_calls),1)
        self.assertEqual(self.client.get('/api/runs/'+root).json()['assistant_answer'],'可以，我们直接聊。')

    def test_legacy_force_hint_cannot_bypass_model_intent(self):
        root=self.create();self.process()
        child=self.client.post('/api/conversations/'+root+'/messages',json={'question':'聊聊别的','force_research':True}).json()['id']
        graph=Mock()
        self.assertTrue(process_next(self.application,self.answer_provider(),graph,None))
        graph.invoke.assert_not_called()
        self.assertEqual(len(self.model_calls),1)
        self.assertEqual(self.client.get('/api/runs/'+child).json()['usage']['searches'],0)

    def test_model_intent_precedes_research_and_search(self):
        root=self.create();provider=make_provider(self.application.settings);order=[]
        original_ask,original_search=provider.ask,provider.search
        def ask(purpose,*args,**kwargs):order.append(purpose);return original_ask(purpose,*args,**kwargs)
        def search(*args,**kwargs):order.append('search');return original_search(*args,**kwargs)
        provider.ask=ask;provider.search=search
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            self.assertTrue(process_next(self.application,*runtime))
        self.assertEqual(order[0],'follow_up')
        self.assertLess(order.index('follow_up'),order.index('search'))
        self.assertTrue(self.client.get('/api/runs/'+root).json()['report'])

    def test_source_request_cannot_be_answered_as_uncited_explanation(self):
        root=self.create();provider=make_provider(self.application.settings);base=provider.ask
        def ask(purpose,instruction,data,schema,max_output):
            if purpose=='follow_up':
                from deep_research.adapters.providers import ModelReply
                return ModelReply({'action':'answer','answer_kind':'explanation','requires_sources':True,
                                   'answer':'模型自行解释，没有来源','citation_ids':[]},(20,10))
            return base(purpose,instruction,data,schema,max_output)
        provider.ask=ask
        with patch('deep_research.worker.provider_for',return_value=provider),worker_runtime(self.application) as runtime:
            self.assertTrue(process_next(self.application,*runtime))
        data=self.client.get('/api/runs/'+root).json()
        self.assertIsNone(data['assistant_answer']);self.assertIsNotNone(data['report'])
        self.assertGreater(data['usage']['searches'],0)

    def test_general_explanation_without_source_requirement_stays_direct(self):
        from deep_research.adapters.providers import ModelReply
        root=self.create()
        record=self.application.runs.get(UUID(root),self.application.settings.workspace_owner)
        self.application.runs.change(record.run.id,record.run.owner_id,
            lambda r:setattr(r,'run',replace(r.run,user_question='简单解释线程是什么，不需要查资料')))
        provider=Mock()
        provider.ask.return_value=ModelReply({'action':'answer','answer_kind':'explanation','requires_sources':False,
                                            'answer':'线程是进程内的一条执行流。'},(20,10))
        graph=Mock()
        self.assertTrue(process_next(self.application,provider,graph,None))
        graph.invoke.assert_not_called()
