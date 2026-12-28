"""Allocation contracts, concurrent call sharing and grounded finding reuse."""
from concurrent.futures import Future, ThreadPoolExecutor
import os
from unittest import skipUnless
from dataclasses import replace as new_context
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

import test_provider_responses as execution
import test_mechanisms as mechanisms
import test_research_control as controls
from online_fixtures import make_provider
from deep_research.adapters.providers import ModelReply, ProviderError
from deep_research.domain.run import ResearchBrief
from deep_research.domain.task import TaskAttempt, EvidenceRequirement
from deep_research.graph.nodes.plan_research import plan_research, ProposedTask, normalize_proposals
from deep_research.graph.nodes.research.nodes.extract_evidence import extract_evidence
from deep_research.graph.nodes.research.nodes.plan_query import plan_query
from deep_research.graph.nodes.verify_evidence import _review_task
from deep_research.persistence.records import ResearchNotes, SearchHit
from deep_research.persistence.runs import now, replace
from deep_research.services.execution import StopResearch
from deep_research.services.plans import stop_task
from deep_research.services.retrieval import SharedRetrieval


class AllocationTests(TestCase):
    setUp = execution.ExecutionTests.setUp

    def test_duplicate_goals_merge_and_dependencies_follow_owner(self):
        tasks=[ProposedTask(question='研究增强方法',query='augmentation',covers=[0]),
               ProposedTask(question='研究增强方法',query='domain augmentation',covers=[1],min_sources=2),
               ProposedTask(question='比较汇总',query='comparison',depends_on=[1],covers=[2])]
        normalized,seeds,merged=normalize_proposals(tasks)
        self.assertEqual(merged,1);self.assertEqual(normalized[0].covers,[0,1])
        self.assertEqual(normalized[1].depends_on,[0]);self.assertEqual(len(seeds[0]),2)
        self.assertEqual(normalized[0].min_sources,2)

    def test_different_boundaries_are_not_silently_merged(self):
        tasks=[ProposedTask(question='研究方法',query='augmentation',responsibility='数据增强',exclusions=['聚合']),
               ProposedTask(question='研究方法',query='aggregation',responsibility='聚合策略',exclusions=['增强'])]
        self.assertEqual(len(normalize_proposals(tasks)[0]),2)

    def test_merge_cannot_introduce_a_dependency_cycle(self):
        tasks=[ProposedTask(question='A',query='a'),ProposedTask(question='B',query='b',depends_on=[0]),
               ProposedTask(question='A',query='another a',depends_on=[1])]
        with self.assertRaises(ProviderError):normalize_proposals(tasks)

    def test_contract_and_basis_are_durable_without_extra_classifier_call(self):
        self.ctx.change(lambda r:setattr(r,'run',replace(r.run,brief=ResearchBrief(question='模型压缩',required_questions=('技术路线',)))))
        provider=Mock();provider.ask.return_value=ModelReply({'allocation_basis':'按主要技术路线划分，作用环节作为标签',
            'tasks':[{'question':'增强策略','query':'augmentation','covers':[0],
                      'responsibility':'比较数据增强的机制与依据','exclusions':['仅改变聚合参数的方案'],
                      'deliverable':'路线比较与原文证据'}]},(20,10))
        self.ctx.provider=provider;plan_research({},SimpleNamespace(context=self.ctx));record=self.ctx.read()
        self.assertEqual(provider.ask.call_count,1)
        task=next(iter(record.tasks.values()))
        self.assertEqual(task.exclusions,('仅改变聚合参数的方案',));self.assertIn('技术路线',record.plans[-1].allocation_basis)
        self.assertEqual(record.plans[-1].task_snapshots[0].responsibility,task.responsibility)


class SharedRetrievalTests(TestCase):
    setUp=execution.ExecutionTests.setUp
    populate=mechanisms.EvidenceTests.populate

    def tasks(self,count=3):
        parent,aid,_,_=self.populate(0);attempts=[aid]
        def add(record):
            for index in range(count-1):
                task=replace(record.tasks[parent],id=uuid4(),question=f'Independent topic {index}')
                attempt=uuid4();record.tasks[task.id]=task
                record.attempts[attempt]=TaskAttempt(id=attempt,task_id=task.id,number=1,status='running',started_at=now())
                record.notebooks[attempt]=ResearchNotes();attempts.append(attempt)
        self.ctx.change(add);return attempts

    def test_identical_concurrent_search_uses_one_request_and_independent_results(self):
        attempts=self.tasks();entered=Event();release=Event()
        def search(query):entered.set();release.wait(3);return [SearchHit(url='https://example.org/paper',title='Paper',text='Original body')]
        provider=Mock();provider.search.side_effect=search;self.ctx.provider=provider
        with ThreadPoolExecutor(max_workers=3) as pool:
            first=pool.submit(self.ctx.search,attempts[0],'SAME query!');self.assertTrue(entered.wait(2))
            rest=[pool.submit(self.ctx.search,aid,'same query') for aid in attempts[1:]]
            release.set();results=[first.result(4),*[item.result(4) for item in rest]]
        self.assertEqual(provider.search.call_count,1);self.assertEqual(self.ctx.read().charged_searches,1)
        results[0][0].title='Changed';self.assertEqual(results[1][0].title,'Paper')
        self.assertEqual(self.ctx.read().retrieval_reuses,2)

    def test_empty_result_survives_worker_context_recreation(self):
        attempt=self.tasks(1)[0];self.ctx.provider=Mock();self.ctx.provider.search.return_value=[]
        self.assertEqual(self.ctx.search(attempt,'no results'),[])
        restarted=new_context(self.ctx)
        self.assertEqual(restarted.search(attempt,'NO results!'),[])
        self.assertEqual(self.ctx.provider.search.call_count,1)

    def test_overlapping_body_batches_fetch_each_url_once(self):
        attempts=self.tasks(2);entered=Event();release=Event()
        urls=['https://example.org/'+value for value in ['a','b','c']]
        hits=[SearchHit(url=url,title=url) for url in urls]
        def extract(items):
            if items[0].url==urls[0]:entered.set();release.wait(3)
            return [hit.model_copy(update={'text':'Body for '+hit.url}) for hit in items]
        provider=Mock();provider.extract.side_effect=extract;self.ctx.provider=provider
        with ThreadPoolExecutor(max_workers=2) as pool:
            first=pool.submit(self.ctx.extract,attempts[0],hits[:2]);self.assertTrue(entered.wait(2))
            second=pool.submit(self.ctx.extract,attempts[1],hits[1:]);release.set()
            self.assertEqual(len(first.result(4)),2);self.assertEqual(len(second.result(4)),2)
        requested=[hit.url for call in provider.extract.call_args_list for hit in call.args[0]]
        self.assertEqual(sorted(requested),urls)
        self.assertEqual(self.ctx.read().charged_searches,provider.extract.call_count)

    def test_provider_failure_is_shared_without_duplicate_retries(self):
        attempts=self.tasks(2);entered=Event();release=Event()
        def failure(query):entered.set();release.wait(3);raise ProviderError('unavailable',retryable=False,usage=(0,0))
        provider=Mock();provider.search.side_effect=failure;self.ctx.provider=provider
        with ThreadPoolExecutor(max_workers=2) as pool:
            first=pool.submit(self.ctx.search,attempts[0],'same');self.assertTrue(entered.wait(2))
            second=pool.submit(self.ctx.search,attempts[1],'same');release.set()
            for future in [first,second]:
                with self.assertRaises(ProviderError):future.result(4)
        self.assertEqual(provider.search.call_count,1)

    def test_stopped_producer_does_not_poison_an_active_task(self):
        attempts=self.tasks(2);entered=Event();release=Event();owner=self.ctx.read().attempts[attempts[0]].task_id
        def search(query):
            if not entered.is_set():
                entered.set();release.wait(3);self.ctx.change(lambda r:stop_task(r,owner,'stop'))
                raise StopResearch('producer stopped')
            return []
        self.ctx.provider=Mock();self.ctx.provider.search.side_effect=search
        with ThreadPoolExecutor(max_workers=2) as pool:
            first=pool.submit(self.ctx.search,attempts[0],'same');self.assertTrue(entered.wait(2))
            second=pool.submit(self.ctx.search,attempts[1],'same');release.set()
            with self.assertRaises(StopResearch):first.result(4)
            self.assertEqual(second.result(4),[])
        self.assertEqual(self.ctx.provider.search.call_count,2)

    def test_redirected_body_is_preserved_and_cached(self):
        attempt=self.tasks(1)[0];self.ctx.provider=Mock()
        redirected=SearchHit(url='https://example.org/final',title='Redirected paper',text='The complete paper text')
        self.ctx.provider.extract.return_value=[redirected]
        requested=SearchHit(url='https://example.org/old',title='Paper')
        self.assertEqual(self.ctx.extract(attempt,[requested])[0].url,redirected.url)
        self.assertEqual(self.ctx.extract(attempt,[requested])[0].text,redirected.text)
        self.assertEqual(self.ctx.provider.extract.call_count,1)

    def test_persisted_body_is_reused_after_context_recreation(self):
        parent,attempt,sid,findings=self.populate(1);source=self.ctx.read().snapshots[sid]
        self.ctx.provider=Mock()
        result=new_context(self.ctx).extract(attempt,[SearchHit(url=str(source.url),title=source.title)])
        self.assertEqual(result[0].text,self.ctx.read().texts[sid]);self.ctx.provider.extract.assert_not_called()

    def test_waiting_for_shared_result_does_not_write_run_state(self):
        attempt=self.tasks(1)[0];future=Future();future.set_result([])
        with patch.object(self.ctx,'check_wait',wraps=self.ctx.check_wait) as check, patch.object(self.ctx,'admit') as admit:
            self.assertEqual(SharedRetrieval.wait(self.ctx,attempt,future),[])
        check.assert_called_once();admit.assert_not_called()


class SharedFindingTests(TestCase):
    setUp=execution.ExecutionTests.setUp
    populate=mechanisms.EvidenceTests.populate

    def prepare(self):
        task,aid,sid,findings=self.populate(1);other=uuid4();attempt=uuid4()
        def add(record):
            record.tasks[other]=replace(record.tasks[task],id=other,question='相关实验结果')
            record.attempts[attempt]=TaskAttempt(id=attempt,task_id=other,number=1,status='running',started_at=now())
            record.notebooks[attempt]=ResearchNotes(snapshot_ids=[sid])
        self.ctx.change(add)
        return task,aid,other,attempt,findings[0]

    def reuse(self,attempt,finding,**overrides):
        provider=Mock();provider.ask.return_value=ModelReply({'findings':[], 'reused_findings':[{
            'finding_id':str(finding.id),'requirement_key':'results',**overrides}]},(20,10));self.ctx.provider=provider
        task=self.ctx.read().attempts[attempt].task_id
        extract_evidence({'task_id':str(task),'attempt_id':str(attempt)},SimpleNamespace(context=self.ctx))

    def test_reuse_preserves_original_evidence_and_does_not_duplicate_verification(self):
        task,aid,other,attempt,finding=self.prepare();self.reuse(attempt,finding)
        record=self.ctx.read();shared=record.notebooks[attempt].findings[0]
        self.assertEqual(shared.evidence_ids,finding.evidence_ids);self.assertEqual(record.finding_reuses,1)
        provider=make_provider(self.application.settings);self.addCleanup(provider.close);self.ctx.provider=provider
        _review_task(self.ctx,task);_review_task(self.ctx,other)
        record=self.ctx.read();self.assertEqual(len(record.claims),1)
        self.assertEqual(len(next(iter(record.claims.values())).finding_ids),2)
        self.assertEqual(len([c for c in record.model_calls if c.purpose=='verify']),1)

    def test_unknown_shared_id_is_rejected(self):
        task,aid,other,attempt,finding=self.prepare();self.reuse(attempt,finding,finding_id=str(uuid4()))
        self.assertFalse(self.ctx.read().notebooks[attempt].findings)

    def test_corrupted_quote_cannot_be_shared(self):
        task,aid,other,attempt,finding=self.prepare()
        self.ctx.change(lambda r:r.texts.update({next(iter(r.snapshots)):'Different text'}))
        self.reuse(attempt,finding);self.assertFalse(self.ctx.read().notebooks[attempt].findings)

    def test_reverification_does_not_erase_other_finding_links(self):
        task,aid,other,attempt,finding=self.prepare();self.reuse(attempt,finding)
        provider=make_provider(self.application.settings);self.addCleanup(provider.close);self.ctx.provider=provider
        _review_task(self.ctx,task);_review_task(self.ctx,other)
        shared=self.ctx.read().notebooks[attempt].findings[0]
        self.ctx.change(lambda r:setattr(r.notebooks[aid],'findings',[replace(finding,text='A refined experiment claim')]))
        _review_task(self.ctx,task)
        self.assertTrue(any(shared.id in claim.finding_ids for claim in self.ctx.read().claims.values()))

    def test_changed_scope_requires_its_own_review(self):
        task,aid,other,attempt,finding=self.prepare();self.reuse(attempt,finding)
        self.ctx.change(lambda r:r.tasks.update({other:replace(r.tasks[other],scope={'regions':['US']})}))
        provider=make_provider(self.application.settings);self.addCleanup(provider.close);self.ctx.provider=provider
        _review_task(self.ctx,task);_review_task(self.ctx,other)
        self.assertEqual(len([c for c in self.ctx.read().model_calls if c.purpose=='verify']),2)


class ContractAPITests(TestCase):
    setUp=controls.PlanReviewTests.setUp
    process=controls.PlanReviewTests.process
    create=controls.PlanReviewTests.create
    data=controls.PlanReviewTests.data
    body=controls.PlanReviewTests.body

    def test_contract_edit_is_versioned_and_reaches_query_execution(self):
        root=self.create();self.process();data=self.data(root);body=self.body(data)
        body['allocation_basis']='按技术路线划分，其他维度记录为标签'
        body['tasks'][0].update(responsibility='只研究数据增强',exclusions=['仅研究聚合权重'],deliverable='增强机制与实验依据')
        response=self.client.put('/api/runs/'+root+'/plan',json=body)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['task_snapshots'][0]['exclusions'],['仅研究聚合权重'])
        history=self.client.get('/api/runs/'+root+'/plans').json()
        self.assertNotEqual(history[0]['task_snapshots'][0]['responsibility'],history[1]['task_snapshots'][0]['responsibility'])
        self.assertEqual(history[-1]['allocation_basis'],body['allocation_basis'])
        self.assertEqual(self.client.post('/api/runs/'+root+'/plan/approve',json={'version':2}).status_code,202)
        self.process();self.assertTrue(self.data(root)['report'])

    def test_invalid_exclusion_is_rejected_in_request_validation(self):
        root=self.create();self.process();body=self.body(self.data(root));body['tasks'][0]['exclusions']=['x'*301]
        self.assertEqual(self.client.put('/api/runs/'+root+'/plan',json=body).status_code,422)


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL test URL not configured')
class PostgresContractAPITests(ContractAPITests):
    setUp=controls.PostgresReviewTests.setUp


def setup_postgres_execution(case):
    from deep_research.domain.run import ResearchRun
    from deep_research.services.execution import Execution
    controls.PostgresReviewTests.setUp(case)
    owner=case.application.settings.workspace_owner;moment=now()
    run=ResearchRun(id=uuid4(),owner_id=owner,user_question='allocation test',budget=case.application.settings.default_budget,
                    status='queued',created_at=moment,updated_at=moment)
    case.application.runs.create(run)
    record,lease=case.application.runs.claim(owner)
    case.ctx=Execution(case.application.settings,case.application.runs,case.application.memory,Mock(),None,owner,run.id,lease)


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL test URL not configured')
class PostgresSharedRetrievalTests(SharedRetrievalTests):
    def setUp(self):setup_postgres_execution(self)


@skipUnless(os.getenv('TEST_POSTGRES_URL'),'real PostgreSQL test URL not configured')
class PostgresSharedFindingTests(SharedFindingTests):
    def setUp(self):setup_postgres_execution(self)
