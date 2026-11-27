"""Fault injection and quality scenarios; no requests leave MockTransport."""
import json
import time
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import httpx
import test_conversations as conversations
import test_provider_responses as execution
from online_fixtures import make_provider
from deep_research.adapters.providers import LiveProvider, ModelReply, ProviderError
from deep_research.domain.evidence import Claim, ClaimEvidence, Evidence, SourceSnapshot
from deep_research.domain.memory import EvidenceMemory
from deep_research.domain.run import ResearchBrief, RunStatus, ResearchRun
from deep_research.domain.plan import PlanVersion
from deep_research.persistence.records import ModelCall
from deep_research.domain.task import EvidenceRequirement, Finding, ResearchTask, TaskAttempt, TaskBudget
from deep_research.graph.nodes.verify_evidence import _review_task
from deep_research.graph.nodes.research.nodes.extract_evidence import extract_evidence
from deep_research.graph.nodes.research.nodes.search_sources import search_sources
from deep_research.graph.nodes.replan_research import replan_research
from deep_research.graph.nodes.write_report import _synthesize
from deep_research.persistence.records import ArchivedEvidence, ResearchNotes
from deep_research.persistence.runs import InvalidTransition, now, replace
from deep_research.services.conversations import handle_follow_up
from deep_research.services.evidence import gaps_for
from deep_research.services.execution import Execution, StopResearch
from deep_research.services.sources import document_identity, publication_date, select_passages
from deep_research.services.usage import usage_summary
from deep_research.worker import worker_runtime
from deep_research.bootstrap import assemble
from deep_research.settings import Settings
from deep_research.persistence.conversations import ConversationRepository


class UsageTests(TestCase):
    setUp = execution.ExecutionTests.setUp
    call_with_responses = execution.ExecutionTests.call_with_responses

    def test_schema_error_is_corrected_and_both_receipts_recorded(self):
        answer = self.call_with_responses([execution.response('{"question":[]}'), execution.response()])
        self.assertEqual(answer.question, 'test')
        self.assertEqual(self.calls, 2)
        record = self.ctx.read()
        self.assertEqual(record.charged_tokens, 60)
        self.assertEqual([c.status for c in record.model_calls], ['invalid', 'succeeded'])
        self.assertEqual(usage_summary(record)['confirmed_tokens'], 60)

    def test_rejected_http_request_releases_reservation(self):
        provider = LiveProvider(self.application.settings, transport=httpx.MockTransport(lambda r: httpx.Response(402)))
        self.addCleanup(provider.close)
        self.ctx.provider = provider
        with self.assertRaises(ProviderError):
            self.ctx.ask('brief', 'Return JSON', {}, execution.ParsedRequest)
        record = self.ctx.read()
        self.assertEqual(record.charged_tokens, 0)
        self.assertEqual(record.active_reserved_tokens, 0)
        self.assertEqual(record.unknown_tokens, 0)
        self.assertEqual(record.model_calls[0].status, 'failed')

    def test_unknown_receipt_is_not_displayed_as_confirmed_tokens(self):
        self.call_with_responses([execution.response(usage=False)])
        usage = usage_summary(self.ctx.read())
        self.assertEqual(usage['tokens'], 0)
        self.assertGreater(usage['unknown_tokens'], 16000)
        self.assertEqual(usage['reserved_tokens'], 0)
        self.assertGreater(usage['budget_tokens'], 16000)

    def test_settlement_is_idempotent(self):
        self.call_with_responses([execution.response()])
        call = self.ctx.read().model_calls[0]
        self.ctx.settle(None, call.reserved_tokens, (20, 10), call_id=call.id)
        self.assertEqual(self.ctx.read().charged_tokens, 30)

    def test_retry_after_and_rejected_retry_are_observable(self):
        requests = [];sent=[]
        def handler(request):
            requests.append(request)
            sent.append(time.monotonic())
            return httpx.Response(429, headers={'Retry-After': '2'}) if len(requests) == 1 else httpx.Response(200, json=execution.response())
        provider = LiveProvider(self.application.settings, transport=httpx.MockTransport(handler))
        self.addCleanup(provider.close); self.ctx.provider = provider
        self.ctx.ask('brief', 'Return JSON', {}, execution.ParsedRequest)
        self.assertGreaterEqual(sent[1]-sent[0],1.9)
        self.assertEqual(self.ctx.read().charged_tokens, 30)
        self.assertEqual(usage_summary(self.ctx.read())['stages']['brief']['failures'], 1)

    def test_cancel_during_retry_does_not_send_second_request(self):
        def handler(request):
            self.ctx.change(lambda r: setattr(r, 'cancel_requested', True))
            return httpx.Response(429)
        provider = LiveProvider(self.application.settings, transport=httpx.MockTransport(handler))
        self.addCleanup(provider.close); self.ctx.provider = provider
        with self.assertRaises(StopResearch):
            self.ctx.ask('brief', 'Return JSON', {}, execution.ParsedRequest)
        self.assertEqual(len(self.ctx.read().model_calls), 1)

    def test_abandoned_call_is_recovered_as_unknown_once(self):
        call = ModelCall(id=uuid4(), purpose='brief', model='test', started_at=now(), reserved_tokens=500)
        self.ctx.admit(None, tokens=500, call=call)
        self.ctx.recover_unfinished_calls(); self.ctx.recover_unfinished_calls()
        record = self.ctx.read()
        self.assertEqual(record.active_reserved_tokens, 0)
        self.assertEqual(record.unknown_tokens, 500)
        self.assertEqual(record.charged_tokens, 500)

    def test_authentication_circuit_stops_further_calls_in_same_run(self):
        transport = Mock(side_effect=lambda request: httpx.Response(401))
        provider = LiveProvider(self.application.settings, transport=httpx.MockTransport(transport))
        self.addCleanup(provider.close); self.ctx.provider = provider
        for purpose in ('brief', 'plan', 'verify'):
            with self.assertRaises(ProviderError):
                self.ctx.ask(purpose, 'Return JSON', {}, execution.ParsedRequest)
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(len(self.ctx.read().model_calls), 1)


class EvidenceTests(TestCase):
    setUp = execution.ExecutionTests.setUp

    def populate(self, count=13):
        task_id, aid, sid = uuid4(), uuid4(), uuid4()
        quotes = [f'Experiment {index} measured a reproducible improvement.' for index in range(count)]
        text = '\n'.join(quotes)
        findings = []
        def populate(record):
            record.run = replace(record.run, brief=ResearchBrief(question='实验结果', required_questions=('结果',)))
            record.tasks[task_id] = ResearchTask(id=task_id, run_id=record.run.id, question='实验结果', scope={},
                budget=TaskBudget(max_search_calls=8, max_elapsed_seconds=250, max_retrieval_rounds=3),
                requirements=(EvidenceRequirement(key='results', description='实验结果'),), completion_condition='result')
            record.attempts[aid] = TaskAttempt(id=aid, task_id=task_id, number=1, status='running', started_at=now())
            record.snapshots[sid] = SourceSnapshot(id=sid, url='https://arxiv.org/abs/2601.00001', title='A research paper',
                retrieved_at=now(), text_ref='test', text_sha256=sha256(text.encode()).hexdigest(), document_id='arxiv:2601.00001')
            record.texts[sid] = text
            for quote in quotes:
                offset = text.index(quote); eid = uuid4()
                record.evidence[eid] = Evidence(id=eid, snapshot_id=sid, quote=quote, start_offset=offset, end_offset=offset + len(quote))
                findings.append(Finding(id=uuid4(), requirement_key='results', text=quote, evidence_ids=(eid,)))
            record.notebooks[aid] = ResearchNotes(findings=findings, snapshot_ids=[sid])
        self.ctx.change(populate)
        return task_id, aid, sid, findings

    def test_reviews_all_batches_and_skips_unchanged_findings(self):
        task_id, aid, sid, findings = self.populate()
        self.ctx.provider = make_provider(self.application.settings); self.addCleanup(self.ctx.provider.close)
        _review_task(self.ctx, task_id)
        record = self.ctx.read()
        self.assertEqual(len(record.claims), 13)
        self.assertEqual(len(record.model_calls), 2)
        _review_task(self.ctx, task_id)
        self.assertEqual(len(self.ctx.read().model_calls), 2)

    def test_failed_review_retains_previously_verified_claims(self):
        task_id, aid, sid, findings = self.populate(1)
        self.ctx.provider = make_provider(self.application.settings); self.addCleanup(self.ctx.provider.close)
        _review_task(self.ctx, task_id)
        old_ids = set(self.ctx.read().claims)
        def add(record):
            record.notebooks[aid].findings.append(replace(findings[0], id=uuid4(), text='Additional conclusion'))
        self.ctx.change(add)
        self.ctx.provider = Mock(); self.ctx.provider.ask.side_effect = ProviderError('HTTP 402', usage=(0, 0))
        _review_task(self.ctx, task_id)
        self.assertEqual(set(self.ctx.read().claims), old_ids)
        self.assertIn('402', self.ctx.read().issue)

    def test_long_body_tail_is_read_and_quote_preserves_real_offset(self):
        task_id, aid, sid, findings = self.populate(0)
        quote = 'Quantum calibration produced reproducible experimental results.'
        text = 'Navigation menu and unrelated introduction. ' * 200 + '\n## Experiments\n' + quote
        def body(record):
            record.texts[sid] = text
            record.tasks[task_id] = replace(record.tasks[task_id], question='Quantum calibration experimental results')
        self.ctx.change(body)
        class Extractor:
            def ask(inner, purpose, instruction, data, schema, max_output):
                self.assertIn(quote, data['sources'][0]['text'])
                return ModelReply({'findings': [{'source_id': str(sid), 'requirement_key': 'results', 'text': quote, 'quote': quote}]}, (20, 10))
        self.ctx.provider = Extractor()
        extract_evidence({'task_id': str(task_id), 'attempt_id': str(aid)}, SimpleNamespace(context=self.ctx))
        evidence = next(iter(self.ctx.read().evidence.values()))
        self.assertGreater(evidence.start_offset, 2600)
        self.assertEqual(text[evidence.start_offset:evidence.end_offset], quote)

    def test_independence_counts_documents_not_websites(self):
        task_id, aid, sid, findings = self.populate(2)
        def two_documents(record):
            record.tasks[task_id] = replace(record.tasks[task_id], requirements=(EvidenceRequirement(key='results', description='results', min_independent_sources=2),))
            other = uuid4()
            record.snapshots[other] = replace(record.snapshots[sid], id=other, url='https://arxiv.org/abs/2601.00002', document_id='arxiv:2601.00002')
            evidence = record.evidence[findings[1].evidence_ids[0]]
            record.evidence[evidence.id] = replace(evidence, snapshot_id=other)
        self.ctx.change(two_documents)
        self.assertFalse(gaps_for(self.ctx.read(), task_id, verified=False))
        def mirror(record):
            evidence = record.evidence[findings[1].evidence_ids[0]]
            source = record.snapshots[evidence.snapshot_id]
            record.snapshots[source.id] = replace(source, url='https://mirror.example/paper', document_id='arxiv:2601.00001')
        self.ctx.change(mirror)
        self.assertEqual(len(gaps_for(self.ctx.read(), task_id, verified=False)), 1)

    def test_unsupported_synthesis_is_not_published_as_supported(self):
        task_id, aid, sid, findings = self.populate(2)
        base = make_provider(self.application.settings); self.addCleanup(base.close)
        self.ctx.provider = base; _review_task(self.ctx, task_id)
        claims = list(self.ctx.read().claims)
        class AdversarialWriter:
            def ask(inner, purpose, instruction, data, schema, max_output):
                payload = {'points': [{'text': 'The method cures all diseases.', 'claim_ids': list(map(str, claims)), 'note': 'unsupported extrapolation'}]} if purpose == 'synthesize' else {'supported': False, 'reason': 'No medical evidence.'}
                return ModelReply(payload, (20, 10))
        self.ctx.provider = AdversarialWriter(); _synthesize(self.ctx)
        self.assertFalse(self.ctx.read().generated_analysis_ids)
        self.assertEqual(len(self.ctx.read().claims), 2)

    def test_cached_query_reuses_snapshots_without_search_call(self):
        task_id, aid, sid, findings = self.populate(1)
        self.ctx.change(lambda r: r.search_cache.update({'same query': [sid]}))
        self.ctx.provider = Mock()
        search_sources({'task_id': str(task_id), 'attempt_id': str(aid), 'query': 'SAME   Query!', 'round': 1}, SimpleNamespace(context=self.ctx))
        self.ctx.provider.search.assert_not_called()
        self.assertEqual(self.ctx.read().charged_searches, 0)
        self.assertEqual(len(self.ctx.read().notebooks[aid].hits), 1)

    def test_read_more_replan_uses_saved_body_without_searching(self):
        task_id, aid, sid, findings = self.populate(1)
        def prepare(record):
            record.plans = [PlanVersion(id=uuid4(), run_id=record.run.id, version=1, task_ids=(task_id,), reason='test', created_at=now())]
            from deep_research.graph.nodes.verify_evidence import _signature
            # Review completed with insufficient support; replanning may now seek more text.
            record.reviewed_findings[findings[0].id]=_signature(findings[0])
        self.ctx.change(prepare)
        provider = Mock()
        provider.ask.return_value = ModelReply({'query': 'experimental results', 'strategy': 'read_more', 'reason': 'Read retained experimental section'}, (20, 10))
        self.ctx.provider = provider
        result = replan_research({}, SimpleNamespace(context=self.ctx))
        self.assertEqual(result['action'], 'resume')
        self.assertEqual(self.ctx.read().follow_up_strategies[task_id], 'read_more')
        search_sources({'task_id': str(task_id), 'attempt_id': str(aid), 'query': 'experimental results', 'round': 1}, SimpleNamespace(context=self.ctx))
        provider.search.assert_not_called()

    def test_consecutive_no_progress_stops_automatic_replans(self):
        task_id, aid, sid, findings = self.populate(0)
        def prepare(record):
            record.plans = [PlanVersion(id=uuid4(), run_id=record.run.id, version=1, task_ids=(task_id,), reason='test', created_at=now())]
            record.no_progress_counts[task_id] = 2
        self.ctx.change(prepare)
        self.ctx.provider = Mock()
        result = replan_research({}, SimpleNamespace(context=self.ctx))
        self.assertEqual(result['action'], 'report')
        self.ctx.provider.ask.assert_not_called()


class ConversationMechanismTests(TestCase):
    setUp = conversations.ConversationTests.setUp
    create = conversations.ConversationTests.create
    process = conversations.ConversationTests.process

    def test_resume_conflicts_with_pending_followup(self):
        root = self.create(); self.process()
        owner = self.application.settings.workspace_owner
        self.application.runs.change(UUID(root), owner, lambda r: setattr(r, 'run', replace(r.run, status=RunStatus.PARTIAL)))
        self.repo.add_turn(UUID(root), owner, 'new turn')
        response = self.client.post('/api/runs/' + root + '/resume', json={})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.application.runs.get(UUID(root), owner).run.status, RunStatus.PARTIAL)

    def test_resume_at_search_cap_requires_explicit_extra_budget(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        def exhaust(record):
            record.run = replace(record.run, status=RunStatus.PARTIAL)
            record.charged_searches = record.run.budget.max_search_calls
        self.application.runs.change(UUID(root), owner, exhaust)
        self.assertEqual(self.client.post('/api/runs/' + root + '/resume', json={}).status_code, 409)
        self.assertEqual(self.client.post('/api/runs/' + root + '/resume', json={'additional_search_calls': 10}).status_code, 202)
        record = self.application.runs.get(UUID(root), owner)
        self.assertEqual(record.run.budget.max_search_calls - record.charged_searches, 10)

    def test_delete_hides_archived_memory_and_restore_recalls_it(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        self.assertEqual(len(self.application.memory.search(owner, 'benchmark', None)), 1)
        self.client.delete('/api/conversations/' + root)
        self.assertEqual(self.application.memory.search(owner, 'benchmark', None), [])
        self.client.post('/api/conversations/' + root + '/restore')
        self.assertEqual(len(self.application.memory.search(owner, 'benchmark', None)), 1)

    def test_forget_memory_stays_forgotten_after_restore_and_late_archive(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        archived = self.application.memory.search(owner, 'benchmark', None)[0]
        self.assertEqual(self.client.delete('/api/conversations/' + root + '/memory').status_code, 204)
        self.client.delete('/api/conversations/' + root)
        self.client.post('/api/conversations/' + root + '/restore')
        self.application.memory.archive(archived, None)
        self.assertFalse(self.application.memory.search(owner, 'benchmark', None))
        self.assertFalse(self.repo.context(UUID(root), owner)['memory_enabled'])

    def test_memory_matches_after_500_unrelated_records(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        archived = self.application.memory.search(owner, 'benchmark', None)[0]
        with self.application.database.transaction(write=True) as tx:
            for index in range(501):
                item = archived.model_copy(deep=True)
                item.memory = replace(item.memory, evidence_id=UUID(int=index + 1))
                tx.run('INSERT INTO research_memory(owner_id,evidence_id,document,payload) VALUES(?,?,?,?)',
                       (f'live:{owner}', str(UUID(int=index + 1)), 'needle' if index == 500 else 'unrelated', item.model_dump_json()))
        self.assertEqual(len(self.application.memory.search(owner, 'needle', None)), 1)

    def test_history_paginates_beyond_50_conversations(self):
        owner = self.application.settings.workspace_owner
        for index in range(51):
            moment = now()
            self.application.runs.create(ResearchRun(id=uuid4(), owner_id=owner, user_question=f'History {index}',
                budget=self.application.settings.default_budget, status=RunStatus.COMPLETED, created_at=moment, updated_at=moment))
        first = self.client.get('/api/conversations?limit=50').json()
        rest = self.client.get('/api/conversations?offset=50&limit=50').json()
        self.assertEqual(len(first), 50); self.assertEqual(len(rest), 1)
        self.assertEqual(len({r['id'] for r in first + rest}), 51)

    def test_worker_readiness_tracks_runtime_lifetime(self):
        self.assertFalse(self.client.get('/health').json()['worker']['ready'])
        with patch('deep_research.worker.provider_for', return_value=make_provider(self.application.settings)), worker_runtime(self.application):
            self.assertTrue(self.client.get('/health').json()['worker']['ready'])
        self.assertFalse(self.client.get('/health').json()['worker']['ready'])

    def test_concurrent_resume_and_new_message_only_one_succeeds(self):
        from concurrent.futures import ThreadPoolExecutor
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        self.application.runs.change(UUID(root), owner, lambda r: setattr(r, 'run', replace(r.run, status=RunStatus.PARTIAL)))
        def resume():
            try:
                self.application.runs.change(UUID(root), owner,
                    lambda r: setattr(r, 'run', replace(r.run, status=RunStatus.QUEUED)), exclusive_conversation=True)
                return 'accepted'
            except InvalidTransition:
                return 'busy'
        def append():
            try:
                self.repo.add_turn(UUID(root), owner, 'concurrent question')
                return 'accepted'
            except InvalidTransition:
                return 'busy'
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = [future.result() for future in (executor.submit(resume), executor.submit(append))]
        self.assertEqual(sorted(results), ['accepted', 'busy'])

    def test_unsupported_evidence_answer_transfers_to_research(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        last = self.repo.add_turn(UUID(root), owner, '这个实验是否能治愈所有疾病')
        record, lease = self.application.runs.claim(owner)
        class Unsupported:
            def ask(inner, purpose, instruction, data, schema, max_output):
                payload = {'action': 'answer', 'answer_kind': 'evidence', 'answer': '能治愈所有疾病。',
                           'citation_ids': [data['evidence'][0]['id']]} if purpose == 'follow_up' else {'supported': False, 'reason': 'No medical evidence.'}
                return ModelReply(payload, (20, 10))
        ctx = Execution(self.application.settings, self.application.runs, self.application.memory, Unsupported(), None, owner, last.run.id, lease)
        self.assertFalse(handle_follow_up(ctx))
        record = self.application.runs.get(last.run.id, owner)
        self.assertEqual(record.follow_up_route, 'research')
        self.assertIsNone(record.assistant_answer)

    def test_old_relevant_turn_and_constraints_survive_context_window(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        old = self.repo.add_turn(UUID(root), owner, '量子校准特殊约束')
        self.application.runs.change(old.run.id, owner, lambda r: (setattr(r, 'assistant_answer', 'Only the quantum calibration experiment.'), setattr(r, 'run', replace(r.run, status=RunStatus.COMPLETED))))
        self.repo.save_context(UUID(root), owner, '已研究量子校准', ['用中文回答', '只看原始来源'])
        for index in range(7):
            turn = self.repo.add_turn(UUID(root), owner, f'Unrelated topic {index}')
            self.application.runs.change(turn.run.id, owner, lambda r: setattr(r, 'run', replace(r.run, status=RunStatus.COMPLETED)))
        last = self.repo.add_turn(UUID(root), owner, '量子校准有哪些约束')
        record, lease = self.application.runs.claim(owner)
        captured = {}
        class Intent:
            def ask(inner, purpose, instruction, data, schema, max_output):
                captured.update(data)
                return ModelReply({'action': 'answer', 'answer_kind': 'chat', 'answer': '继续讨论。', 'conversation_summary': '新的研究摘要'}, (20, 10))
        ctx = Execution(self.application.settings, self.application.runs, self.application.memory, Intent(), None, owner, last.run.id, lease)
        handle_follow_up(ctx)
        self.assertIn('量子校准特殊约束', str(captured['context']['recent_turns']))
        self.assertEqual(captured['context']['user_constraints'], ['用中文回答', '只看原始来源'])
        self.assertEqual(self.repo.context(UUID(root), owner)['constraints'], ['用中文回答', '只看原始来源'])

    def test_legacy_migration_preserves_payload_and_recovers_memory_provenance(self):
        root = self.create(); self.process(); owner = self.application.settings.workspace_owner
        record = self.application.runs.get(UUID(root), owner)
        archived = self.application.memory.search(owner, 'benchmark', None)[0]
        payload = record.model_dump_json()
        migrations = Path(__file__).parents[1] / 'src/deep_research/persistence/migrations'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'research.sqlite'
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript((migrations / '001_initial.sql').read_text(encoding='utf-8-sig'))
                conn.executescript((migrations / '003_conversations.sql').read_text(encoding='utf-8-sig'))
                conn.execute('CREATE TABLE research_schema_versions(name TEXT PRIMARY KEY)')
                for version in ('001_initial.sql', '003_conversations.sql'):
                    conn.execute('INSERT INTO research_schema_versions VALUES(?)', (version,))
                conn.execute('INSERT INTO research_runs(id,owner_id,mode,status,changed_at,payload,conversation_id) VALUES(?,?,?,?,?,?,?)',
                             (root, str(owner), 'live', 'completed', now().isoformat(), payload, root))
                conn.execute('INSERT INTO research_memory(owner_id,evidence_id,document,payload) VALUES(?,?,?,?)',
                             (f'live:{owner}', str(archived.memory.evidence_id), 'benchmark', archived.model_dump_json()))
                conn.commit()
            migrated = assemble(Settings(_env_file=None, data_dir=Path(directory)))
            migrated.database.setup()
            with closing(sqlite3.connect(path)) as conn:
                self.assertEqual(conn.execute('SELECT payload FROM research_runs').fetchone()[0], payload)
                self.assertEqual(conn.execute('SELECT run_id,conversation_id FROM research_memory').fetchone(), (root, root))
            ConversationRepository(migrated.database).delete(UUID(root), owner)
            self.assertFalse(migrated.memory.search(owner, 'benchmark', None))


class SourceTests(TestCase):
    def test_document_versions_and_distinct_papers(self):
        self.assertEqual(document_identity('https://arxiv.org/pdf/2601.12345v3'), document_identity('https://arxiv.org/html/2601.12345v1'))
        self.assertNotEqual(document_identity('https://arxiv.org/abs/2601.12345'), document_identity('https://arxiv.org/abs/2601.12346'))
        self.assertEqual(document_identity('https://doi.org/10.1000/ABC'), 'doi:10.1000/abc')
        from deep_research.services.sources import normalized_query
        self.assertNotEqual(normalized_query('C++ research'), normalized_query('C# research'))

    def test_dates_have_labelled_fallback_without_using_arbitrary_dates(self):
        self.assertEqual(str(publication_date('Wed, 21 Jan 2026 12:00:00 GMT')), '2026-01-21')
        self.assertEqual(str(publication_date(None, 'Published on 2026-01-22')), '2026-01-22')
        self.assertIsNone(publication_date(None, 'Our experiment ran on 2026-01-22'))

    def test_passage_selection_explores_previously_unread_parts(self):
        text = ('unrelated boilerplate\n' * 300) + 'quantum calibration experimental results'
        first = select_passages(text, 'quantum calibration', set(), 's', limit=1)
        self.assertIn('quantum calibration', first[0].text)
        seen = {f's:{p.start}:{p.end}' for p in first}
        next_passage = select_passages(text, 'quantum calibration', seen, 's', limit=1)
        self.assertNotEqual(first[0].start, next_passage[0].start)
