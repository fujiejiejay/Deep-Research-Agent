"""Conversation grouping, sequential follow-ups, and recoverable deletion."""
from __future__ import annotations
import json
import time
from uuid import UUID, uuid4

from ..domain.run import ResearchRun, RunStatus
from .database import Database
from .records import RunRecord
from .runs import InvalidTransition, RunNotFound, RunRepository, now, replace, validate_mode
from .queue import admit
from .source_texts import attach

ACTIVE = {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.AWAITING_CLARIFICATION, RunStatus.AWAITING_PLAN}


class ConversationRepository:
    def __init__(self, database: Database):
        self.database = database

    def list(self, owner_id: UUID, *, deleted: bool = False, offset: int = 0, limit: int = 50) -> list[dict]:
        condition = 'IS NOT NULL' if deleted else 'IS NULL'
        with self.database.transaction() as tx:
            # 侧栏列表只需要问题文本，不读出或反序列化每个根运行的完整 payload。
            question = ("root.payload::jsonb -> 'run' ->> 'user_question'" if tx.postgres
                        else "json_extract(root.payload, '$.run.user_question')")
            rows = tx.run(
                'SELECT root.id, ' + question + ' AS user_question, MAX(turn.changed_at) AS activity, COUNT(turn.id) AS turns '
                'FROM research_runs root JOIN research_runs turn ON turn.conversation_id=root.id AND turn.owner_id=root.owner_id '
                "WHERE root.owner_id=? AND root.mode='live' AND root.id=root.conversation_id AND root.deleted_at " + condition +
                ' GROUP BY root.id, ' + question + ' ORDER BY activity DESC, root.id DESC LIMIT ? OFFSET ?', (str(owner_id), limit, offset)
            ).fetchall()
        return [{'id': row['id'], 'user_question': row['user_question'], 'updated_at': row['activity'],
                 'turn_count': row['turns'], 'deleted': deleted} for row in rows]

    def turns(self, conversation_id: UUID, owner_id: UUID, *, for_context=False) -> list[RunRecord]:
        with self.database.transaction() as tx:
            root = tx.run("SELECT id FROM research_runs WHERE id=? AND conversation_id=id AND owner_id=? AND mode='live' AND deleted_at IS NULL",
                          (str(conversation_id), str(owner_id))).fetchone()
            if root is None:
                raise RunNotFound
            projection = "payload"
            if for_context:
                # Exclude notebooks, planning, tool logs and model call ledgers from follow-up reads.
                fields = ("run", "source_mode", "assistant_answer", "markdown", "claims",
                          "snapshots", "evidence", "context_usage")
                if tx.postgres:
                    projection = "jsonb_build_object(" + ",".join(
                        f"'{key}', payload::jsonb->'{key}'" for key in fields) + ")::text AS payload"
                else:
                    projection = "json_extract(payload," + ",".join(f"'$.{key}'" for key in fields) + ") AS payload"
            rows = tx.run("SELECT " + projection + " FROM research_runs WHERE conversation_id=? AND owner_id=? AND mode='live' AND deleted_at IS NULL",
                          (str(conversation_id), str(owner_id))).fetchall()
        def unpack(row):
            if for_context:
                data = json.loads(row["payload"])
                values = data.items() if self.database.postgres else zip(fields, data)
                return RunRecord.model_validate({k:v for k,v in values if v is not None})
            return RunRecord.model_validate_json(row['payload'])
        records = [attach(self.database, unpack(row)) for row in rows]
        return sorted(records, key=lambda r: (r.run.created_at, str(r.run.id)))

    def search(self, owner_id: UUID, question: str, offset: int = 0, limit: int = 30) -> list[dict]:
        pattern = '%' + question.lower().replace('!', '!!').replace('%', '!%').replace('_', '!_') + '%'
        with self.database.transaction() as tx:
            if tx.postgres:
                visible = "COALESCE(payload::jsonb #>> '{run,user_question}','') || ' ' || COALESCE(payload::jsonb ->> 'assistant_answer','') || ' ' || COALESCE(payload::jsonb ->> 'markdown','')"
            else:
                visible = "COALESCE(json_extract(payload,'$.run.user_question'),'') || ' ' || COALESCE(json_extract(payload,'$.assistant_answer'),'') || ' ' || COALESCE(json_extract(payload,'$.markdown'),'')"
            rows = tx.run("SELECT payload,conversation_id FROM research_runs WHERE owner_id=? AND mode='live' AND deleted_at IS NULL AND LOWER(" + visible +
                          ") LIKE ? ESCAPE '!' ORDER BY changed_at DESC,id DESC LIMIT ? OFFSET ?",
                          (str(owner_id), pattern, limit, offset)).fetchall()
        results = []
        for row in rows:
            record = RunRecord.model_validate_json(row['payload'])
            text = record.run.user_question + '\n' + (record.assistant_answer or '') + '\n' + (record.markdown or '')
            match = text.lower().find(question.lower())
            start = max(0, match - 80)
            results.append({'conversation_id': row['conversation_id'], 'run_id': str(record.run.id),
                            'question': record.run.user_question, 'excerpt': text[start:start + 320], 'status': record.run.status})
        return results

    def add_turn(self, conversation_id: UUID, owner_id: UUID, question: str, *, actor=None, force_research: bool = False,
                 source_mode: str = 'web', budget=None, request=None,
                 depth: str = 'custom', review_plan: bool = False, research_mode=None, budget_overrides=None, research_skill="general") -> RunRecord:
        source_mode = validate_mode(self.database.settings, source_mode)
        run_id = uuid4()
        with self.database.transaction(write=True) as tx:
            prior = RunRepository.replay(tx, owner_id, run_id, request)
            if prior:
                return attach(self.database, prior)
            admit(tx,owner_id,self.database.settings.queue_capacity)
            root = tx.run("SELECT id FROM research_runs WHERE id=? AND conversation_id=id AND owner_id=? AND mode='live' AND deleted_at IS NULL" + tx.row_lock,
                          (str(conversation_id), str(owner_id))).fetchone()
            if root is None:
                raise RunNotFound
            # The row lock serializes appends. Avoid deserializing every report just to get the parent.
            if tx.run("SELECT id FROM research_runs WHERE conversation_id=? AND owner_id=? AND deleted_at IS NULL "
                      "AND status IN ('queued','running','awaiting_clarification','awaiting_plan') LIMIT 1",
                      (str(conversation_id), str(owner_id))).fetchone():
                raise InvalidTransition('请等待当前回答结束，或先取消尚未完成的任务')
            created = "payload::jsonb->'run'->>'created_at'" if tx.postgres else "json_extract(payload,'$.run.created_at')"
            parent = tx.run("SELECT id FROM research_runs WHERE conversation_id=? AND owner_id=? AND deleted_at IS NULL "
                            "ORDER BY "+created+" DESC,id DESC LIMIT 1", (str(conversation_id),str(owner_id))).fetchone()
            project = "payload::jsonb->>'project_id'" if tx.postgres else "json_extract(payload,'$.project_id')"
            project_id = tx.run("SELECT "+project+" AS project FROM research_runs WHERE id=?", (str(conversation_id),)).fetchone()['project']
            moment = now()
            run = ResearchRun(id=run_id, owner_id=owner_id, user_question=question,
                              budget=budget or self.database.settings.default_budget, status=RunStatus.QUEUED,
                              created_at=moment, updated_at=moment)
            record = RunRecord(run=run, actor=actor, research_skill=research_skill, project_id=project_id, conversation_id=conversation_id, parent_run_id=parent['id'],
                               request_kind='follow_up', force_research=force_research, usage_version=2,
                               source_mode=source_mode, depth=depth, require_plan_review=review_plan)
            from ..services.research_modes import initialise
            initialise(record, self.database.settings, research_mode, budget_overrides)
            record.scheduler.lane='interactive';record.scheduler.enqueued_at=time.time()
            tx.run('INSERT INTO research_runs (id, owner_id, mode, status, changed_at, payload, conversation_id,queue_lane) VALUES (?, ?, ?, ?, ?, ?, ?,?)',
                   (str(run.id), str(owner_id), 'live', 'queued', moment.isoformat(), record.model_dump_json(), str(conversation_id),'interactive'))
            RunRepository._event(tx, run.id, 'queued', {'message': '消息已加入队列'})
        return record

    def context(self, conversation_id: UUID, owner_id: UUID, *, mixed=False) -> dict:
        with self.database.transaction() as tx:
            row = tx.run('SELECT summary, constraints_json, memory_enabled, source_mode FROM research_conversation_context WHERE conversation_id=? AND owner_id=?',
                         (str(conversation_id), str(owner_id))).fetchone()
        # Old mixed-scope summaries have no provenance. Don't assume they're safe for web requests.
        if row and mixed and row['source_mode'] != 'web':
            return {'summary': '', 'constraints': [], 'memory_enabled': bool(row['memory_enabled'])}
        return {'summary': row['summary'], 'constraints': json.loads(row['constraints_json']),
                'memory_enabled': bool(row['memory_enabled'])} if row else {'summary': '', 'constraints': [], 'memory_enabled': True}

    def save_context(self, conversation_id: UUID, owner_id: UUID, summary: str, constraints: list[str]) -> None:
        with self.database.transaction(write=True) as tx:
            root = tx.run('SELECT id FROM research_runs WHERE id=? AND owner_id=? AND deleted_at IS NULL' + tx.row_lock,
                          (str(conversation_id), str(owner_id))).fetchone()
            if root is None:
                raise RunNotFound
            tx.run('INSERT INTO research_conversation_context(conversation_id,owner_id,summary,constraints_json) VALUES(?,?,?,?) '
                   'ON CONFLICT(conversation_id) DO UPDATE SET summary=excluded.summary, constraints_json=excluded.constraints_json',
                   (str(conversation_id), str(owner_id), summary[:4000], json.dumps(constraints[:12], ensure_ascii=False)))

    def forget_memory(self, conversation_id: UUID, owner_id: UUID) -> None:
        with self.database.transaction(write=True) as tx:
            root = tx.run("SELECT id FROM research_runs WHERE id=? AND conversation_id=id AND owner_id=? AND mode='live'" + tx.row_lock,
                          (str(conversation_id), str(owner_id))).fetchone()
            if root is None:
                raise RunNotFound
            tx.run('INSERT INTO research_conversation_context(conversation_id,owner_id,memory_enabled) VALUES(?,?,0) '
                   'ON CONFLICT(conversation_id) DO UPDATE SET memory_enabled=0', (str(conversation_id), str(owner_id)))
            tx.run('DELETE FROM research_preference_events WHERE owner_id=? AND conversation_id=?',
                   (str(owner_id), str(conversation_id)))
            tx.run('DELETE FROM research_memory WHERE owner_id=? AND conversation_id=?',
                   ('live:' + str(owner_id), str(conversation_id)))

    def delete(self, conversation_id: UUID, owner_id: UUID) -> None:
        with self.database.transaction(write=True) as tx:
            root = tx.run("SELECT id FROM research_runs WHERE id=? AND conversation_id=id AND owner_id=? AND mode='live'" + tx.row_lock,
                          (str(conversation_id), str(owner_id))).fetchone()
            if root is None:
                raise RunNotFound
            rows = tx.run('SELECT payload FROM research_runs WHERE conversation_id=? AND owner_id=?' + tx.row_lock,
                          (str(conversation_id), str(owner_id))).fetchall()
            moment = now()
            for row in rows:
                record = RunRecord.model_validate_json(row['payload'])
                if record.run.status in ACTIVE:
                    record.cancel_requested = True
                    record.clarification_question = None
                    record.run = replace(record.run, status=RunStatus.CANCELLED, updated_at=moment)
                tx.run('UPDATE research_runs SET deleted_at=?, lease=NULL, lease_until=NULL, status=?, payload=? WHERE id=? AND owner_id=?',
                       (moment.isoformat(), record.run.status.value, record.model_dump_json(), str(record.run.id), str(owner_id)))

    def restore(self, conversation_id: UUID, owner_id: UUID) -> None:
        with self.database.transaction(write=True) as tx:
            root = tx.run("SELECT id FROM research_runs WHERE id=? AND conversation_id=id AND owner_id=? AND mode='live'" + tx.row_lock,
                          (str(conversation_id), str(owner_id))).fetchone()
            if root is None:
                raise RunNotFound
            tx.run('UPDATE research_runs SET deleted_at=NULL WHERE conversation_id=? AND owner_id=?',
                   (str(conversation_id), str(owner_id)))

