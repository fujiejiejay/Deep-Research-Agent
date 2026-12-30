"""Persistent conversations and same-window follow-up messages."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Request, Header, Depends, Query, Response
from pydantic import BaseModel, Field, ConfigDict

from ...bootstrap import Application
from ...domain._base import NonEmptyText
from ...persistence.conversations import ConversationRepository
from ...services.conversations import evidence_catalog
from ...services.usage import usage_summary
from ...services.reports import report_has_results
from ...services.control import ResearchOptions, resolve_budget
from ..dependencies import application, owner, request_identity

router = APIRouter(prefix='/api/conversations', tags=['conversations'])
App = Annotated[Application, Depends(application)]
Owner = Annotated[UUID, Depends(owner)]


class FollowUpRequest(ResearchOptions):
    model_config = ConfigDict(extra='forbid')
    question: Annotated[NonEmptyText, Field(max_length=2400)]
    force_research: bool = False


@router.get('')
def list_conversations(app: App, owner_id: Owner, deleted: bool = Query(default=False),
                       offset: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=100)):
    return ConversationRepository(app.database).list(owner_id, deleted=deleted, offset=offset, limit=limit)


@router.get('/search')
def search_conversations(app: App, owner_id: Owner, q: str = Query(min_length=1, max_length=200),
                         offset: int = Query(default=0, ge=0), limit: int = Query(default=30, ge=1, le=100)):
    return ConversationRepository(app.database).search(owner_id, q, offset, limit)


@router.get('/{conversation_id}')
def get_conversation(conversation_id: UUID, app: App, owner_id: Owner):
    records = ConversationRepository(app.database).turns(conversation_id, owner_id)
    catalog = evidence_catalog(records, requested={key for r in records for key in r.answer_citation_ids})
    usage = [usage_summary(r) for r in records]
    return {'id': conversation_id, 'title': records[0].run.user_question,
            'turns': [{'run': r.run, 'request_kind': r.request_kind, 'answer': r.assistant_answer,
                       'citations': [catalog[key] for key in r.answer_citation_ids if key in catalog] if r.assistant_answer else [],
                       'report': r.report if r.report and r.report.published_at and report_has_results(r) else None,
                       'error': r.error or r.issue} for r in records],
            'memory': ConversationRepository(app.database).context(conversation_id, owner_id),
            'usage': {'tokens': sum(u['tokens'] for u in usage), 'searches': sum(u['searches'] for u in usage),
                      'unknown_tokens': sum(u['unknown_tokens'] for u in usage),
                      'reserved_tokens': sum(u['reserved_tokens'] for u in usage),
                      'estimated': any(u['estimated'] for u in usage)}}


@router.post('/{conversation_id}/messages', status_code=202)
def follow_up(request: Request, conversation_id: UUID, body: FollowUpRequest, app: App, owner_id: Owner,
               idempotency_key: str | None = Header(None, min_length=1, max_length=128, pattern=r"^[!-~]+$")):
    return ConversationRepository(app.database).add_turn(conversation_id, owner_id, body.question, actor=request.state.actor,
        force_research=body.force_research,
        budget=resolve_budget(body, app.settings.default_budget), depth=body.depth, review_plan=body.review_plan,
        source_mode=body.source_mode, research_mode=body.requested_mode, research_skill=body.research_skill, budget_overrides=body.explicit_budget(), request=request_identity(idempotency_key, body, conversation_id)).run


@router.delete('/{conversation_id}', status_code=204)
def delete_conversation(conversation_id: UUID, app: App, owner_id: Owner):
    ConversationRepository(app.database).delete(conversation_id, owner_id)
    return Response(status_code=204)


@router.post('/{conversation_id}/restore', status_code=204)
def restore_conversation(conversation_id: UUID, app: App, owner_id: Owner):
    ConversationRepository(app.database).restore(conversation_id, owner_id)
    return Response(status_code=204)


@router.delete('/{conversation_id}/memory', status_code=204)
def forget_memory(conversation_id: UUID, app: App, owner_id: Owner):
    ConversationRepository(app.database).forget_memory(conversation_id, owner_id)
    return Response(status_code=204)
