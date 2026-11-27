"""Old payloads may still carry the removed document-library fields."""
from datetime import UTC, datetime
from unittest import TestCase
from uuid import uuid4

from deep_research.domain.evidence import SourceSnapshot
from deep_research.persistence.records import SearchHit


class LegacyPayloadTests(TestCase):
    def test_snapshot_drops_removed_library_fields(self):
        snapshot = SourceSnapshot(
            id=uuid4(), url='https://example.org/report', title='Example',
            retrieved_at=datetime.now(UTC), text_ref='run:test', text_sha256='0' * 64,
            library_document_id=uuid4(), library_page=3, library_authors='Legacy author',
        )
        self.assertFalse(hasattr(snapshot, 'library_document_id'))
        self.assertNotIn('library_document_id', snapshot.model_dump())
        self.assertNotIn('library_page', snapshot.model_dump())

    def test_search_hit_ignores_removed_library_fields(self):
        hit = SearchHit(url='https://example.org/report', title='Example', library_page=3)
        self.assertNotIn('library_page', hit.model_dump())
