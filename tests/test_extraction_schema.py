"""Extraction must tolerate the wider finding set used by multi-requirement tasks."""
from unittest import TestCase
from uuid import uuid4

from deep_research.graph.nodes.research.nodes.extract_evidence import Extraction, QuotedFinding


class ExtractionSchemaTests(TestCase):
    def test_extraction_accepts_more_than_the_old_twelve_finding_cap(self):
        findings = [
            QuotedFinding(requirement_key='q-1', text=f'Finding {index}', source_id=uuid4(),
                          quote='A quotation long enough to pass validation.')
            for index in range(15)
        ]
        parsed = Extraction(findings=findings)
        self.assertEqual(len(parsed.findings), 15)
