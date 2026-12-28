"""Knowledge base ingestion and hybrid retrieval without external services."""
import tempfile
import os
from unittest.mock import patch
from pathlib import Path
from unittest import TestCase

from deep_research.services.knowledge import KnowledgeBase, bm25_rank, chunk_text, rrf_fuse
from deep_research.settings import Settings


class KnowledgeTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.settings = Settings(_env_file=None, data_dir=Path(self.tmp.name),
                                 local_embeddings_enabled=True)
        if os.getenv("TEST_STUB_EMBEDDINGS") == "1":
            self.enterContext(patch("deep_research.services.knowledge.local_embedding",
                                    return_value=[1.0] + [0.0] * 511))
        self.kb = KnowledgeBase(self.settings)
        self.owner = "owner-1"

    def test_add_search_list_delete(self):
        document = self.kb.add_document(
            self.owner, "demo.md",
            "宁德时代发布凝聚态电池，能量密度 500Wh/kg。\n\n中国高铁 2023 年底运营里程 4.5 万公里。".encode(),
        )
        self.assertEqual(document["chunks"], 1)
        self.assertEqual(self.kb.stats(self.owner), {"documents": 1, "chunks": 1})
        hits = self.kb.search(self.owner, "固态电池能量密度", 2)
        self.assertTrue(hits)
        self.assertIn("宁德时代", hits[0].text)
        self.assertTrue(hits[0].url.startswith("https://kb.local/"))
        self.assertEqual(self.kb.delete_document(self.owner, document["id"]), 1)
        self.assertEqual(self.kb.stats(self.owner)["documents"], 0)

    def test_chunking_and_fusion_are_deterministic(self):
        text = "第一段。" * 500
        chunks = chunk_text(text, max_chars=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        self.assertEqual(rrf_fuse([["a", "b"], ["b", "c"]]), ["b", "a", "c"])

    def test_bm25_ranks_matching_document_first(self):
        documents = ["固态电池能量密度提升", "高速铁路运营里程"]
        ranked = bm25_rank("固态电池", documents)
        self.assertEqual(ranked[0], 0)
