"""Integration tests with isolated databases and deterministic model adapters."""
import importlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import ValidationError

from deep_research.bootstrap import assemble
from deep_research.persistence.database import migrate_payload_texts
from deep_research.services.documents import DocumentIndex
from deep_research.services.execution import StopResearch
from deep_research.settings import Settings
from scripts.eval import citation_validity


class PlatformTests(TestCase):
    url = None

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.owner = uuid4()
        members = [
            dict(name=name, workspace=w, role=role, token=name*30)
            for name, role, w in [("a","admin",self.owner), ("b","researcher",uuid4()), ("c","viewer",self.owner)]
        ]
        self.settings = Settings(_env_file=None, members=members, database_url=self.url,
                                 data_dir=Path(folder.name), knowledge_backend="sql",
                                 local_embeddings_enabled=True, production=True)
        self.app = assemble(self.settings)
        api = importlib.import_module("deep_research.api.app")
        self.enterContext(patch.object(api, "assemble", return_value=self.app))
        self.client = self.enterContext(TestClient(api.app))
        self.auth = {"Authorization": "Bearer " + "a"*30}
        self.key = dict(self.auth, **{"Idempotency-Key": "repeat"})

    def submit(self, q="sample question"):
        return self.client.post("/api/runs", headers=self.key, json={"question": q})

    def test_request_identity_is_atomic_and_scoped(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: self.submit(), range(4)))
        self.assertEqual([r.status_code for r in responses], [202]*4)
        self.assertEqual(len({r.json()["id"] for r in responses}), 1)
        self.assertEqual(self.submit("other").status_code, 409)
        from uuid import UUID
        from deep_research.domain.run import RunStatus
        from deep_research.persistence.runs import replace
        run_id = UUID(responses[0].json()["id"])
        def finish(record):
            record.run = replace(record.run, status=RunStatus.COMPLETED)
        self.app.runs.change(run_id, self.owner, finish)
        path = "/api/conversations/" + str(run_id) + "/messages"
        headers = dict(self.auth, **{"Idempotency-Key": "turn2"})
        follow = [self.client.post(path, headers=headers, json={"question": "follow-up"}) for _ in range(2)]
        self.assertEqual([r.status_code for r in follow], [202, 202])
        self.assertEqual(follow[0].json()["id"], follow[1].json()["id"])
        other = dict(self.key, Authorization="Bearer " + "b"*30)
        self.assertEqual(self.client.get("/api/runs/"+responses[0].json()["id"], headers=other).status_code, 404)
        self.assertEqual(self.client.post("/api/runs", headers=other, json={"question":"other"}).status_code, 202)

    def test_roles_readiness_and_audit(self):
        viewer = {"Authorization":"Bearer " + "c"*30}
        self.assertEqual(self.client.get("/health/live").status_code, 200)
        self.assertEqual(self.client.get("/health/ready").status_code, 503)
        self.assertEqual(self.client.get("/api/runs").status_code, 401)
        self.assertEqual(self.client.post("/api/runs", headers=viewer, json={"question":"hello"}).status_code, 403)
        self.assertEqual(self.client.get("/metrics", headers=viewer).status_code, 403)
        self.assertIn("research_workers", self.client.get("/metrics", headers=self.auth).text)
        self.submit()
        audit = self.client.get("/api/audit", headers=self.auth).json()
        self.assertEqual(audit[0]["actor"], "a")
        self.assertNotIn("sample question", str(audit))
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, production=True, api_token=None, members=[])

    def test_document_visibility_retry_and_delete(self):
        index = DocumentIndex(self.app.database)
        file = {"file": ("a.txt", b"some useful information")}
        send = lambda: self.client.post("/api/knowledge/documents", headers=self.auth, files=file)
        uploaded = send()
        self.assertEqual(uploaded.status_code, 202)
        doc = uploaded.json()["id"]
        self.assertEqual(send().json()["id"], doc)
        vector = [1.0]+[0.0]*511
        with patch("deep_research.services.documents.local_embedding", return_value=vector), patch(
                "deep_research.services.documents.encode_batch", return_value=[vector]):
            self.assertEqual(index.search(self.owner,"useful"), [])
            self.assertTrue(index.process_next())
            self.assertFalse(index.process_next())
            self.assertEqual(index.search(self.owner,"useful")[0].text, "some useful information")
            self.assertEqual(index.search(uuid4(),"useful"), [])
            self.assertEqual(index.delete_document(uuid4(),doc), 0)
            self.assertEqual(index.delete_document(self.owner,doc), 1)
            self.assertEqual(index.search(self.owner,"useful"), [])
            broken = index.add_document(self.owner, "empty.txt", b"   ")["id"]
            index.process_next()
            self.assertEqual(index.list_documents(self.owner)[0]["status"], "failed")
            self.assertTrue(index.retry(self.owner,broken))

    def test_delete_fences_late_ingestion(self):
        index = DocumentIndex(self.app.database)
        doc = index.add_document(self.owner,"file.txt",b"private")["id"]
        def delete(*args):
            index.delete_document(self.owner, doc)
            return [[1.0]*512]
        with patch("deep_research.services.documents.encode_batch", side_effect=delete):
            self.assertTrue(index.process_next())
        self.assertEqual(index.list_documents(self.owner), [])

    def test_migration_preserves_text_and_rejects_corruption(self):
        key = self.submit().json()["id"]
        with self.app.database.transaction(write=True) as tx:
            tx.run("UPDATE research_runs SET payload=? WHERE id=?", ('{"texts" : {"sample":"abc"}}',key))
            migrate_payload_texts(tx)
            migrate_payload_texts(tx)
            self.assertEqual(tx.run("SELECT text FROM research_source_texts WHERE run_id=?", (key,)).fetchone()["text"], "abc")
        with self.assertRaises(ValueError), self.app.database.transaction(write=True) as tx:
            tx.run("UPDATE research_runs SET payload=? WHERE id=?", ('{"texts":{"sample":123}}',key))
            migrate_payload_texts(tx)
        with self.app.database.transaction() as tx:
            self.assertEqual(json.loads(tx.run("SELECT payload FROM research_runs WHERE id=?", (key,)).fetchone()["payload"]), {})


@skipUnless(os.getenv("TEST_POSTGRES_URL"), "PostgreSQL URL not configured")
class PostgresPlatformTests(PlatformTests):
    def setUp(self):
        import psycopg
        from psycopg.conninfo import make_conninfo
        schema = "platform_" + uuid4().hex
        url = os.environ["TEST_POSTGRES_URL"]
        with psycopg.connect(url) as db:
            db.execute(f"CREATE SCHEMA {schema}")
        def clean():
            with psycopg.connect(url) as db:
                db.execute(f"DROP SCHEMA {schema} CASCADE")
        self.addCleanup(clean)
        self.url = make_conninfo(url, options="-c search_path="+schema+",public")
        super().setUp()


class QualityTests(TestCase):
    def test_citations(self):
        self.assertEqual(citation_validity("A factual claim"), 0)
        self.assertEqual(citation_validity("A **[E1, E2]**\n## References\n- **E1** source"), 50)

    def test_grounding_unavailable(self):
        from deep_research.graph.nodes.write_report import _ground_narrative
        ctx = Mock()
        report = Mock(narrative=SimpleNamespace(summary=[], sections=[], conclusion=[]))
        with patch("deep_research.graph.nodes.write_report._narrative_materials", return_value=([],{})), patch(
                "deep_research.graph.nodes.write_report.check_grounding", side_effect=StopResearch("budget")):
            _ground_narrative(ctx,report)
        report.model_copy.assert_called_once_with(update={"narrative":None,"verification":"unavailable"})


class GatewayTests(TestCase):
    def test_circuit_and_auth_failure(self):
        from deep_research.services.gateway import Circuit, invoke
        from deep_research.adapters.errors import ProviderError
        primary = SimpleNamespace(circuit=Circuit(1, 30), fallback=object())
        call = Mock(side_effect=[ProviderError("down", retryable=True,status_code=503), "ok", "ok"])
        self.assertEqual(invoke(primary, call), "ok")
        self.assertEqual(invoke(primary, call), "ok")
        self.assertEqual(call.call_args_list[-1].args[0], primary.fallback)
        primary.circuit = Circuit(1, 30)
        call = Mock(side_effect=ProviderError("denied",status_code=403))
        with self.assertRaises(ProviderError):
            invoke(primary, call)
        call.assert_called_once_with(primary)

    def test_private_policy(self):
        from deep_research.persistence.runs import validate_mode, InvalidTransition
        cfg = Settings(_env_file=None, local_embeddings_enabled=True, allow_hybrid=False,
                       private_model_hosts=["internal.example"])
        for mode in ("kb", "hybrid"):
            with self.assertRaises(InvalidTransition):
                validate_mode(cfg, mode)

    def test_longest_chain_first(self):
        from deep_research.services.scheduling import ready_tasks
        tasks = {key: SimpleNamespace(depends_on=parents) for key,parents in
                 [("a",[]), ("b",[]), ("c",["b"]), ("d",["c"])]}
        record = SimpleNamespace(cancel_requested=False,pending_tasks=list(tasks), tasks=tasks,
                                 task_dispositions={},retry_not_before={})
        with patch("deep_research.services.scheduling.execution_done", return_value=False):
            self.assertEqual(ready_tasks(record), ["b", "a"])
