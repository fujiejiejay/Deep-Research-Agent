"""Online-only operation and compatibility with historical database rows."""
import importlib
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
from deep_research.bootstrap import assemble, provider_for
from deep_research.domain.run import ResearchRun, RunStatus
from deep_research.persistence.runs import RunNotFound, now
from deep_research.settings import Settings
from deep_research.adapters.providers import LiveProvider


class OnlineOnlyTests(unittest.TestCase):
    def test_online_is_default_and_other_runtime_modes_are_rejected(self):
        self.assertEqual(Settings(_env_file=None).mode, 'live')
        with self.assertRaises(ValidationError):
            Settings(_env_file=None, mode='retired-mode')

    def test_provider_factory_uses_online_adapter(self):
        settings = Settings(_env_file=None, model='test', model_api_key='fake', tavily_api_key='fake')
        with patch('deep_research.bootstrap.LiveProvider') as factory:
            provider_for(settings)
            factory.assert_called_once_with(settings)

    def test_old_rows_are_not_listed_served_or_claimed(self):
        with tempfile.TemporaryDirectory() as folder:
            app = assemble(Settings(_env_file=None, data_dir=Path(folder)))
            moment = now()
            run = ResearchRun(id=uuid4(), owner_id=app.settings.workspace_owner, user_question='historical row', budget=app.settings.default_budget,
                              status=RunStatus.QUEUED, created_at=moment, updated_at=moment)
            app.runs.create(run)
            with app.database.transaction(write=True) as tx:
                tx.run('UPDATE research_runs SET mode=? WHERE id=?', ('retired-mode', str(run.id)))
            self.assertEqual(app.runs.list_recent(run.owner_id), [])
            self.assertIsNone(app.runs.claim(run.owner_id))
            with self.assertRaises(RunNotFound):
                app.runs.get(run.id, run.owner_id)
            # The existing row is retained, not deleted by the cleanup.
            with app.database.transaction() as tx:
                self.assertEqual(tx.run('SELECT COUNT(*) AS n FROM research_runs').fetchone()['n'], 1)

    def test_custom_questions_are_queued_without_model_calls_in_api(self):
        with tempfile.TemporaryDirectory() as folder:
            app = assemble(Settings(_env_file=None, data_dir=Path(folder)))
            api = importlib.import_module('deep_research.api.app')
            with patch.object(api, 'assemble', return_value=app), TestClient(api.app) as client:
                response = client.post('/api/runs', json={'question': '研究2026年新能源汽车市场'})
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.json()['status'], 'queued')
                self.assertEqual(client.get('/health').json()['mode'], 'live')
