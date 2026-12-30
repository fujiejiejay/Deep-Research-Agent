"""提供短事务和数据库初始化，适配 PostgreSQL 和 SQLite。"""

import sqlite3
import json
from contextlib import contextmanager
from importlib.resources import files

import psycopg
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

from ..settings import Settings


class Database:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.postgres = settings.database_url is not None
        self.directory = settings.data_path
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pool = ConnectionPool(settings.database_url, min_size=0, max_size=settings.database_pool_size,
                                   kwargs={'row_factory': dict_row, 'connect_timeout': 5}, timeout=10,
                                   open=True) if self.postgres else None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    @contextmanager
    def transaction(self, *, write: bool = False):
        # PostgreSQL 使用行锁，本地写入用 SQLite 的立即事务。
        if self.postgres:
            with self.pool.connection() as connection:
                yield Transaction(connection, postgres=True)
            return

        connection = sqlite3.connect(self.directory / "research.sqlite", timeout=20)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield Transaction(connection, postgres=False)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def setup(self) -> None:
        migrations = files(__package__).joinpath("migrations")
        names = ["001_initial.sql"]
        if self.postgres:
            names.append("002_postgres_search.sql")
        names.append("003_conversations.sql")
        names.append("004_reliability.sql")
        names.append('005_library.sql')
        if self.postgres:
            names.append('006_library_vectors.sql')
        names.append('007_library_structure.sql')
        names.append('008_scheduler.sql')
        names.append('009_drop_library.sql')
        names.extend(['010_source_texts.sql', '011_requests.sql', '012_documents.sql'])
        if self.postgres:
            names.append('013_pg_documents.sql')
        names.extend(["014_reports.sql", "015_usage.sql", "016_context.sql","017_memory_controls.sql"])
        with self.transaction(write=True) as tx:
            if self.postgres:
                # API and worker can start at the same time. Serialize the DDL.
                tx.run("SELECT pg_advisory_xact_lock(639144091)")
            tx.run("CREATE TABLE IF NOT EXISTS research_schema_versions (name TEXT PRIMARY KEY)")
            applied = {row["name"] for row in tx.run("SELECT name FROM research_schema_versions").fetchall()}
            for name in names:
                if name in applied:
                    continue
                schema = migrations.joinpath(name).read_text(encoding="utf-8")
                for statement in schema.split(";"):
                    if statement.strip():
                        tx.run(statement)
                tx.run("INSERT INTO research_schema_versions (name) VALUES (?)", (name,))
                if name == '004_reliability.sql':
                    # Recover provenance from existing records once, without changing their payloads.
                    rows = tx.run("SELECT id, owner_id, conversation_id, payload FROM research_runs WHERE mode='live'").fetchall()
                    for row in rows:
                        try:
                            data = json.loads(row['payload'])
                            evidence_ids = data.get('evidence', {})
                        except (ValueError, TypeError, AttributeError):
                            continue
                        for evidence_id in evidence_ids:
                            tx.run('UPDATE research_memory SET run_id=?, conversation_id=? WHERE owner_id=? AND evidence_id=? AND run_id IS NULL',
                                   (row['id'], row['conversation_id'] or row['id'], 'live:' + row['owner_id'], evidence_id))
                if name == '011_requests.sql':
                    # 把旧 payload 里的正文搬进独立表，与本迁移同一事务提交。
                    migrate_payload_texts(tx)


def migrate_payload_texts(tx) -> None:
    """把旧 payload 的 texts 移到 research_source_texts 并只移除这一个键；重复执行无副作用。"""
    cursor = ""
    while True:
        rows = tx.run("SELECT id, payload FROM research_runs WHERE id>? ORDER BY id LIMIT 32",
                      (cursor,)).fetchall()
        if not rows:
            return
        for row in rows:
            cursor = row["id"]
            data = json.loads(row["payload"])
            if not isinstance(data, dict):
                raise ValueError(f"Invalid run payload {cursor}")
            if "texts" not in data:
                continue
            texts = data.pop("texts")
            if not isinstance(texts, dict) or not all(isinstance(v, str) for v in texts.values()):
                raise ValueError(f"Invalid source text in run {cursor}. Migration rolled back.")
            for key, value in texts.items():
                tx.run("INSERT INTO research_source_texts(run_id,snapshot_id,text) VALUES(?,?,?) "
                       "ON CONFLICT(run_id,snapshot_id) DO NOTHING", (cursor, key, value))
                saved = tx.run("SELECT text FROM research_source_texts WHERE run_id=? AND snapshot_id=?",
                               (cursor, key)).fetchone()
                if not saved or saved["text"] != value:
                    raise ValueError(f"Conflicting source text in run {cursor}")
            tx.run("UPDATE research_runs SET payload=? WHERE id=?",
                   (json.dumps(data, ensure_ascii=False, separators=(",", ":")), cursor))


class Transaction:
    def __init__(self, connection, postgres: bool):
        self.connection = connection
        self.postgres = postgres

    def run(self, statement: str, params: tuple = ()):
        # Queries are static. User inputs always go through parameter binding.
        if self.postgres:
            statement = statement.replace("?", "%s")
        return self.connection.execute(statement, params)

    @property
    def row_lock(self) -> str:
        return " FOR UPDATE" if self.postgres else ""
