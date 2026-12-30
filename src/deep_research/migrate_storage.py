"""Verified, repeatable SQLite -> PostgreSQL import; the source remains recoverable."""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

from psycopg import sql
from .persistence.database import Database, migrate_payload_texts
from .settings import Settings

TABLES = ('research_runs', 'research_events', 'research_preferences', 'research_memory',
          'research_conversation_context', 'research_segments', 'research_preference_events', 'research_preference_controls', 'research_source_texts', 'research_requests',
          'research_audit', 'research_publications', 'research_monthly_usage',
          'knowledge_documents', 'knowledge_chunks')


def migrate(settings: Settings, source_dir: Path, *, checkpoints: bool = True) -> dict:
    if not settings.database_url:
        raise ValueError('请配置目标 PostgreSQL RESEARCH_DATABASE_URL')
    source_path = source_dir.resolve() / 'research.sqlite'
    if not source_path.is_file(): raise ValueError('找不到原 SQLite 数据库')
    backup_dir = source_dir.resolve() / 'backups'
    backup_dir.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')
    backup_path = backup_dir / ('before-postgres-' + stamp + '.sqlite')
    with closing(sqlite3.connect(source_path.as_uri() + '?mode=ro', uri=True)) as original:
        original.row_factory = sqlite3.Row
        active = original.execute("SELECT COUNT(*) FROM research_runs WHERE status='running' AND lease_until>?", (time.time(),)).fetchone()[0]
        if active: raise ValueError('请先停止正在执行调研的旧 worker，再迁移数据')
        with closing(sqlite3.connect(backup_path)) as backup:
            original.backup(backup)
    target = Database(settings)
    try:
        target.setup()
        counts = {}
        with closing(sqlite3.connect(backup_path)) as source, target.transaction(write=True) as tx:
            source.row_factory = sqlite3.Row
            names = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in TABLES:
                if table not in names: continue
                columns = [row['column_name'] for row in tx.run(
                    'SELECT column_name FROM information_schema.columns WHERE table_schema=current_schema() AND table_name=? ORDER BY ordinal_position', (table,)).fetchall()]
                old_columns = {row[1] for row in source.execute('PRAGMA table_info(' + table + ')')}
                columns = [column for column in columns if column in old_columns]
                keys = [row[1] for row in source.execute('PRAGMA table_info(' + table + ')') if row[5]]
                statement = sql.SQL('INSERT INTO {} ({}) VALUES ({}) ON CONFLICT DO NOTHING').format(
                    sql.Identifier(table), sql.SQL(',').join(map(sql.Identifier, columns)), sql.SQL(',').join(sql.Placeholder() for _ in columns))
                count = 0
                for row in source.execute('SELECT * FROM ' + table):
                    values = tuple(None if column in {'lease','lease_until'} else row[column] for column in columns)
                    tx.connection.execute(statement, values)
                    where = sql.SQL(' AND ').join(sql.SQL('{}=%s').format(sql.Identifier(key)) for key in keys)
                    stored = tx.connection.execute(sql.SQL('SELECT {} FROM {} WHERE {}').format(
                        sql.SQL(',').join(map(sql.Identifier, columns)), sql.Identifier(table), where), tuple(row[key] for key in keys)).fetchone()
                    def equal(column, value):
                        if table == 'research_memory' and column in {'run_id','conversation_id'} and value is None:
                            return True  # Previously recovered provenance is not a payload conflict.
                        return stored[column] == value
                    if stored is None or any(not equal(column, value) for column, value in zip(columns, values)):
                        raise ValueError('目标数据库存在不同内容，迁移已回滚：' + table)
                    if table == "knowledge_chunks" and row["vector_json"]:
                        tx.run("UPDATE knowledge_chunks SET embedding=?::vector WHERE id=? AND embedding IS NULL",
                               (row["vector_json"], row["id"]))
                    count += 1
                counts[table] = count
            # Source archives may predate provenance columns. Preserve payload bytes.
            for row in tx.run("SELECT id,owner_id,conversation_id,payload FROM research_runs WHERE mode='live'").fetchall():
                for evidence_id in json.loads(row['payload']).get('evidence', {}):
                    tx.run('UPDATE research_memory SET run_id=?,conversation_id=? WHERE owner_id=? AND evidence_id=? AND run_id IS NULL',
                           (row['id'], row['conversation_id'] or row['id'], 'live:' + row['owner_id'], evidence_id))
            # 旧 SQLite 可能仍把来源正文放在 payload 里；搬到独立表后再完成导入。
            migrate_payload_texts(tx)
        checkpoint_count = 0
        checkpoint_path = source_dir.resolve() / 'checkpoints.sqlite'
        if checkpoints and checkpoint_path.exists():
            from langgraph.checkpoint.sqlite import SqliteSaver
            from langgraph.checkpoint.postgres import PostgresSaver
            checkpoint_backup = backup_dir / ('checkpoints-before-postgres-' + stamp + '.sqlite')
            with closing(sqlite3.connect(checkpoint_path.as_uri() + '?mode=ro', uri=True)) as original, closing(sqlite3.connect(checkpoint_backup)) as backup:
                original.backup(backup)
            with SqliteSaver.from_conn_string(str(checkpoint_backup)) as old, PostgresSaver.from_conn_string(settings.database_url) as new:
                new.setup()
                entries = sorted(old.list(None), key=lambda entry: entry.checkpoint.get('ts', ''))
                for entry in entries:
                    config = {**entry.config['configurable']}
                    parent = {**config}
                    parent.pop('checkpoint_id', None)
                    if entry.parent_config:
                        parent.update(entry.parent_config['configurable'])
                    existing = new.get_tuple(entry.config)
                    if existing is not None and existing.checkpoint['channel_values'] != entry.checkpoint['channel_values']:
                        raise ValueError('目标检查点已有不同内容，未覆盖；旧数据仍保留')
                    new.put({'configurable': parent}, entry.checkpoint, entry.metadata or {}, entry.checkpoint.get('channel_versions', {}))
                    grouped = defaultdict(list)
                    for task, channel, value in entry.pending_writes or []:
                        grouped[task].append((channel, value))
                    for task, writes in grouped.items():
                        new.put_writes(entry.config, writes, task)
                    copied = new.get_tuple(entry.config)
                    if copied is None or copied.checkpoint['channel_values'] != entry.checkpoint['channel_values']:
                        raise ValueError('检查点核对失败，旧数据仍保留')
                    checkpoint_count += 1
        return {'tables': counts, 'checkpoints': checkpoint_count, 'source_backup': str(backup_path),
                'source_unchanged': True, 'verified': True}
    finally:
        target.close()


def main():
    parser = argparse.ArgumentParser(description='迁移 SQLite 历史与检查点到 PostgreSQL；不会删除源文件')
    parser.add_argument('--source-dir', type=Path)
    parser.add_argument('--without-checkpoints', action='store_true')
    arguments = parser.parse_args()
    settings = Settings()
    result = migrate(settings, arguments.source_dir or settings.data_path, checkpoints=not arguments.without_checkpoints)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
