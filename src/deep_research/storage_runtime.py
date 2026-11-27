"""Start the managed local PostgreSQL runtime and check storage without model calls."""
import argparse
import os
from pathlib import Path
import subprocess
import psycopg
from psycopg.conninfo import conninfo_to_dict
from .settings import Settings


def ensure_started(settings: Settings) -> None:
    if not settings.database_url: return  # Retained only for migration/testing compatibility.
    info = conninfo_to_dict(settings.database_url)
    root = Path.cwd()
    binary = root / '.runtime/postgres/Library/bin'
    data = settings.data_path / 'postgres'
    if info.get('host') in {'127.0.0.1', 'localhost'} and info.get('port') == '6543' and (binary / 'pg_ctl.exe').exists() and (data / 'PG_VERSION').exists():
        env = {**os.environ, 'PATH': str(binary) + os.pathsep + os.environ.get('PATH','')}
        status = subprocess.run([str(binary / 'pg_ctl.exe'), '-D', str(data), 'status'], env=env, capture_output=True, timeout=10)
        if status.returncode:
            with (root / '.runtime/pg-control.log').open('a', encoding='utf-8') as output:
                subprocess.run([str(binary / 'pg_ctl.exe'), '-D', str(data), '-l', str(root / '.runtime/postgres.log'),
                                '-o', '-h 127.0.0.1 -p 6543', '-w', '-t', '30', 'start'], env=env,
                               stdout=output, stderr=subprocess.STDOUT, check=True, timeout=45)
    with psycopg.connect(settings.database_url, connect_timeout=5) as connection:
        vector = connection.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
        if vector is None: raise ValueError('数据库尚未安装 pgvector 扩展')


def main():
    parser = argparse.ArgumentParser(description='检查并启动项目本地 PostgreSQL，不调用模型接口')
    parser.add_argument('--start', action='store_true')
    parser.parse_args()
    ensure_started(Settings())
    print('数据库检查通过')


if __name__ == '__main__': main()
