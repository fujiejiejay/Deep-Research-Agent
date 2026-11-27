"""为 LangGraph 打开所选数据库的检查点存储。"""

from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver

from ..settings import Settings


@contextmanager
def open_checkpointer(settings: Settings):
    if settings.database_url:
        with PostgresSaver.from_conn_string(settings.database_url) as saver:
            # The deployment starts workers after the database is healthy.
            with saver.conn.cursor() as cursor:
                cursor.execute("SELECT pg_advisory_lock(639144092)")
            try:
                saver.setup()
            finally:
                with saver.conn.cursor() as cursor:
                    cursor.execute("SELECT pg_advisory_unlock(639144092)")
            yield saver
        return

    # 本地将流程检查点和业务记录分开存放。
    settings.data_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = settings.data_path / "checkpoints.sqlite"
    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        yield saver
