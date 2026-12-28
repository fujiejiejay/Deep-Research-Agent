"""按需读取来源正文的视图；正文不进入运行 payload。"""
from __future__ import annotations

from collections.abc import Callable, Iterator, MutableMapping
from typing import Any


class SourceTexts(MutableMapping):
    """RunRecord.texts 的数据库视图：读按需取，写入先暂存，随运行事务一并提交。

    键统一转成字符串（与快照 ID 的 UUID 文本一致）。RunRepository.change 在事务内
    对暂存写入执行 UPSERT，因此正文与引用它的快照、证据在同一事务提交。
    """

    def __init__(self, load: Callable[[str], str | None], load_all: Callable[[], dict[str, str]]):
        self._load = load
        self._load_all = load_all
        self._values: dict[str, str] = {}
        self._missing: set[str] = set()
        self._pending: dict[str, str] = {}
        self._complete = False

    @staticmethod
    def _key(key: Any) -> str:
        return key if isinstance(key, str) else str(key)

    def __getitem__(self, key: Any) -> str:
        key = self._key(key)
        if key in self._pending:
            return self._pending[key]
        if key in self._values:
            return self._values[key]
        if key in self._missing:
            raise KeyError(key)
        value = self._load(key)
        if value is None:
            self._missing.add(key)
            raise KeyError(key)
        self._values[key] = value
        return value

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key: Any, value: str) -> None:
        key = self._key(key)
        self._values[key] = value
        self._missing.discard(key)
        self._pending[key] = value

    def __delitem__(self, key: Any) -> None:
        raise TypeError("来源正文不支持删除")

    def __contains__(self, key: object) -> bool:
        key = self._key(key)
        if key in self._pending or key in self._values:
            return True
        if key in self._missing:
            return False
        try:
            self[key]
            return True
        except KeyError:
            return False

    def setdefault(self, key: Any, default: str = '') -> str:
        try:
            return self[key]
        except KeyError:
            self[key] = default
            return default

    def _materialize(self) -> None:
        if self._complete:
            return
        for key, value in self._load_all().items():
            self._values.setdefault(key, value)
        self._complete = True

    def __iter__(self) -> Iterator[str]:
        self._materialize()
        return iter(dict.fromkeys([*self._values, *self._pending]))

    def __len__(self) -> int:
        self._materialize()
        return len(set(self._values) | set(self._pending))

    def all(self) -> dict[str, str]:
        """一次读出该运行全部正文，供正文复用等批量路径使用。"""
        self._materialize()
        return {**self._values, **self._pending}

    def previews(self) -> dict[str, str]:
        if not hasattr(self, "_preview"):
            return {k: v[:1200] for k, v in self.all().items()}
        return {**self._preview(), **{k: v[:1200] for k,v in self._pending.items()}}

    def pending_items(self) -> list[tuple[str, str]]:
        return list(self._pending.items())

    def clear_pending(self) -> None:
        self._pending.clear()


def text_accessors(database, run_id: str, tx=None):
    """返回单键读取和批量读取函数；给定事务时复用同一连接，保证读取一致。"""
    def load(key: str) -> str | None:
        if tx is not None:
            row = tx.run("SELECT text FROM research_source_texts WHERE run_id=? AND snapshot_id=?", (run_id, key)).fetchone()
        else:
            with database.transaction() as own:
                row = own.run("SELECT text FROM research_source_texts WHERE run_id=? AND snapshot_id=?", (run_id, key)).fetchone()
        return row['text'] if row is not None else None

    def load_all() -> dict[str, str]:
        if tx is not None:
            rows = tx.run("SELECT snapshot_id, text FROM research_source_texts WHERE run_id=?", (run_id,)).fetchall()
        else:
            with database.transaction() as own:
                rows = own.run("SELECT snapshot_id, text FROM research_source_texts WHERE run_id=?", (run_id,)).fetchall()
        return {row['snapshot_id']: row['text'] for row in rows}

    return load, load_all


def attach(database, record, tx=None):
    """为反序列化后的 RunRecord 挂上按需读取的来源正文视图。"""
    run_id = str(record.run.id)
    record.texts = SourceTexts(*text_accessors(database, run_id, tx))

    def preview():
        from contextlib import nullcontext
        with (nullcontext(tx) if tx is not None else database.transaction()) as conn:
            rows = conn.run("SELECT snapshot_id,substr(text,1,1200) AS preview FROM research_source_texts "
                            "WHERE run_id=?", (run_id,)).fetchall()
            return {row["snapshot_id"]: row["preview"] for row in rows}
    record.texts._preview = preview
    return record
