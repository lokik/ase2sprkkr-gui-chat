"""Small GUI-thread LRU of completed historical result reads."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResultReadError:
    """A failed parse for preview, without retaining its exception traceback."""
    message: str


class ResultLRU:
    """Bound the number of retained results, not their allocated memory."""

    def __init__(self, *, max_entries: int = 8) -> None:
        if max_entries < 1:
            raise ValueError("Cache limit must be positive")
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[tuple[Any, ...], Any]] = OrderedDict()

    def invalidate(self, key: str, *, unless_version=None) -> None:
        entry = self._entries.get(key)
        if entry is not None and entry[0] != unless_version:
            del self._entries[key]

    def clear(self) -> None:
        self._entries.clear()

    def lookup(self, key: str, version: tuple[Any, ...]) -> tuple[bool, Any]:
        entry = self._entries.get(key)
        if entry is None:
            return False, None
        if entry[0] != version:
            del self._entries[key]
            return False, None
        self._entries.move_to_end(key)
        return True, entry[1]

    def store(self, key: str, version: tuple[Any, ...], result: Any) -> None:
        self._entries[key] = (version, result)
        self._entries.move_to_end(key)
        if len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
