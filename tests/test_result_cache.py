"""Count-bounded LRU behavior independent of the Qt interface."""
from __future__ import annotations

from ase2sprkkr_gui.gui.application.result_cache import ResultLRU, ResultReadError


def test_result_cache_evicts_least_recently_used_and_checks_versions():
    cache = ResultLRU(max_entries=2)
    first, second, third = object(), object(), object()
    cache.store("first", ("v1",), first)
    cache.store("second", ("v1",), second)
    assert cache.lookup("first", ("v1",)) == (True, first)
    cache.store("third", ("v1",), third)
    assert cache.lookup("second", ("v1",)) == (False, None)
    assert cache.lookup("first", ("v2",)) == (False, None)
    assert cache.lookup("third", ("v1",)) == (True, third)


def test_failed_and_successful_reads_share_revision_and_eviction_rules():
    cache = ResultLRU(max_entries=1)
    error = ResultReadError("broken output")
    cache.store("failed", (1,), error)
    cache.invalidate("failed", unless_version=(1,))
    assert cache.lookup("failed", (1,)) == (True, error)
    cache.store("successful", (1,), object())
    assert cache.lookup("failed", (1,)) == (False, None)
    cache.store("failed", (2,), error)
    cache.invalidate("failed", unless_version=(3,))
    assert cache.lookup("failed", (2,)) == (False, None)
