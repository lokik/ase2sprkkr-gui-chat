"""Count-bounded LRU behavior independent of the Qt interface."""
from __future__ import annotations

from ase2sprkkr_gui.gui.application.result_cache import ResultLRU, ResultReadError


def test_result_cache_shares_lru_and_revision_rules_for_values_and_errors():
    cache = ResultLRU(max_entries=2)
    error, second, third = ResultReadError("broken output"), object(), object()
    cache.store("first", ("v1",), error)
    cache.store("second", ("v1",), second)
    cache.invalidate("first", unless_version=("v1",))
    assert cache.lookup("first", ("v1",)) == (True, error)
    cache.store("third", ("v1",), third)
    assert cache.lookup("second", ("v1",)) == (False, None)
    assert cache.lookup("first", ("v2",)) == (False, None)
    assert cache.lookup("third", ("v1",)) == (True, third)
    cache.store("first", ("v2",), error)
    cache.invalidate("first", unless_version=("v3",))
    assert cache.lookup("first", ("v2",)) == (False, None)
