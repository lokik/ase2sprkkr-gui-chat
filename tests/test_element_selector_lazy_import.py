"""The optional mendeleev package is imported only when element details are needed."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from ase2sprkkr_gui.gui.dialogs.structures import element_selector


def test_element_info_imports_optional_package_on_demand(monkeypatch):
    fake = ModuleType("mendeleev")
    calls = []

    def element(z):
        calls.append(z)
        return SimpleNamespace(name="Iron", symbol="Fe", atomic_weight=55.845)

    fake.element = element
    monkeypatch.setitem(sys.modules, "mendeleev", fake)
    monkeypatch.setattr(element_selector, "missing_modules", lambda extra: ())
    from ase2sprkkr.physics import atomic_data
    atomic_data.mendeleev_element.cache_clear()
    delegated = []
    core_element = atomic_data.mendeleev_element
    monkeypatch.setattr(atomic_data, "mendeleev_element",
                        lambda z: delegated.append(z) or core_element(z))

    assert calls == delegated == []
    info = element_selector._load_element_info(26)
    assert calls == delegated == [26]
    assert info["name"] == "Iron" and info["atomic_weight"] == 55.845
    assert info["symbol"] == "Fe"
    core_element.cache_clear()  # Do not cache the test stub.


def test_missing_optional_element_details_are_nonfatal(monkeypatch):
    monkeypatch.setattr(element_selector, "missing_modules", lambda extra: ("mendeleev",))
    assert element_selector._load_element_info(26) is None

    # An unavailable optional package should never queue background work.
    loader = element_selector._ElementInfoLoader()
    loader.request(26)
    assert loader._pending == set()
