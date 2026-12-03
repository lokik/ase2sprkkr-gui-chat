"""Tests for the XBand empty-sphere parameter dialog."""
import pytest

from ase2sprkkr_gui.gui.dialogs.structures.empty_spheres import EmptySpheresDialog


@pytest.mark.parametrize("initial, expected", [
    (None, dict(min_radius=.65, max_radius=2., max_spheres=256, mesh=(24, 24, 24))),
    (dict(min_radius=.8, max_radius=1.8, max_spheres=128, mesh=(20, 22, 24)),
     dict(min_radius=.8, max_radius=1.8, max_spheres=128, mesh=(20, 22, 24))),
])
def test_empty_sphere_parameters(initial, expected):
    dialog = EmptySpheresDialog() if initial is None else EmptySpheresDialog(initial=initial)
    assert dialog.parameters() == expected
    dialog.close()
