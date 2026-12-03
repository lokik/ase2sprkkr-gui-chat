"""Bulk host opacity in the embedded-cluster structure preview."""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from ase2sprkkr_gui.gui.widgets.structures.embedding_preview import EmbeddingPreview


def test_selected_outline_is_occluded_by_nearer_atoms():
    preview = EmbeddingPreview()
    preview.set_view(90, 0)  # Positive z is towards the viewer.
    preview.set_points(
        [[0, 0, 0], [0, 0, 1]],
        ["#b0b0b0", "#a6aeb6"], [100, 400],
        cell_corners=np.empty((0, 3)),
        outlines=["#ffcf4f", "#333a42"], widths=[3.0, 0.65],
    )
    np.testing.assert_array_equal(preview._point_order, [0, 1])
    # A selected atom behind another atom must not get a separate
    # high-zorder highlight collection drawn over the foreground atom.
    assert len(preview.axes.collections) == 1
    assert preview.axes.collections[0] is preview._scatter
    np.testing.assert_allclose(preview._scatter.get_linewidths(), [3.0, 0.65])
    preview.close()


