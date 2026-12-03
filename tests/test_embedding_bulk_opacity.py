"""Bulk host opacity in the embedded-cluster structure preview."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from ase2sprkkr_gui.gui.widgets.structures.embedding_preview import EmbeddingPreview


def test_embedding_dialog_fades_host_but_not_cluster_or_selection():
    pytest.importorskip("ase2sprkkr.sprkkr.embedding_geometry")
    from ase import Atoms
    from ase2sprkkr_gui.gui.dialogs.structures.embedding import BuildEmbeddingDialog

    host = Atoms("Cu", cell=[2., 2., 2.], positions=[[0, 0, 0]], pbc=True)
    dialog = BuildEmbeddingDialog(host)
    centre = dialog.draft.center
    dialog.draft.include([centre])
    dialog._render()

    preview = dialog.global_preview
    assert preview.bulk_opacity_slider is not None
    mask = preview._bulk_mask
    assert len(mask) == len(dialog._rendered_sites)
    assert np.any(mask)
    assert not mask[dialog._rendered_sites.index(centre)]
    preview.bulk_opacity_slider.setValue(25)
    expected = np.where(mask, .25, 1.)[preview._point_order]
    np.testing.assert_allclose(preview._scatter.get_facecolors()[:, 3], expected)
    assert dialog.local_preview.bulk_opacity_slider is None
    dialog.close()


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


