"""Fit must include the on-screen diameters of atom markers, not only centres."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ase2sprkkr_gui-test-matplotlib")

import numpy as np
import pytest

from ase2sprkkr_gui.gui.widgets.structures.embedding_preview import EmbeddingPreview


def _set_atoms(preview, sizes, widths):
    preview.set_points(
        [[0., 0., 0.], [10., 0., 0.]],
        ["red", "blue"], sizes,
        cell_corners=np.empty((0, 3)),
        widths=widths, bulk_mask=[True, False],
    )


def _assert_markers_inside_canvas(preview):
    """Marker radius includes half the scatter linewidth."""
    preview.canvas.draw()
    projected, _ = preview.project(preview._positions)
    centres = preview.axes.transData.transform(projected)
    radii = (
        np.sqrt(preview._sizes) + preview._widths
    ) / 2 * preview.figure.dpi / 72.
    bbox = preview.axes.bbox
    assert np.all(centres[:, 0] - radii >= bbox.x0 - 1)
    assert np.all(centres[:, 0] + radii <= bbox.x1 + 1)
    assert np.all(centres[:, 1] - radii >= bbox.y0 - 1)
    assert np.all(centres[:, 1] + radii <= bbox.y1 + 1)


def test_fit_includes_large_atom_diameters_and_selected_outlines():
    preview = EmbeddingPreview(controls_on_right=True, show_bulk_opacity=True)
    slider = preview.bulk_opacity_slider
    assert slider.value() == 100
    controls = preview.layout().itemAt(1).layout()
    assert controls.indexOf(slider) > controls.indexOf(preview.fit_button)
    preview.canvas.resize(400, 280)
    preview.set_view(90, -90)  # project the two atoms along the x axis

    _set_atoms(preview, [36., 36.], [0.5, 0.5])
    small_span = np.ptp(preview.axes.get_xlim())
    assert preview._fit_padding() == 28.

    _set_atoms(preview, [36., 6400.], [0.5, 5.])
    large_span = np.ptp(preview.axes.get_xlim())
    assert large_span > small_span
    px_per_point = preview.figure.dpi / (
        72. * max(preview.canvas.devicePixelRatioF(), 1.)
    )
    assert preview._fit_padding() == pytest.approx(
        max(28., (80. + 5.) / 2 * px_per_point + 8.)
    )
    _assert_markers_inside_canvas(preview)

    # Fit restores visibility after a zoom/pan without altering the view angle.
    preview._zoom_factor = 2.
    slider.setValue(30)
    assert preview._zoom_factor == 2.
    for opacity in (30, 0):
        slider.setValue(opacity)
        expected = np.where(preview._bulk_mask[preview._point_order], opacity / 100, 1.)
        np.testing.assert_allclose(preview._scatter.get_facecolors()[:, 3], expected)
        np.testing.assert_allclose(preview._scatter.get_edgecolors()[:, 3], expected)
    slider.setValue(100)
    preview._pan[:] = [2., 1.]
    preview._apply_limits()
    preview.fit_button.click()
    assert preview._zoom_factor == 1.
    np.testing.assert_array_equal(preview._pan, [0., 0.])
    _assert_markers_inside_canvas(preview)
    from PyQt6.QtWidgets import QApplication

    preview.bulk_opacity_slider.setValue(35)
    fullscreen = preview._fullscreen_copy()
    assert fullscreen.bulk_opacity_slider.value() == 35
    assert fullscreen.bulk_opacity_label.text() == "Bulk opacity: 35%"
    np.testing.assert_array_equal(fullscreen._bulk_mask, [True, False])
    expected = np.where(fullscreen._bulk_mask[fullscreen._point_order], .35, 1.)
    np.testing.assert_allclose(fullscreen._scatter.get_facecolors()[:, 3], expected)
    np.testing.assert_allclose(fullscreen._scatter.get_edgecolors()[:, 3], expected)
    assert not fullscreen.canvas._fullscreen_enabled
    fullscreen.bulk_opacity_slider.setValue(10)
    assert preview.bulk_opacity_slider.value() == 35
    # A hidden widget can defer resizeEvent; Fit must use the figure size
    # actually being rendered rather than the pending Qt widget dimensions.
    fullscreen.canvas.resize(440, 260)
    fullscreen._fit()
    assert fullscreen._fit_padding() == pytest.approx(preview._fit_padding())
    _assert_markers_inside_canvas(fullscreen)

    # Once visible, resizing the widget must refit automatically.
    fullscreen.show()
    QApplication.processEvents()
    fullscreen.resize(600, 300)
    QApplication.processEvents()
    _assert_markers_inside_canvas(fullscreen)
    fullscreen.close()
    preview.close()
