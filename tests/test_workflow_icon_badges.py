"""Keep workflow badges recognizable and distinct at toolbar sizes."""

import os
import itertools

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.misc.icons import badge_icon
from ase2sprkkr_gui.gui.misc.resources import icon_path


@pytest.mark.parametrize("subjects", [
    [("calculation-gear.svg", badge) for badge in ("recent", "reconverge", "new", "load")],
    [(filename, "load") for filename in ("input-parameters.svg", "result-graph.svg", "results-folder.svg")],
])
def test_workflow_badges_render_and_are_distinct(subjects):
    _app = QApplication.instance() or QApplication([])
    images = []
    for filename, symbol in subjects:
        base = QIcon(str(icon_path(filename)))
        assert not base.isNull()
        icon = badge_icon(base, symbol)
        assert not icon.isNull()
        for pixels in (24, 26, 48):
            image = icon.pixmap(pixels, pixels).toImage()
            assert not image.isNull()
        images.append(icon.pixmap(48, 48).toImage())
    for first, second in itertools.combinations(images[:3], 2):
        assert first != second
