"""Rendering and inheritance of the packaged SPR-KKR application icon."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from ase2sprkkr_gui.gui.misc.icons import application_icon
from ase2sprkkr_gui.gui.misc.resources import icon_path
from ase2sprkkr_gui.main import GuiApplication


def test_gui_application_icon_is_inherited_by_workflow_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    previous_icon = app.windowIcon()
    previous_name = app.applicationName()
    app.setWindowIcon(QIcon())
    try:
        gui = GuiApplication(recent_files_path=tmp_path / "recent.json")
        assert app.applicationName() == "Ase2sprkkr"
        assert not app.windowIcon().isNull()
        window = gui.create_workflow_window()
        icon = window.windowIcon()
        assert not icon.isNull()
        assert icon_path("sprkkr-orbital.svg").is_file()
        for rendered in (application_icon(), icon):
            for size in (16, 32, 64, 128):
                image = rendered.pixmap(size, size)
                assert not image.isNull()
                assert (image.width(), image.height()) == (size, size)
    finally:
        app.setWindowIcon(previous_icon)
        app.setApplicationName(previous_name)


