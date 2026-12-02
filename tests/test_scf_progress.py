"""SCF live INFO monitoring from the native ERR/EF output stream."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QTabWidget

from ase2sprkkr_gui.gui.dialogs.run_calculation import SprkkrRunWindow
from ase2sprkkr_gui.gui.dialogs.scf_progress import (
    ScfProgressTracker,
    scf_tolerance_from_parameters,
)


def _native_line(
    number=6, fermi="0.76199", field="0.208E-01", potential="0.211E-02"
):
    return (
        f" {number} ERR {potential} {field} EF {fermi} "
        "0.00307 D 14.537 M 2.1740 0.0536\n"
    )


def _completed_line(*args, **kwargs):
    return _native_line(*args, **kwargs) + (
        " ETOT -42.5 SCF - cycle not converged - continue\n"
    )




def test_scf_parser_supports_fortran_exponents_and_stream_fragments():
    tracker = ScfProgressTracker()
    assert not tracker.feed(_completed_line(1), "stderr")
    assert not tracker.iterations
    line = _native_line(1, "0.76199D+00", "0.208D-01")
    assert not tracker.feed(line[:12], "out")
    assert not tracker.feed(line[12:], "out")
    assert not tracker.iterations
    assert tracker.feed(" ETOT -42.5 SCF - cycle not converged - continue\n", "out")
    assert tracker.iterations[0].iteration == 1
    assert tracker.iterations[0].fermi_energy == 0.76199
    assert tracker.iterations[0].convergence_error == 0.0208
    assert tracker.last_info_line.startswith("Iteration")
    assert not tracker.feed("Iteration     1 error 2.11e-3 spin moment: 0.1\n", "info")
    assert len(tracker.iterations) == 1
    assert tracker.feed(_completed_line(1, "0.9"), "out")
    assert [(x.iteration, x.fermi_energy) for x in tracker.iterations] == [(1, 0.9)]
    assert tracker.feed(_completed_line(2, "0.8"), "out")
    assert [x.iteration for x in tracker.iterations] == [1, 2]
    assert tracker.feed(_completed_line(1, "0.7"), "out")
    assert [x.iteration for x in tracker.iterations] == [1]


def test_scf_run_has_info_page_and_raw_output_is_preserved():
    app = QApplication.instance() or QApplication([])
    parameters = SimpleNamespace(task_name="SCF", SCF=SimpleNamespace(TOL=lambda: 1e-6))
    window = SprkkrRunWindow(SimpleNamespace(directory="/tmp/scf", input_parameters=parameters))
    assert isinstance(window._tabs, QTabWidget)
    assert [window._tabs.tabText(i) for i in range(2)] == ["INFO", "Output"]
    assert window._tabs.currentIndex() == 0

    progress = window._info_page
    assert progress.tracker.target_error == 1e-6
    assert progress.last_info.text() == "Preparing first iteration..."
    assert list(progress.target_line.get_ydata()) == [1e-6, 1e-6]
    low, high = progress.error_axis.get_ylim()
    assert low < 1e-6 < high
    window._append_output(_completed_line(6), "out")
    assert window._output.toPlainText().strip() == _completed_line(6).strip()
    assert progress.tracker.iterations[0].fermi_energy == 0.76199
    assert "Iteration" in progress.last_info.text()
    assert "RMS(V)" in progress.last_info.text()
    assert "RMS(B)" in progress.last_info.text()
    progress._redraw()
    assert list(progress.fermi_line.get_xdata()) == [6]
    assert list(progress.error_line.get_ydata()) == [0.00211]
    assert list(progress.b_error_line.get_ydata()) == [0.0208]
    legend = [text.get_text() for text in progress.error_axis.get_legend().get_texts()]
    assert "Potential RMS (V)" in legend
    assert "Field RMS (B)" in legend
    low, high = progress.error_axis.get_ylim()
    assert low < 1e-6 < high and high > 2.08e-2
    window._append_output(_completed_line(7, field="0.3E-09", potential="0.3E-09"), "out")
    progress._redraw()
    assert list(progress.error_line.get_ydata()) == [0.00211, 3e-10]
    assert list(progress.b_error_line.get_ydata()) == [0.0208, 3e-10]
    low, high = progress.error_axis.get_ylim()
    assert low < 3e-10 < 1e-6 < high
    window.close()

def test_scf_tolerance_helper_uses_effective_value_and_ignores_missing():
    parameters = SimpleNamespace(SCF=SimpleNamespace(TOL=lambda: 3e-7))
    assert scf_tolerance_from_parameters(parameters) == 3e-7
    assert scf_tolerance_from_parameters(None) is None
    assert scf_tolerance_from_parameters(
        SimpleNamespace(SCF=SimpleNamespace(TOL=lambda: 0))
    ) is None



def test_saved_scf_info_reuses_input_tolerance(_qt_application):
    from ase2sprkkr_gui.gui.application.saved_output import SavedOutput
    from ase2sprkkr_gui.gui.dialogs.run_results import CompletedResultWindow

    parameters = SimpleNamespace(SCF=SimpleNamespace(TOL=lambda: 3e-7))
    result = SimpleNamespace(
        task_name="SCF", input_parameters=parameters,
        output_values={}, result_values={},
    )
    window = CompletedResultWindow(
        result, saved_output=SavedOutput(text=_completed_line(6)),
    )
    assert window._info_page.tracker.target_error == 3e-7
    assert [item.iteration for item in window._info_page.tracker.iterations] == [6]
    window.close()
