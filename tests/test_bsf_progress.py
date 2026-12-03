"""Monitor wiring for native text/progress parsers; parser semantics live in ASE2SPRKKR."""
import pytest

from ase2sprkkr_gui.gui.dialogs.run_monitor import RunMonitorWindow


STOP = "program stopped regularly via STOP_REGULAR\n"


@pytest.mark.parametrize("task, stdout, milestone, event, progress", [
    ("DOS", "13/300 done.\n14/300 done.\n", "14/300 done.", None, (14, 300)),
    ("BSFEK", "MPI calculation with NPROCS = 4\nE(k)-relation mode for:\n"
     "with  NE =  200  NK =  297\n"
     "IE= 151 E= -0.8079 0.0010 all matrices set up - enter k-loop\n"
     "IE= 175 E= -0.9020 0.0010 all matrices set up - enter k-loop\n",
     "energy loop 25/50", "NE=200", (24, 50)),
    ("BSFKK", "constant E mode for:\nfixed energy 0.125439 0.000000\n"
     "NK1 = 60 K1 = (1 0 0)\nNK2 = 60 K2 = (0 1 0)\n"
     "IE= 1 E= 0.1254 0.0000 all matrices set up - enter k-loop\n"
     "WARNING <BLOCHBSF>: Spectral function negative\n"
     "finished in subroutine <BLOCHSF>\n", "finished", "60 × 60", None),
    ("ARPES", "lattice constant      :     4.6298300\n"
     "vacuum-wavevector of the photonfield:   0.00000000   0.00000000   0.00611428\n"
     "stookes-vector    of the photonfield  0.10000E+01  100.000%    0.000%    0.000%\n"
     + STOP, "ARPES calculation finished", "Photon wavevector", None),
    ("SPLEED", "i(e)-diagram\n\n"
     + "".join(f"{e:12.5E}  {i:12.5E}\n".replace("E", "D")
               for e, i in [(11., 2.), (12., 3.)])
     + "end of table\n" + STOP, "SPLEED calculation finished", "SPLEED i(e)-diagram: 2 points read", None),
    ("JXC", "  number of TAU(I,J)'s to be calculated: 89\n"
     "results written to file:Fe_JXC_XCPLTEN_Jij.dat\n",
     "JXC results written", "Calculating 89 TAU(I,J) pairs", None),
])
def test_native_monitor_routes_parser_events_and_progress(task, stdout, milestone, event, progress):
    window = RunMonitorWindow(lambda _: object(), task_name=task, autostart=False)
    assert [window._tabs.tabText(i) for i in range(2)] == ["INFO", "Output"]
    page = window._info_page
    assert page.progress.isHidden()
    if task != "DOS":
        initial = page.last_info.text()
        window._append_output(stdout, "stderr")
        assert page.last_info.text() == initial
        assert page.progress.isHidden()
    stream = "out" if task == "DOS" else "stdout"
    window._append_output(stdout[:11], stream)
    if task == "DOS":
        assert page.last_info.text() == "Preparing DOS calculation..."
    window._append_output(stdout[11:], stream)
    assert milestone in page.last_info.text()
    if event is not None:
        assert event in page.events.toPlainText()
    assert page.progress.isHidden() is (progress is None)
    if progress is not None:
        assert (page.progress.value(), page.progress.maximum()) == progress
    if task == "DOS":
        assert window._output.toPlainText() == stdout
    else:
        assert stdout.strip() in window._output.toPlainText().strip()
    last = page.last_info.text()
    window._append_output("15/300 done.\n" if task == "DOS" else stdout, "stderr")
    assert page.last_info.text() == last
    if progress is not None:
        assert (page.progress.value(), page.progress.maximum()) == progress
    if task == "ARPES":
        assert "Stokes vector" in page.events.toPlainText()
        assert "100%" in page.events.toPlainText()
    if task == "SPLEED":
        assert "%" not in page.events.toPlainText()
    window.close()
