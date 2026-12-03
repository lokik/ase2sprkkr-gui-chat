"""GUI XAS INFO tracks completed energies from actual XRAYSPEC stdout."""
import pytest



from ase2sprkkr_gui.gui.dialogs.run_monitor import RunMonitorWindow


def loop(index):
    return (
        f" LOOP{1:2d}{index:5d} E={0.735:6.3f}{0.001:6.3f}"
        f"  IQ={1:2d}  IT={1:2d}\n"
    )


@pytest.mark.parametrize("total", [None, 180])
def test_xas_info_tab_uses_native_progress_and_completion(total):
    monitor = RunMonitorWindow(lambda cancellation: object(), task_name="XAS",
                               xas_total_points=total, autostart=False)
    assert [monitor._tabs.tabText(i) for i in range(2)] == ["INFO", "Output"]
    page = monitor._info_page
    monitor._append_output(loop(1), "stderr")
    monitor._append_output("program stopped regularly via STOP_REGULAR\n", "stdout")
    assert page.progress.isHidden()
    assert page.last_info.text() == "Preparing XAS calculation..."

    monitor._append_output("RATE-FILE : ( 7) Fe_L23.rat\n", "stdout")
    monitor._append_output("CORE QUANTUM-NUMBERS FOR IT=1: N=2 L=1\n", "stdout")
    source = loop(75)
    monitor._append_output(source[:9], "stdout")
    monitor._append_output(source[9:], "stdout")
    if total:
        assert page.progress.value() == 74
        assert page.progress.maximum() == total
        assert page.progress.format() == "%v / %m energies (%p%)"
        assert page.last_info.text() == "Calculating XAS energy 75/180..."
        from types import SimpleNamespace
        from ase2sprkkr_gui.gui.application.saved_output import SavedOutput
        from ase2sprkkr_gui.gui.dialogs.run_results import CompletedResultWindow
        parameters = SimpleNamespace(ENERGY=SimpleNamespace(NE=lambda: total))
        result = SimpleNamespace(task_name="XAS", input_parameters=parameters, output_values={}, result_values={})
        reopened = CompletedResultWindow(result, saved_output=SavedOutput(text=source))
        assert not reopened._info_page.progress.isHidden()
        assert reopened._info_page.progress.maximum() == total
        assert reopened._info_page.progress.value() == page.progress.value()
        assert reopened._info_page.last_info.text() == page.last_info.text()
        reopened.close()
    else:
        assert page.progress.isHidden()
    assert "Core shell: n=2, l=1, atom type 1" in page.events.toPlainText()
    monitor._append_output(" X-RAY ABSORPTION-RATE CALCULATED FOR  180 ENERGY-POINTS   >>> FEIERABEND\n", "stdout")
    assert page.progress.value() == page.progress.maximum() == 180
    monitor._append_output("finished in subroutine <XRAYSPEC>\n", "stdout")
    assert page.last_info.text() == "XAS calculation finished"
    monitor.close()


