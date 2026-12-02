from ase2sprkkr_gui.gui.misc.dialog_flow import DialogAction, chain_dialogs


def test_chain_dialogs_back_reopens_previous_step_and_passes_context():
    parent = object()
    first_results = iter(["first-result", "revised-result"])
    calls = []

    def first(*, parent):
        calls.append(("first", parent))
        return next(first_results)

    def second(previous, *, parent, back):
        calls.append(("second", previous, parent, back))
        if previous == "first-result":
            return DialogAction.BACK
        return f"{previous}-done"

    assert chain_dialogs(first, second, parent=parent) == "revised-result-done"
    assert calls == [
        ("first", parent),
        ("second", "first-result", parent, True),
        ("first", parent),
        ("second", "revised-result", parent, True),
    ]


def test_chain_dialogs_cancel_aborts_wizard():
    called = False

    def first(*, parent):
        return None

    def second(previous, *, parent, back):
        nonlocal called
        called = True
        return previous

    assert chain_dialogs(first, second) is None
    assert not called
