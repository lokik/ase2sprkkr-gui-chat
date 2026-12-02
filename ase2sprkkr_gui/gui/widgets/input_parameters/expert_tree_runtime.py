"""Runtime bookkeeping for editors installed in the Expert input tree."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6.QtWidgets import QTreeWidget, QTreeWidgetItem, QWidget

from ase2sprkkr_gui.gui.input_parameters.bindings import InputParameterPath
from ase2sprkkr_gui.gui.input_parameters.specs.schema import FieldPlacement
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_structure import ValueShape
from ase2sprkkr_gui.gui.widgets.input_parameters.value_editor import ParameterValueEditor


@dataclass(frozen=True)
class EditorRegistration:
    editor: ParameterValueEditor
    item: QTreeWidgetItem
    dependencies: frozenset[InputParameterPath]
    placement: FieldPlacement


class ExpertTreeRuntime:
    """Own live Qt-editor registries associated with one Expert tree.

    Rendering decides *what* belongs in the tree. This object tracks the
    resulting live option rows and shapes, editors, their dependencies and
    validation errors, and tears down cell widgets before rendered subtrees are
    detached from the Qt item model.
    """

    def __init__(
        self,
        tree: QTreeWidget,
        *,
        errors_changed: Callable[[tuple[str, ...]], None] | None = None,
    ) -> None:
        self.tree = tree
        self._errors_changed = errors_changed
        self._option_rows: dict[InputParameterPath, tuple[QTreeWidgetItem, ValueShape | None]] = {}
        self._option_paths: dict[int, InputParameterPath] = {}
        self._editors: dict[int, EditorRegistration] = {}
        self._errors: dict[int, tuple[str, str]] = {}

    @property
    def has_errors(self) -> bool:
        return bool(self._errors)

    @property
    def error_messages(self) -> tuple[str, ...]:
        return tuple(f"{label}: {error}" for label, error in self._errors.values())

    def option_items(self) -> tuple[tuple[InputParameterPath, QTreeWidgetItem], ...]:
        """Return a stable snapshot of currently registered option rows."""
        return tuple((path, row[0]) for path, row in self._option_rows.items())

    def option_row(self, path: InputParameterPath) -> tuple[QTreeWidgetItem, ValueShape | None] | None:
        return self._option_rows.get(path)

    def option_item(self, path: InputParameterPath) -> QTreeWidgetItem | None:
        row = self.option_row(path)
        return row[0] if row is not None else None

    def register_option(
        self,
        path: InputParameterPath,
        item: QTreeWidgetItem,
        shape: ValueShape | None = None,
    ) -> None:
        previous = self._option_rows.get(path)
        if previous is not None:
            self._remove_option(previous[0])
        self._remove_option(item)
        self._option_rows[path] = item, shape
        self._option_paths[id(item)] = path

    def set_value_widget(self, item: QTreeWidgetItem, widget: QWidget) -> None:
        """Replace a value cell and retire its editor registration immediately."""
        before = self.error_messages
        self._editors.pop(id(item), None)
        self._errors.pop(id(item), None)
        self.tree.setItemWidget(item, 2, widget)
        self._publish_errors_if_changed(before)

    def install_editor(
        self,
        editor: ParameterValueEditor,
        item: QTreeWidgetItem,
        placement: FieldPlacement,
    ) -> None:
        key = id(item)
        previous = self._editors.get(key)
        if previous is None or previous.editor is not editor:
            self.set_value_widget(item, editor)
            editor.validationChanged.connect(
                lambda message, editor_id=id(editor):
                self._editor_error(key, editor_id, message)
            )
            item.setSizeHint(2, editor.sizeHint())
        self._editors[key] = EditorRegistration(
            editor, item, frozenset((*placement.paths, *editor.dependencies)), placement,
        )

    def live_editors(self) -> tuple[EditorRegistration, ...]:
        return tuple(self._editors.values())

    def editors_depending_on(
        self,
        paths: tuple[InputParameterPath, ...],
    ) -> tuple[EditorRegistration, ...]:
        changed = set(paths)
        return tuple(
            registration for registration in self.live_editors()
            if registration.dependencies.intersection(changed)
        )

    def _editor_error(self, key: int, editor_id: int, message: str) -> None:
        registration = self._editors.get(key)
        if registration is None or id(registration.editor) != editor_id:
            return  # Qt can still deliver a signal from a retired cell widget.
        before = self.error_messages
        if message:
            self._errors[key] = (registration.item.text(0), message)
        else:
            self._errors.pop(key, None)
        self._publish_errors_if_changed(before)

    def unregister_subtree(
        self,
        item: QTreeWidgetItem,
        *,
        include_root: bool = True,
    ) -> None:
        """Unregister a subtree and remove its cell widgets from the Qt view.

        The renderer may detach the corresponding ``QTreeWidgetItem`` objects
        immediately afterwards.  Cell widgets must be removed while their
        model indexes are still valid; otherwise the view can retain widgets
        associated with detached rows.
        """
        before = self.error_messages
        self._unregister_subtree(item, include_root=include_root)
        self._publish_errors_if_changed(before)

    def clear(self) -> None:
        before = self.error_messages
        self._option_rows.clear()
        self._option_paths.clear()
        self._editors.clear()
        self._errors.clear()
        self.tree.clear()
        self._publish_errors_if_changed(before)

    def _unregister_subtree(
        self,
        item: QTreeWidgetItem,
        *,
        include_root: bool,
    ) -> None:
        for index in range(item.childCount()):
            self._unregister_subtree(item.child(index), include_root=True)
        if include_root:
            self._unregister_item(item)

    def _unregister_item(self, item: QTreeWidgetItem) -> None:
        self._editors.pop(id(item), None)
        self._errors.pop(id(item), None)
        self._remove_option(item)

        # QTreeWidget owns widgets installed with setItemWidget().  Remove them
        # while the item's model index is still valid; the renderer detaches
        # the QTreeWidgetItem only after this method returns.
        for column in range(self.tree.columnCount()):
            if self.tree.itemWidget(item, column) is not None:
                self.tree.removeItemWidget(item, column)

    def _remove_option(self, item: QTreeWidgetItem) -> None:
        path = self._option_paths.pop(id(item), None)
        if path is not None:
            self._option_rows.pop(path)

    def _publish_errors_if_changed(self, before: tuple[str, ...]) -> None:
        current = self.error_messages
        if current != before and self._errors_changed is not None:
            self._errors_changed(current)
