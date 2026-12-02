"""Recursive Qt rendering for the Expert input-parameter tree."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from enum import IntEnum
from typing import Any

from ase2sprkkr.common.configuration_containers import Section
from ase2sprkkr.common.grammar_types import Array, SetOf, String, Table
from ase2sprkkr.common.grammar_types import Sequence as GrammarSequence
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QLabel,
    QLineEdit,
    QStyle,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from ase2sprkkr_gui.gui.input_parameters.bindings import InputParameterPath, resolve_option
from ase2sprkkr_gui.gui.input_parameters.expert_fields import ExpertFieldSpec
from ase2sprkkr_gui.gui.input_parameters.field_binding import (
    DraftFieldBinding,
    FixedArrayDraft,
    SessionFieldBinding,
    array_item_binding,
    mapping_value_binding,
    sequence_item_binding,
    sequence_value_binding,
    table_cell_binding,
)
from ase2sprkkr_gui.gui.input_parameters.session import InputParametersSession
from ase2sprkkr_gui.gui.input_parameters.specs.schema import FieldPlacement
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_runtime import ExpertTreeRuntime
from ase2sprkkr_gui.gui.widgets.input_parameters.expert_tree_structure import (
    ValueShape,
    describe_repeated,
    describe_value,
)
from ase2sprkkr_gui.gui.widgets.input_parameters.modal_editor import ExpertFieldEditorDialog
from ase2sprkkr_gui.gui.widgets.input_parameters.registry import create_editor
from ase2sprkkr_gui.gui.widgets.input_parameters.value_editor import ParameterValueEditor


class ExpertTreeRole(IntEnum):
    """Presentation-only metadata stored on ``QTreeWidgetItem`` objects."""

    CHANGED = int(Qt.ItemDataRole.UserRole)
    RELATED_PATHS = int(Qt.ItemDataRole.UserRole) + 1
    COLLAPSE = int(Qt.ItemDataRole.UserRole) + 2
    APPEND = int(Qt.ItemDataRole.UserRole) + 3


_SHAPE_UNSET = object()
_REPEATED_SHAPES = frozenset(("repeated-dict", "repeated-sequence"))


def _option_value(option: Any) -> Any:
    try:
        return option.get()
    except Exception:  # noqa: BLE001 - generated getters can fail on incomplete data.
        return None


def _all_values(option: Any) -> Any:
    try:
        return option(all_values=True)
    except Exception:  # noqa: BLE001 - generated getters can fail on incomplete data.
        return None


class ExpertTreeRenderer:
    """Build and update the concrete Qt tree for Expert parameter values."""

    def __init__(
        self,
        tree: QTreeWidget,
        session: InputParametersSession,
        runtime: ExpertTreeRuntime,
        *,
        atoms: Any = None,
        parent: QWidget | None = None,
    ) -> None:
        self.tree = tree
        self.session = session
        self.runtime = runtime
        self.atoms = atoms
        self.parent = parent
        self._field_specs: dict[InputParameterPath, ExpertFieldSpec] = {}
        self._suppressed_paths: frozenset[InputParameterPath] = frozenset()

    @property
    def parameters(self) -> Any:
        return self.session.working_parameters

    def build(
        self,
        field_specs: dict[InputParameterPath, ExpertFieldSpec],
        suppressed_paths: frozenset[InputParameterPath],
    ) -> None:
        self._field_specs = field_specs
        self._suppressed_paths = suppressed_paths
        self._build_section(self.parameters)

    def option_shape(
        self,
        option: Any,
        spec: ExpertFieldSpec | None,
    ) -> ValueShape | None:
        if spec is not None and spec.small_editor is None:
            return ValueShape("leaf", spec.editor)
        inline_editor = spec.small_editor if spec is not None else "auto"
        if option._definition.is_repeated:
            return describe_repeated(
                option._definition.type,
                _all_values(option),
                is_dict=option._definition.is_repeated.is_dict,
                default_value=option.default_value,
                editor=inline_editor,
            )
        return describe_value(
            option._definition.grammar_type,
            _option_value(option),
            inline_editor,
        )

    def render_option(
        self,
        option: Any,
        path: InputParameterPath,
        parent: QTreeWidgetItem | None,
        *,
        shape: ValueShape | None,
        item: QTreeWidgetItem | None = None,
        spec: ExpertFieldSpec | None = None,
    ) -> QTreeWidgetItem:
        placement = (
            spec.placement(path, option.name, editor=spec.small_editor)
            if spec else FieldPlacement(path, option.name)
        )
        type_label = (spec.type_label if spec else None) or str(option._definition.type)
        node_item = item or self._new_item(parent, placement.label, type_label, option.info)
        self._reset_row(
            node_item, placement.label, type_label, option.info, placement.related_paths,
        )
        if self._is_repeated(shape):
            self._render_repeated(option, path, placement, node_item, shape)
        else:
            binding = SessionFieldBinding(self.session, placement, "expert")
            grammar = (
                option._definition.type if spec and spec.small_editor is None
                else option._definition.grammar_type
            )
            self._render_value(
                binding, placement, grammar, node_item, path, spec=spec, shape=shape,
            )
        if spec and spec.small_editor is not None:
            self._install_full_editor(node_item, path, spec)
        self.runtime.register_option(path, node_item, shape)
        return node_item

    def apply_placement_presentation(
        self,
        editor: ParameterValueEditor,
        placement: FieldPlacement,
    ) -> None:
        text = placement.special_value_text
        if not text:
            return
        if isinstance(editor, QLineEdit):
            editor.setPlaceholderText(text)
        elif hasattr(editor, "setSpecialValueText"):
            editor.setSpecialValueText(text)

    @staticmethod
    def _is_repeated(shape: ValueShape | None) -> bool:
        return shape is not None and shape.kind in _REPEATED_SHAPES

    def _build_section(self, parent: Any, treeitem: QTreeWidgetItem | None = None) -> None:
        expert_parent = None
        for option in parent:
            if isinstance(option, Section):
                info = option.info
                item = QTreeWidgetItem([option.name, "", "", "", info])
                item.setToolTip(4, info)
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
                self._add_child(treeitem, item)
                self._build_section(option, item)
                continue
            path = tuple(option._get_path().split("."))
            if path in self._suppressed_paths:
                continue
            if option._definition.is_expert:
                if expert_parent is None:
                    expert_parent = QTreeWidgetItem(["expert", "", "", "", "Expert options"])
                    self._add_child(treeitem, expert_parent)
                row_parent = expert_parent
            else:
                row_parent = treeitem
            spec = self._field_specs.get(path)
            self.render_option(option, path, row_parent, spec=spec,
                               shape=self.option_shape(option, spec))

    def _add_child(self, parent: QTreeWidgetItem | None, item: QTreeWidgetItem) -> None:
        if parent is None:
            self.tree.addTopLevelItem(item)
        else:
            parent.addChild(item)

    def _new_item(
        self,
        parent: QTreeWidgetItem | None,
        label: str,
        type_label: str = "",
        comment: str = "",
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem([label, type_label, "", "", comment])
        self._add_child(parent, item)
        return item

    @staticmethod
    def _reset_row(
        item: QTreeWidgetItem,
        label: str,
        type_label: str,
        comment: str,
        related: tuple[InputParameterPath, ...] = (),
    ) -> None:
        item.setText(0, label)
        item.setText(1, type_label)
        item.setText(4, comment)
        item.setToolTip(1, type_label)
        item.setToolTip(4, comment)
        item.setData(0, ExpertTreeRole.RELATED_PATHS, related)

    def _render_value(
        self,
        binding: Any,
        placement: FieldPlacement,
        grammar: Any,
        item: QTreeWidgetItem,
        path: InputParameterPath,
        *,
        spec: ExpertFieldSpec | None = None,
        append: bool = True,
        shape: ValueShape | None | object = _SHAPE_UNSET,
    ) -> None:
        if isinstance(binding, DraftFieldBinding):
            self._install_editor(item, binding, placement, spec=spec)
            return

        if shape is _SHAPE_UNSET:
            value = binding.model_value_from(binding.parameters)
            shape = describe_value(
                grammar,
                value,
                placement.editor,
                allow_append=append,
            )

        if shape is None or shape.kind in ("leaf", "sequence-leaf"):
            self._install_editor(item, binding, placement, spec=spec)
            return
        if shape.kind == "array":
            self._render_array(binding, placement, grammar, item, path, shape)
            return
        if shape.kind == "sequence":
            self._render_sequence(binding, placement, grammar, item, path, shape)
            return
        if shape.kind == "table":
            self._render_table(binding, grammar, item, path, shape)
            return
        raise RuntimeError(f"Unsupported Expert tree value shape: {shape.kind}")

    def _render_array(
        self,
        binding: Any,
        placement: FieldPlacement,
        grammar: Any,
        item: QTreeWidgetItem,
        path: InputParameterPath,
        shape: ValueShape,
    ) -> None:
        self._install_editor(item, binding, placement)
        self._render_array_children(binding, placement, grammar, item, path, shape=shape)

    def _render_sequence(
        self,
        binding: Any,
        placement: FieldPlacement,
        grammar: GrammarSequence,
        item: QTreeWidgetItem,
        path: InputParameterPath,
        shape: ValueShape,
    ) -> None:
        self._install_editor(item, binding, placement)
        self._clear_children(item)
        names = grammar.names
        labels = [f"[{i}]" for i in range(len(grammar.types))]
        if isinstance(names, Mapping):
            for name, index in names.items():
                if isinstance(index, int) and 0 <= index < len(labels):
                    labels[index] = str(name)
        for index, (subtype, child_shape) in enumerate(zip(grammar.types, shape.detail)):
            child_placement = FieldPlacement(path, labels[index])
            child_binding = sequence_item_binding(
                binding,
                index,
                child_placement,
                value_type=subtype,
                allows_unset=False,
            )
            child = self._new_item(item, labels[index], str(subtype))
            self._render_value(
                child_binding,
                child_placement,
                subtype,
                child,
                path,
                shape=child_shape,
            )

    def _render_table(
        self,
        binding: Any,
        grammar: Table,
        item: QTreeWidgetItem,
        path: InputParameterPath,
        shape: ValueShape,
    ) -> None:
        self._clear_children(item)
        detail = shape.detail
        self._set_value_label(item, "<Data>" if detail == "opaque" else "<Table>")
        if detail is None or detail == "opaque" or len(detail) != 3:
            return

        _, names, rows = detail
        types = grammar.sequence.types
        labels = names or grammar.names or ()
        for row, row_shapes in enumerate(rows):
            row_item = self._new_item(item, f"[{row}]", "row")
            for index, cell_shape in enumerate(row_shapes):
                column = names[index] if names else index
                label = str(labels[index]) if index < len(labels) else f"[{index}]"
                subtype = types[index] if index < len(types) else String()
                cell_placement = FieldPlacement(path, label)
                cell_binding = table_cell_binding(
                    binding, row, column, cell_placement, value_type=subtype,
                )
                cell = self._new_item(row_item, label, str(subtype))
                self._render_value(
                    cell_binding, cell_placement, subtype, cell, path, shape=cell_shape,
                )

    def _render_repeated(
        self,
        option: Any,
        path: InputParameterPath,
        placement: FieldPlacement,
        item: QTreeWidgetItem,
        shape: ValueShape,
    ) -> None:
        root = SessionFieldBinding(self.session, placement, "expert")
        grammar = option._definition.type
        self._clear_children(item)
        if shape.kind == "repeated-dict":
            (_, default_shape), *entries = shape.detail
            default = mapping_value_binding(
                root,
                "def",
                placement,
                value_type=grammar,
                default=option.default_value,
                allows_unset=True,
            )
            if isinstance(grammar, Array) and grammar.array_access:
                whole_placement = replace(placement, editor="text")
                self._install_editor(item, default, whole_placement)
            else:
                self._render_value(
                    default,
                    placement,
                    grammar,
                    item,
                    path,
                    append=False,
                    shape=default_shape,
                )
            if isinstance(grammar, Array) and grammar.array_access:
                group = self._new_item(
                    item,
                    "Default items",
                    str(grammar.type),
                    "Items of the default value",
                )
                self._render_array_children(
                    default,
                    placement,
                    grammar,
                    group,
                    path,
                    shape=default_shape,
                )
                group.setData(0, ExpertTreeRole.COLLAPSE, True)
            for key, child_shape in entries:
                child_placement = FieldPlacement(path, f"[{key}]", editor=placement.editor)
                binding = mapping_value_binding(
                    root,
                    key,
                    child_placement,
                    value_type=grammar,
                    default=option.default_value,
                    allows_unset=True,
                )
                child = self._new_item(item, child_placement.label, str(grammar))
                if isinstance(grammar, Array) and grammar.array_access:
                    child.setData(0, ExpertTreeRole.COLLAPSE, True)
                    whole_placement = replace(child_placement, editor="text")
                    self._install_editor(child, binding, whole_placement)
                    self._render_array_children(
                        binding,
                        child_placement,
                        grammar,
                        child,
                        path,
                        shape=child_shape,
                    )
                else:
                    self._render_value(
                        binding,
                        child_placement,
                        grammar,
                        child,
                        path,
                        shape=child_shape,
                    )
                self._install_action(
                    child,
                    "Remove repeated value",
                    f"Remove repeated value {key}",
                    lambda current=binding: current.set_value(None),
                    remove=True,
                )
            numeric = [key for key, _ in entries if isinstance(key, int)]
            next_key = max(numeric, default=0) + 1
            append_placement = FieldPlacement(
                path,
                f"[{next_key}]",
                editor=(
                    "text"
                    if isinstance(grammar, (Array, SetOf))
                    else placement.editor
                ),
                special_value_text="Add value…",
            )
            append_binding = mapping_value_binding(
                root,
                next_key,
                append_placement,
                value_type=grammar,
                allows_unset=False,
                allow_empty=True,
            )
            append_item = self._new_item(
                item,
                append_placement.label,
                str(grammar),
                "Add numbered value",
            )
            append_item.setData(0, ExpertTreeRole.APPEND, True)
            self._install_editor(append_item, append_binding, append_placement)
            if isinstance(grammar, Array) and grammar.array_access:
                self._render_array_children(
                    append_binding,
                    append_placement,
                    grammar,
                    append_item,
                    path,
                )
        else:
            sequence = shape.detail
            summary = f"<{len(sequence)} value{'s' if len(sequence) != 1 else ''}>"
            self._set_value_label(item, summary)
            for index, occurrence_shape in enumerate(sequence):
                self._render_sequence_occurrence(
                    root,
                    grammar,
                    path,
                    item,
                    index,
                    shape=occurrence_shape,
                    append=False,
                )
            self._render_sequence_occurrence(
                root,
                grammar,
                path,
                item,
                len(sequence),
                shape=None,
                append=True,
            )

    def _render_array_children(
        self,
        binding: Any,
        placement: FieldPlacement,
        grammar: Any,
        item: QTreeWidgetItem,
        path: InputParameterPath,
        *,
        shape: ValueShape | None = None,
    ) -> None:
        self._clear_children(item)
        if shape is None:
            shape = describe_value(grammar, binding.model_value_from(binding.parameters),
                                   allow_append=False)
        if shape is None or shape.kind != "array":
            raise RuntimeError("Array child rendering requires an array ValueShape")

        display_length, _fixed, can_append, incomplete, child_shapes = shape.detail
        draft = (FixedArrayDraft(binding, grammar.min_length,
                                 binding.model_value_from(binding.parameters))
                 if incomplete else None)
        for index, child_shape in enumerate(child_shapes):
            child_placement = FieldPlacement(path, f"[{index}]")
            child_binding = (
                DraftFieldBinding(binding, draft, index, child_placement)
                if draft is not None
                else array_item_binding(
                    binding,
                    index,
                    child_placement,
                    allows_unset=False,
                )
            )
            child = self._new_item(item, child_placement.label, str(grammar.type))
            self._render_value(
                child_binding, child_placement, grammar.type, child, path, shape=child_shape,
            )
        if can_append:
            index = display_length
            child_placement = FieldPlacement(
                path,
                f"[{index}]",
                special_value_text="Append…",
            )
            child_binding = array_item_binding(
                binding,
                index,
                child_placement,
                append=True,
                allow_empty=True,
            )
            child = self._new_item(
                item,
                child_placement.label,
                str(grammar.type),
                "Append new item",
            )
            child.setData(0, ExpertTreeRole.APPEND, True)
            self._render_value(child_binding, child_placement, grammar.type, child, path)

    def _render_sequence_occurrence(
        self,
        root: Any,
        grammar: Any,
        path: InputParameterPath,
        parent: QTreeWidgetItem,
        index: int,
        *,
        shape: ValueShape | None,
        append: bool,
    ) -> None:
        label = f"[{index + 1}]"
        placement = FieldPlacement(
            path,
            label,
            special_value_text="Add value…" if append else None,
        )
        binding = sequence_value_binding(
            root,
            index,
            placement,
            value_type=grammar,
            allows_unset=not append,
            allow_empty=append,
            append=append,
            remove_on_none=not append,
        )
        item = self._new_item(
            parent,
            label,
            str(grammar),
            "Add numbered value" if append else "",
        )
        if append:
            item.setData(0, ExpertTreeRole.APPEND, True)
        if isinstance(grammar, Array) and grammar.array_access:
            whole_placement = replace(placement, editor="text")
            self._install_editor(item, binding, whole_placement)
            if not append:
                item.setData(0, ExpertTreeRole.COLLAPSE, True)
                self._render_array_children(
                    binding,
                    placement,
                    grammar,
                    item,
                    path,
                    shape=shape,
                )
        else:
            self._render_value(
                binding,
                placement,
                grammar,
                item,
                path,
                append=not append,
                shape=_SHAPE_UNSET if append else shape,
            )
        if not append:
            self._install_action(
                item,
                "Remove repeated value",
                f"Remove repeated value {index + 1}",
                lambda current=binding: current.set_value(None),
                remove=True,
            )

    def _install_editor(
        self,
        item: QTreeWidgetItem,
        binding: Any,
        placement: FieldPlacement,
        *,
        spec: ExpertFieldSpec | None = None,
    ) -> ParameterValueEditor:
        editor = self.tree.itemWidget(item, 2)
        if not isinstance(editor, ParameterValueEditor):
            editor = create_editor(binding, placement, atoms=self.atoms, parent=self.tree)
        self.runtime.install_editor(editor, item, placement)
        editor.refresh()
        self.apply_placement_presentation(editor, placement)
        if spec and spec.minimum_width:
            editor.setMinimumWidth(spec.minimum_width)
            self.tree.setColumnWidth(2, max(spec.minimum_width, self.tree.columnWidth(2)))
        return editor

    def _install_full_editor(
        self,
        item: QTreeWidgetItem,
        path: InputParameterPath,
        spec: ExpertFieldSpec,
    ) -> None:
        self._install_action(
            item,
            f"Open full editor for {'.'.join(path)}",
            f"Open full editor for {'.'.join(path)}",
            lambda p=path, s=spec: self._open_full_editor(p, s),
            icon=QStyle.StandardPixmap.SP_FileDialogDetailedView,
        )

    def _install_action(
        self,
        item: QTreeWidgetItem,
        label: str,
        tooltip: str,
        callback: Any,
        *,
        remove: bool = False,
        icon: QStyle.StandardPixmap | None = None,
    ) -> None:
        button = QToolButton(self.tree)
        button.setAutoRaise(True)
        button.setToolTip(tooltip)
        button.setAccessibleName(label)
        if icon is not None:
            button.setIcon(self.tree.style().standardIcon(icon))
        elif remove:
            button.setIcon(self.tree.style().standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton))
        else:
            button.setText(label)
        button.clicked.connect(lambda _checked=False, action=callback: action())
        self.tree.setItemWidget(item, 3, button)

    def _set_value_label(self, item: QTreeWidgetItem, text: str) -> None:
        item.setText(2, text)
        item.setToolTip(2, text)
        label = QLabel(text)
        label.setToolTip(text)
        self.runtime.set_value_widget(item, label)

    def _clear_children(self, item: QTreeWidgetItem) -> None:
        self.runtime.unregister_subtree(item, include_root=False)
        while item.childCount():
            item.removeChild(item.child(0))

    def _open_full_editor(self, path: InputParameterPath, spec: ExpertFieldSpec) -> None:
        option = resolve_option(self.parameters, path)
        dialog = ExpertFieldEditorDialog(
            self.parameters,
            path,
            spec,
            atoms=self.atoms,
            parent=self.parent,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            placement = FieldPlacement(path, option.name)
            SessionFieldBinding(self.session, placement, "expert").set_value(dialog.value)
