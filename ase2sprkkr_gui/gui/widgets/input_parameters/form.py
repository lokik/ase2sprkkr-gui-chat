"""Render guided task specifications into cohesive page, group and field views."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from ase2sprkkr.common.warnings import DataValidityError
from PyQt6.QtCore import QObject, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ase2sprkkr_gui.gui.input_parameters.bindings import InputParameterPath
from ase2sprkkr_gui.gui.input_parameters.session import InputParametersSession
from ase2sprkkr_gui.gui.input_parameters.specs.schema import (
    FieldPlacement,
    FieldRole,
    GroupSpec,
    PageSpec,
    PresentationContext,
    TaskDialogSpec,
)
from ase2sprkkr_gui.gui.style import SPACE_MD, SPACE_SM, diagnostic_color, group_panel_stylesheet
from ase2sprkkr_gui.gui.widgets.input_parameters.validation_diagnostics import (
    diagnostic_entries, diagnostics_for_paths,
)
from ase2sprkkr_gui.gui.widgets.input_parameters.parameter import EDITOR_WIDTH, ParameterEditor

LABEL_WIDTH = 245


@dataclass(eq=False)
class FieldView:
    """One rendered field and all widgets and state belonging to it."""

    placement: FieldPlacement
    editor: ParameterEditor
    label: QLabel
    page: PageView
    display_widgets: tuple[QWidget, ...]
    auxiliary_widgets: tuple[QWidget, ...] = ()
    detail_toggle: QToolButton | None = None

    @property
    def page_id(self) -> str:
        return self.page.spec.id

    def set_visible(self, visible: bool) -> None:
        for widget in self.display_widgets:
            widget.setVisible(visible)

    def set_enabled(self, enabled: bool, reason: str | None = None) -> None:
        self.editor.set_parameter_enabled(enabled, reason)
        self.label.setEnabled(enabled)
        for widget in self.auxiliary_widgets:
            widget.setEnabled(enabled)

    def set_label(self, text: str) -> None:
        self.label.setText(text)
        self.editor.setAccessibleName(text.rstrip(":"))

    def set_changed(self, changed: bool) -> None:
        font = self.label.font()
        font.setBold(changed)
        self.label.setFont(font)

    def update_tooltip(self, primary_title: str | None = None) -> None:
        tooltip = self.editor.toolTip()
        if primary_title:
            tooltip += f"\n\nPrimary location: {primary_title}"
        if self.label.toolTip() != tooltip:
            self.label.setToolTip(tooltip)

    def is_revealable(self) -> bool:
        # A collapsed detail group may be expanded; a conditionally hidden
        # field or group must remain hidden. Ignore the currently selected page.
        ancestor = self.page.scroll.widget()
        if self.detail_toggle is not None:
            return (self.detail_toggle.isVisibleTo(ancestor)
                    and all(not widget.isHidden() for widget in self.display_widgets))
        return self.editor.isVisibleTo(ancestor)

    def reveal(self, path: InputParameterPath, index: int | None) -> None:
        if self.detail_toggle is not None:
            self.detail_toggle.setChecked(True)
        content = self.page.scroll.widget()
        if content is not None and content.layout() is not None:
            content.layout().activate()
        self.page.scroll.ensureWidgetVisible(self.editor, 20, 30)
        self.editor.focus_for_history(path, index)

@dataclass(eq=False)
class GroupView:
    """Rendered group and its optional dynamic presentation."""

    spec: GroupSpec
    widget: QGroupBox
    toggle: QToolButton | None = None
    note: QLabel | None = None

    def apply_presentation(self, context: PresentationContext) -> None:
        if self.spec.visible_when:
            self.widget.setVisible(bool(self.spec.visible_when(context)))
        if self.spec.title_when:
            (self.widget.setTitle if self.toggle is None else self.toggle.setText)(
                self.spec.title_when(context)
            )
        if self.spec.note_when:
            self.note.setText(self.spec.note_when(context))


@dataclass(eq=False)
class PageView:
    """Rendered page and its scroll area."""

    spec: PageSpec
    scroll: QScrollArea


class GuidedFormRenderer(QObject):
    """Own the anatomy, presentation state and validation state of a form."""

    statusChanged = pyqtSignal(bool)  # whether the model changed

    def __init__(
        self,
        session: InputParametersSession,
        spec: TaskDialogSpec,
        pages: QStackedWidget,
        *,
        atoms: Any = None,
        select_page: Callable[[str], None],
    ) -> None:
        super().__init__(pages)
        self.session = session
        self.spec = spec
        self.pages_widget = pages
        self.atoms = atoms
        self._select_page = select_page
        self.primary_pages = spec.primary_pages()
        self._page_titles = {page.id: page.title for page in spec.pages}
        self._group_views: list[GroupView] = []
        self.field_views: list[FieldView] = []
        self._views_by_path: dict[InputParameterPath, list[FieldView]] = defaultdict(list)
        self._group_notes: dict[str, QLabel] = {}

        self._validate_paths()
        for page in spec.pages:
            self._add_page(page)
        self.session.parametersReplaced.connect(self.apply_presentation)
        self.apply_presentation(emit=False)

    @property
    def errors(self) -> dict[InputParameterPath, str]:
        errors = {}
        for path, _view, message in self._error_entries():
            errors.setdefault(path, message)
        return errors

    @property
    def editor_diagnostics(self):
        return tuple(DataValidityError(f"{'.'.join(path)}: {message}", path=path)
                     for path, message in self.errors.items())

    def update_diagnostics(self, issues):
        entries = diagnostic_entries(issues)
        by_path = {
            path: diagnostics_for_paths(entries, {path, self.session.canonical_path(path)})
            for path in self._views_by_path
        }
        for view in self.field_views:
            related = tuple(dict.fromkeys(
                [entry for path in view.placement.paths for entry in by_path[path]]
                + [entry for path in view.editor.control.diagnostic_paths
                   for entry in by_path.get(path, ()) if entry[0]]
            ))
            error = any(entry[0] for entry in related)
            color = diagnostic_color(view.label.palette(), error).name() if related else None
            style = f"color: {color}; font-weight: bold;" if color else ""
            if view.label.styleSheet() != style:
                view.label.setStyleSheet(style)
            view.editor.set_diagnostics(tuple(f"{'Error' if failed else 'Warning'}: {message}"
                                              for failed, message, _ in related),
                                        error if related else None)
            self._update_field_tooltip(view)
        return by_path

    def _error_entries(self):
        for view in self.field_views:
            if view.editor.control.isEnabled() and (message := view.editor.error):
                yield view.editor.path, view, message

    def commit_pending(self) -> bool:
        for view in self.field_views:
            view.editor.commit()
        error = next(self._error_entries(), None)
        if error is None:
            return True
        path, view, _message = error
        self._select_page(view.page_id)
        view.reveal(path, view.placement.index)
        return False

    def editors_for(self, path: InputParameterPath) -> tuple[ParameterEditor, ...]:
        return tuple(view.editor for view in self._views_by_path.get(path, ()))

    def views_for(self, path: InputParameterPath) -> tuple[FieldView, ...]:
        return tuple(self._views_by_path.get(path, ()))

    def group_note(self, group_id: str) -> QLabel:
        return self._group_notes[group_id]

    def _validate_paths(self) -> None:
        """Reject specifications referring to options absent from the task."""
        for path in self.primary_pages:
            try:
                self.session.option(path)
            except (AttributeError, KeyError) as exc:
                raise ValueError(
                    "The guided-dialog specification refers to missing parameter "
                    f"{'.'.join(path)}."
                ) from exc

    def _add_page(self, spec: PageSpec) -> None:
        scroll = QScrollArea(self.pages_widget)
        scroll.setWidgetResizable(True)
        page = PageView(spec, scroll)
        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(SPACE_SM, SPACE_SM, SPACE_SM, SPACE_SM)
        layout.setSpacing(SPACE_MD)
        for group_spec in spec.groups:
            group = self._add_group(page, group_spec, content)
            self._group_views.append(group)
            layout.addWidget(group.widget)
        layout.addStretch(1)
        scroll.setWidget(content)
        self.pages_widget.addWidget(scroll)

    def _add_group(
        self,
        page: PageView,
        spec: GroupSpec,
        parent: QWidget,
    ) -> GroupView:
        group_widget = QGroupBox("" if spec.collapsed else spec.title, parent)
        if spec.id:
            group_widget.setObjectName(spec.id)
        group_widget.setStyleSheet(
            group_panel_stylesheet(
                self.pages_widget.palette(), QColor(page.spec.color)
            )
        )
        group_layout = QVBoxLayout(group_widget)
        fields = QWidget(group_widget)
        grid = QGridLayout(fields)
        grid.setContentsMargins(0, 0, 0, 0)
        toggle = self._create_toggle(spec, group_widget, fields)
        if toggle is not None:
            group_layout.addWidget(toggle)
        group_layout.addWidget(fields)

        paired = spec.layout == "paired"
        grid.setColumnMinimumWidth(0, EDITOR_WIDTH if paired else LABEL_WIDTH)
        grid.setColumnMinimumWidth(1, EDITOR_WIDTH)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 0)
        grid.setColumnStretch(2, 1)
        grid.setHorizontalSpacing(SPACE_MD)
        grid.setVerticalSpacing(SPACE_SM)

        group = GroupView(spec, group_widget, toggle=toggle)
        for row, placement in enumerate(spec.fields):
            self._add_field(
                page,
                group,
                fields,
                grid,
                2 * (row // 2) if paired else row,
                placement,
                column=row % 2 if paired else None,
            )

        if spec.note or spec.note_when:
            note = QLabel(spec.note or "", fields)
            note.setWordWrap(True)
            grid.addWidget(note, len(spec.fields), 0, 1, 3)
            group.note = note
            if spec.id:
                self._group_notes[spec.id] = note
        return group

    @staticmethod
    def _create_toggle(
        spec: GroupSpec,
        parent: QWidget,
        fields: QWidget,
    ) -> QToolButton | None:
        if not spec.collapsed:
            return None
        toggle = QToolButton(parent)
        toggle.setText(spec.title)
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        toggle.setAutoRaise(True)
        toggle.toggled.connect(fields.setVisible)
        toggle.toggled.connect(
            lambda checked: toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        )
        fields.hide()
        return toggle

    def _add_field(
        self,
        page: PageView,
        group: GroupView,
        parent: QWidget,
        grid: QGridLayout,
        row: int,
        placement: FieldPlacement,
        *,
        column: int | None,
    ) -> FieldView:
        editor = ParameterEditor(
            self.session,
            placement,
            page.spec.id,
            atoms=self.atoms,
            parent=parent,
        )
        label = QLabel(placement.label, parent)
        label.setFixedWidth(LABEL_WIDTH)
        label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        display_widgets: list[QWidget]
        auxiliary: list[QWidget] = []
        block_layout: QVBoxLayout | None = None

        if column is not None:
            label.setFixedWidth(EDITOR_WIDTH)
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(label, row, column)
            grid.addWidget(editor, row + 1, column, alignment=Qt.AlignmentFlag.AlignTop)
            display_widgets = [label, editor]
        elif editor.full_width:
            block = QWidget(parent)
            block_layout = QVBoxLayout(block)
            block_layout.setContentsMargins(0, 0, 0, 0)
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            block_layout.addWidget(label)
            block_layout.addWidget(editor)
            grid.addWidget(block, row, 0, 1, 3)
            display_widgets = [block]
        else:
            grid.addWidget(label, row, 0)
            grid.addWidget(editor, row, 1)
            display_widgets = [label, editor]

        if placement.role is FieldRole.MIRROR:
            primary_id = self.primary_pages[placement.path]
            primary_title = self._page_titles[primary_id]
            link_color = self.pages_widget.palette().highlight().color().name()
            details = QLabel(
                f'<a style="color: {link_color};" href="{primary_id}">{primary_title}</a>',
                parent,
            )
            details.setTextFormat(Qt.TextFormat.RichText)
            details.setWordWrap(True)
            details.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            details.setOpenExternalLinks(False)
            details.setToolTip(f"Open the primary {primary_title} setting")
            details.linkActivated.connect(self._select_page)
            if block_layout is not None:
                block_layout.addWidget(details)
            else:
                grid.addWidget(
                    details,
                    row,
                    2,
                    alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                )
            auxiliary.append(details)
            if block_layout is None:
                display_widgets.append(details)

        view = FieldView(
            placement,
            editor,
            label,
            page,
            tuple(display_widgets),
            tuple(auxiliary),
            group.toggle,
        )
        editor.validationChanged.connect(
            lambda _path, _page_id, _message, source=view:
            self._editor_validation_changed(source)
        )
        editor.setAccessibleName(placement.label.rstrip(":"))
        self.field_views.append(view)
        for path in placement.paths:
            self._views_by_path[path].append(view)
        return view

    def _update_field_tooltip(self, view: FieldView) -> None:
        placement = view.placement
        view.update_tooltip(
            self._page_titles[self.primary_pages[placement.path]]
            if placement.role is FieldRole.MIRROR else None
        )

    def _editor_validation_changed(self, view: FieldView) -> None:
        self._update_field_tooltip(view)
        self.statusChanged.emit(False)

    def apply_presentation(self, *, emit: bool = True) -> None:
        """Apply rules to views without mutating parameters or undo history."""
        context = PresentationContext(self.session.working_parameters, self.atoms)
        for group in self._group_views:
            group.apply_presentation(context)

        for view in self.field_views:
            placement = view.placement
            if placement.visible_when:
                view.set_visible(bool(placement.visible_when(context)))
            options = (self.session.option(path) for path in placement.paths)
            active = [option for option in options if option.is_allowed()]
            editable = any(not option.is_fixed() for option in active)
            enabled = editable and (not placement.enabled_when or placement.enabled_when(context))
            reason = None
            if not active:
                reason = "This parameter is inactive in the current configuration."
            elif not editable:
                reason = "This parameter has a fixed value."
            elif not enabled and placement.disabled_reason_when:
                reason = placement.disabled_reason_when(context)
            if not enabled and view.editor.control.isEnabled():
                with QSignalBlocker(view.editor):
                    view.editor.refresh()
            view.set_enabled(enabled, reason)
            if placement.label_when:
                view.set_label(placement.label_when(context))
            self._update_field_tooltip(view)

        if emit:
            self.statusChanged.emit(True)

    def update_changed(self, changed: set[InputParameterPath]) -> None:
        for view in self.field_views:
            view.set_changed(any(path in changed for path in view.placement.paths))

    def history_view(
        self,
        paths,
        source_page: str | None,
        field_indices,
        *,
        visible_only: bool = False,
    ) -> tuple[FieldView, InputParameterPath, int | None] | None:
        for path in paths:
            views = self._views_by_path.get(path, ())
            if visible_only:
                views = [view for view in views if view.is_revealable()]
            if not views:
                continue
            index = field_indices.get(path)
            matching = [view for view in views if view.placement.index == index]
            candidates = matching or list(views)
            view = next(
                (item for item in candidates if item.page_id == source_page),
                None,
            )
            if view is None:
                primary = self.primary_pages[path]
                view = next(
                    (item for item in candidates if item.page_id == primary),
                    candidates[0],
                )
            return view, path, index
        return None
