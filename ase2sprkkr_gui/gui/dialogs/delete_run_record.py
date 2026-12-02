"""Explicit, per-file confirmation of run history and local-file deletion."""
from __future__ import annotations

from datetime import datetime

from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob
from ase2sprkkr_gui.gui.application.run_file_deletion import (
    FileDeletionPlan,
)
from kkrunner.files.fingerprints import FileFingerprint


def _last_modified(modified_ns: int | None, *, remote: bool = False) -> str:
    """Display only the already reviewed modification date."""
    if modified_ns is None:
        return "— (remote)" if remote else "—"
    return datetime.fromtimestamp(modified_ns / 1_000_000_000).strftime("%Y-%m-%d %H:%M:%S")


class DeleteRunRecordDialog(QDialog):
    """Let the user select exact local and inspected SSH files individually.

    Remote inspection is asynchronous and optional; an unavailable connection
    never blocks confirmation, local-file deletion, or history removal.
    """

    remote_preview_ready = pyqtSignal(object)

    def __init__(
        self,
        job: PersistentJob,
        plan: FileDeletionPlan | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.remote_preview_ready.connect(self._receive_remote_preview, Qt.ConnectionType.QueuedConnection)
        imported = job.imported_path is not None
        self._action_label = "Remove reference" if imported else "Delete run record"
        self._plan = plan
        self.confirmed: tuple[FileDeletionPlan | None, FileDeletionPlan | None] = (None, None)
        self.setWindowTitle(
            "Remove imported result?" if imported else "Delete calculation record?"
        )
        self.resize(1050, 570)
        self.setMinimumWidth(700)

        root = QVBoxLayout(self)
        heading = QLabel(
            f"Remove the project reference to {job.imported_path}?"
            if imported
            else f"Permanently delete the run record for "
                 f"{job.dataset or job.id} ({job.id})?",
            self,
        )
        heading.setWordWrap(True)
        root.addWidget(heading)

        if not job.can_delete_files:
            warning = QLabel(
                "WARNING: This calculation might still be running. Removing its "
                "record does not stop the process. Files cannot be deleted "
                "while the run is active or its state is unknown.",
                self,
            )
            warning.setWordWrap(True)
            root.addWidget(warning)

        summary = QLabel(
            "Check individual local or SSH files to delete permanently. SSH "
            "details load separately; local deletion does not require SSH. "
            "Shared files require another confirmation. Dates are last-modified "
            "times (local time), since creation dates are not universally available.",
            self,
        )
        summary.setWordWrap(True)
        root.addWidget(summary)

        self.file_table = QTreeWidget(self)
        self.file_table.setObjectName("referenced_files")
        self.file_table.setColumnCount(3)
        self.file_table.setHeaderLabels(
            ("Delete / Referenced file", "Last modified (local time)", "References")
        )
        self.file_table.setRootIsDecorated(True)
        self.file_table.setAlternatingRowColors(True)
        self.file_table.setUniformRowHeights(True)
        self.file_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.file_table.setSortingEnabled(False)
        table_header = self.file_table.header()
        table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        table_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.file_table, 1)

        self._selectable_rows: dict[str, QTreeWidgetItem] = {}
        self._remote_selectable: dict[str, QTreeWidgetItem] = {}
        self._remote_review: FileDeletionPlan | None = None
        self._remote_pending = None
        if plan is not None:
            self._add_observations(plan, self._selectable_rows if job.is_final else None)
            if plan.host:
                self._remote_pending = QTreeWidgetItem(["SSH — checking", "—", plan.host])
                self._remote_pending.setFlags(self._remote_pending.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                self.file_table.addTopLevelItem(self._remote_pending)
        if not self.file_table.topLevelItemCount():
            row = QTreeWidgetItem(["(no referenced files available)", "—", "—"])
            row.setFlags(row.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            self.file_table.addTopLevelItem(row)
        self.file_table.itemChanged.connect(self._update_selection_summary)

        selection_buttons = QHBoxLayout()
        self.select_none_button = QPushButton("Select none", self)
        self.select_none_button.setToolTip("Keep all files; remove only the record or reference.")
        self.select_none_button.clicked.connect(self.select_none)
        selection_buttons.addWidget(self.select_none_button)

        self.select_unshared_button = QPushButton("Select unshared files", self)
        self.select_unshared_button.setToolTip(
            "Check only files not referenced by another saved run or imported "
            "result, including runs in this or other projects."
        )
        self.select_unshared_button.clicked.connect(self.select_unshared_files)
        selection_buttons.addWidget(self.select_unshared_button)

        self.select_all_button = QPushButton("Select all files", self)
        self.select_all_button.setToolTip(
            "Check every selectable local and inspected SSH file, including "
            "files shared with other runs. Shared files require another confirmation."
        )
        self.select_all_button.clicked.connect(self.select_all_files)
        selection_buttons.addWidget(self.select_all_button)
        selection_buttons.addStretch(1)
        root.addLayout(selection_buttons)
        for button in (
            self.select_none_button, self.select_unshared_button,
            self.select_all_button,
        ):
            button.setEnabled(bool(self._selectable_rows))

        self.selection_summary = QLabel(self)
        self.selection_summary.setWordWrap(True)
        root.addWidget(self.selection_summary)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        self.confirm_button = buttons.addButton(
            self._action_label, QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.confirm_button.setAutoDefault(False)
        cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        cancel.setDefault(True)
        buttons.accepted.connect(self._confirm_selection)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._update_selection_summary()

    def _add_observations(self, plan, selectable, *, remote=False):
        for snapshot in plan.observations:
            path, status = snapshot["path"], snapshot["status"]
            shared = path in plan.shared_referrers
            labels = plan.referrers(path)
            text = snapshot.get("message", status) if status != "ok" else (
                f"Shared ({len(labels)} other reference(s))" if shared else "Only this record"
            )
            if remote:
                text = f"SSH · {plan.host} · {text}"
            if status == "ok" and snapshot["kind"] == "directory":
                text += " · directory (recursive)"
            row = QTreeWidgetItem([
                path, _last_modified(FileFingerprint(*snapshot["fingerprint"]).mtime_ns
                                     if status == "ok" else None, remote=remote), text,
            ])
            row.setToolTip(0, path)
            row.setToolTip(2, "Also referenced by:\n" + "\n".join(labels) if labels else text)
            row.setFlags(row.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            if status == "ok" and selectable is not None:
                row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                row.setCheckState(0, Qt.CheckState.Unchecked)
                selectable[path] = row
                if snapshot["kind"] == "directory":
                    self._add_directory_contents(row, snapshot)
            self.file_table.addTopLevelItem(row)

    @staticmethod
    def _add_directory_contents(
        row: QTreeWidgetItem, snapshot: dict,
    ) -> None:
        """Display the reviewed tree without selecting descendants twice."""
        for member in snapshot["contents"]:
            path, kind = member["path"], member["kind"]
            modified_ns = FileFingerprint(*member["fingerprint"]).mtime_ns
            child = QTreeWidgetItem([
                path,
                _last_modified(modified_ns),
                kind.capitalize() + " — included with directory",
            ])
            child.setFlags(child.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            child.setToolTip(0, path)
            row.addChild(child)
        row.setExpanded(bool(snapshot["contents"]))

    def selection(self):
        """Read the current checkboxes once for each filesystem."""
        return tuple(
            plan.confirmed(name for name, row in rows.items()
                           if row.checkState(0) == Qt.CheckState.Checked)
            if plan is not None else FileDeletionPlan()
            for plan, rows in ((self._plan, self._selectable_rows),
                               (self._remote_review, self._remote_selectable))
        )

    @pyqtSlot(object)
    def _receive_remote_preview(self, future) -> None:
        if not self.isVisible():
            return  # The dialog may have been closed while SSH was pending.
        try:
            review = future.result()
        except BaseException as exc:
            self.set_remote_error(str(exc))
        else:
            self.set_remote_preview(review)

    def set_remote_preview(self, review: FileDeletionPlan) -> None:
        self._remote_review = review
        self.file_table.blockSignals(True)
        try:
            if self._remote_pending is not None:
                self.file_table.takeTopLevelItem(self.file_table.indexOfTopLevelItem(self._remote_pending))
                self._remote_pending = None
            self._add_observations(review, self._remote_selectable, remote=True)
            if not self.file_table.topLevelItemCount():
                row = QTreeWidgetItem(["(no referenced files available)", "—", "—"])
                row.setFlags(row.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                self.file_table.addTopLevelItem(row)
        finally:
            self.file_table.blockSignals(False)
        self._update_selection_summary()

    def set_remote_error(self, message: str) -> None:
        if self._remote_pending is not None:
            self._remote_pending.setText(2, "SSH unavailable — kept")
            self._remote_pending.setToolTip(2, message)
        self._update_selection_summary()

    def _select(self, checked: bool, *, unshared=False) -> None:
        self.file_table.blockSignals(True)
        try:
            for plan, rows in ((self._plan, self._selectable_rows),
                               (self._remote_review, self._remote_selectable)):
                for name, row in rows.items():
                    selected = checked and (not unshared or name not in plan.shared_referrers)
                    row.setCheckState(0, Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
        finally:
            self.file_table.blockSignals(False)
        self._update_selection_summary()

    def select_none(self) -> None:
        self._select(False)

    def select_unshared_files(self) -> None:
        self._select(True, unshared=True)

    def select_all_files(self) -> None:
        self._select(True)

    def _update_selection_summary(self, *_args) -> None:
        local, remote = self.selection()
        local_count, remote_count = len(local.observations), len(remote.observations)
        shared = len(local.shared_referrers) + len(remote.shared_referrers)
        count = local_count + remote_count
        directories = sum(item["kind"] == "directory" for plan in (local, remote)
                          for item in plan.observations)
        note = (
            f"{local_count} local and {remote_count} SSH item(s) selected. "
            "SSH cleanup is best-effort and cannot prevent local deletion."
            if count else "No files selected. Only the record/reference will be removed."
        )
        if directories:
            note += f" {directories} selected director(ies) will be removed recursively."
        if shared:
            note += f" WARNING: {shared} selected file(s) have other saved references."
        self.selection_summary.setText(note)
        self.confirm_button.setText(
            self._action_label + (f" and {count} file(s)" if count else "")
        )
        enabled = bool(self._selectable_rows or self._remote_selectable)
        for button in (
            self.select_none_button, self.select_unshared_button, self.select_all_button,
        ):
            button.setEnabled(enabled)

    def _confirm_selection(self) -> None:
        local, remote = self.selection()
        selections = (("", local), ("SSH: ", remote))
        details = [
            prefix + path + "\n  " + "\n  ".join(plan.referrers(path) or ("Other saved record",))
            for prefix, plan in selections for path in plan.shared_referrers
        ]
        if details:
            warning = (
                f"{len(details)} selected file(s) are referenced by other run "
                "records or imported results. Deleting them may make those "
                "results unusable.\n\n"
                + "\n\n".join(details)
                + "\n\nDelete these shared files anyway?"
            )
            answer = QMessageBox.warning(
                self, "Delete shared files?", warning,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        directories = [
            f"{prefix}{item['path']} ({len(item['contents'])} contained entries)"
            for prefix, plan in selections for item in plan.observations
            if item["kind"] == "directory"
        ]
        if directories:
            result = QMessageBox.warning(
                self, "Delete entire directories?",
                "The following directories and ALL their contents will be "
                "permanently deleted:\n\n" + "\n".join(directories),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if result != QMessageBox.StandardButton.Yes:
                return
        self.confirmed = (local if local.observations else None,
                          remote if remote.observations else None)
        self.accept()
