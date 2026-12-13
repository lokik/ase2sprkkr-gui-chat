"""Read a saved SPR-KKR stdout for historical result-window replay.

No Qt objects are created here; file checks and bounded I/O run in a worker.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from kkrunner.files import FileFingerprint, FileVersion
from kkrunner.runs import FailurePhase, RunFileState, RunRecord
from kkrunner.files.fingerprints import file_fingerprint
from ase2sprkkr import TaskResult
from .result_store import ResultRecord
from .operation_results import EmptySpheresResult

MAX_SAVED_OUTPUT_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class SavedOutput:
    text: str = ""
    warning: str | None = None
    truncated: bool = False


def inspectable_stdout(run: RunRecord):
    """Select a recorded OUT from an ended calculation with a failed download."""
    entry = run.files.outputs.stdout
    if (run.state.is_terminal and run.file_state == RunFileState.FAILED
            and run.file_failure_phase == FailurePhase.DOWNLOAD
            and entry is not None and entry.availability_state == "available"
            and entry.version is not None and entry.version.available):
        return entry


def read_saved_output(
    result: TaskResult | EmptySpheresResult | RunRecord, *, record: ResultRecord | None = None,
    max_bytes: int = MAX_SAVED_OUTPUT_BYTES,
) -> SavedOutput:
    """Replay the recorded OUT, never silently substituting overwritten bytes.

    A tail cap keeps large outputs from exhausting memory or freezing Qt when
    text and INFO parsers consume the returned data. The original file remains
    accessible through its normal result-file actions.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if isinstance(result, EmptySpheresResult):
        return SavedOutput(warning="No saved SPR-KKR output file is recorded.")
    if isinstance(result, RunRecord):
        entry = inspectable_stdout(result)
        if entry is None:
            return SavedOutput(warning="No verified saved SPR-KKR output is available.")
        path, version = entry.local_path, entry.version
    else:
        path = record.output_path if record is not None else None
        if path is None:
            path = result.path_to("output") if "output" in result.files else result.output_file
        version = record.output_version if record is not None else None
    if path is None:
        return SavedOutput(warning="No saved SPR-KKR output file is recorded.")
    path = Path(path).expanduser().absolute()

    try:
        before = (result.require_current_file(path) if version is None else
                  FileVersion.capture(path, expected=version, digest=version.digest is not None).fingerprint)
        with path.open("rb") as stream:
            if FileFingerprint.from_stat(os.fstat(stream.fileno())) != before:
                raise OSError("The output changed before its text could be read")
            truncated = before.size > max_bytes
            if truncated:
                stream.seek(before.size - max_bytes)
            data = stream.read(max_bytes + 1)
        if file_fingerprint(path) != before:
            raise OSError("The output changed while its text was being read")
    except (OSError, ValueError) as exc:
        return SavedOutput(warning=f"Saved SPR-KKR output is unavailable ({path}): {exc}")

    if truncated:
        # The first bytes may be a partial native output line.
        newline = data.find(b"\n")
        if newline != -1:
            data = data[newline + 1:]
    return SavedOutput(
        text=data.decode("utf-8", errors="replace"),
        truncated=truncated,
    )
