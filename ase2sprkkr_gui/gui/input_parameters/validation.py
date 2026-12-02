"""Completion checks shared by both dialogs, without save-only I/O requirements."""
from __future__ import annotations

from ase2sprkkr.common.warnings import DataValidityError, DataValidityErrors

from ase2sprkkr_gui.gui.input_parameters.bindings import InputParameterPath


class InputParametersValidationError(ValueError):
    """Validation failure caused by the current editable parameters."""

    def __init__(
        self,
        message: str,
        path: InputParameterPath | None = None,
    ) -> None:
        super().__init__(message)
        self.path = path


def validate_setup(parameters):
    """Adapt native completion diagnostics for both dialogs."""
    try:
        parameters.validate(why="setup")
    except DataValidityError as error:
        errors = error.exceptions if isinstance(error, DataValidityErrors) else (error,)
        raise InputParametersValidationError(
            "\n".join(map(str, errors)),
            next((issue.path for issue in errors if issue.path is not None), None),
        ) from error
