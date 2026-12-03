"""Persist recoverable GUI preferences and histories using private durable JSON."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from kkrunner.support.durability import durable_write_json


def save_gui_json(path: str | Path, data: Any) -> None:
    """Save recoverable GUI state as private, readable JSON."""
    durable_write_json(Path(path), data, indent=2)
