"""Persist recoverable GUI preferences and histories using private durable JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kkrunner.files.staging import atomic_writer


def save_gui_json(path: str | Path, data: Any) -> None:
    """Save recoverable GUI state as private, readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_writer(path, mode=0o600) as stream:
        stream.write(json.dumps(data, indent=2).encode("utf-8"))
