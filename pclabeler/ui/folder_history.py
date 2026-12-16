"""Per-user file-dialog locations, independent of projects and model commands."""

from __future__ import annotations

import os
from pathlib import Path

from PyQt6.QtCore import QSettings


class FolderHistory:
    def __init__(self):
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        self.settings = QSettings(str(base / "PSAM" / "folders.ini"), QSettings.Format.IniFormat)

    def remember(self, purpose: str, file_path: str | Path):
        # Call only on success. QSettings keeps a session copy even on read-only profiles.
        directory = Path(file_path).absolute().parent
        self.settings.setValue(purpose, str(directory))
        self.settings.sync()

    def directory(self, purpose="open") -> str:
        for key in (purpose, "open") if purpose != "open" else ("open",):
            value = self.settings.value(key)
            if not isinstance(value, str) or not value or "\0" in value:
                continue
            path = Path(value)
            if not path.is_absolute():
                continue
            try:
                # A moved project may leave the surrounding data directory available.
                for folder in (path, *path.parents):
                    if folder != path and folder == folder.parent:
                        break
                    if folder.is_dir():
                        return str(folder)
            except (OSError, ValueError):
                continue
        return str(Path.home())

    def suggest(self, filename: str, purpose="export") -> str:
        return str(Path(self.directory(purpose)) / Path(filename).name)
