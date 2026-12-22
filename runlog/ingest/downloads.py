"""Find the newest Strava and Apple Health exports in a downloads folder.

Both services name their ZIP "export" and browsers number the repeats, so the files
inside tell them apart, not the name.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class Exports:
    strava: Path | None
    apple: Path | None


def _members(path: Path) -> list[str]:
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    except zipfile.BadZipFile:  # a download that was cut short
        return []


def newest_exports(folder: Path) -> Exports:
    """The most recently saved export of each service, or None where there is none."""
    newest_first = sorted(
        folder.glob("export*.zip"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    members = [(path, _members(path)) for path in newest_first]
    return Exports(
        strava=next((p for p, names in members if "activities.csv" in names), None),
        apple=next(
            (p for p, names in members if any(n.endswith("export.xml") for n in names)),
            None,
        ),
    )
