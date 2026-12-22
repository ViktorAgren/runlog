"""Unit tests for finding exports among other downloads."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

from runlog.ingest import downloads
from runlog.ingest.downloads import Exports


def _zip(path: Path, member: str, modified: int) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, "")
    os.utime(path, (modified, modified))
    return path


def test_newest_exports_tells_the_services_apart_by_content(tmp_path: Path) -> None:
    _zip(tmp_path / "export_1.zip", "activities.csv", 100)
    strava = _zip(tmp_path / "export_1(1).zip", "activities.csv", 200)
    _zip(tmp_path / "export.zip", "apple_health_export/export.xml", 300)
    apple = _zip(tmp_path / "export 2.zip", "apple_health_export/export.xml", 400)
    _zip(tmp_path / "export-photos.zip", "holiday.jpg", 500)
    broken = tmp_path / "export_1(2).zip"  # a download that was cut short
    broken.write_bytes(b"PK")

    assert downloads.newest_exports(tmp_path) == Exports(strava=strava, apple=apple)


def test_newest_exports_empty_without_a_match(tmp_path: Path) -> None:
    assert downloads.newest_exports(tmp_path) == Exports(strava=None, apple=None)
