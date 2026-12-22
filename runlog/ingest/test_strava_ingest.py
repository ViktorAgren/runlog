"""End-to-end test for bulk-archive ingest against a real ZIP."""

from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

import pytest

from runlog.config import resolve_paths
from runlog.db import store
from runlog.domain import StreamPoint
from runlog.ingest.strava_ingest import (
    import_bulk_archive,
    stream_cadence_spm,
    stream_is_indoor,
)
from runlog.sources.strava.test_bulk import _CSV
from runlog.sources.test_fit import _SAMPLE
from runlog.sources.test_gpx import _GPX


def _point(lat: float | None, lng: float | None) -> StreamPoint:
    return StreamPoint(offset_s=0, distance_m=0.0, lat=lat, lng=lng, altitude_m=None)


def test_stream_is_indoor_true_without_any_gps() -> None:
    assert stream_is_indoor([_point(None, None), _point(None, None)]) is True


def test_stream_is_indoor_false_with_a_gps_fix() -> None:
    assert stream_is_indoor([_point(None, None), _point(59.3, 18.0)]) is False


def test_stream_is_indoor_false_for_empty_stream() -> None:
    assert stream_is_indoor([]) is False


def _cadence(*samples: tuple[int, float | None]) -> list[StreamPoint]:
    return [StreamPoint(offset_s=t, cadence=c) for t, c in samples]


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        (_cadence((0, 160.0), (2, 0.0), (3, 170.0), (5, 170.0)), 165.0),
        (_cadence((0, 160.0), (10, 170.0), (12, 170.0)), 161.7),
        (_cadence((0, 160.0), (11, 170.0), (13, 170.0)), 170.0),
        (_cadence((0, 160.0)), None),
        (_cadence((0, None), (2, 0.0), (4, None)), None),
        ([], None),
    ],
    ids=[
        "skips-standing",
        "keeps-10s-gap",
        "drops-pause",
        "single-point",
        "no-cadence",
        "empty",
    ],
)
def test_stream_cadence_spm_time_weights_stepping_samples(
    stream: list[StreamPoint], expected: float | None
) -> None:
    assert stream_cadence_spm(stream) == expected


# An indoor run whose only track is FIT (no GPS): the per-second stream and the
# workout's laps exist nowhere but the FIT.
_FIT_CSV = (
    '"Activity ID","Activity Date","Activity Name","Activity Type",'
    '"Elapsed Time","Moving Time","Distance","Max Heart Rate",'
    '"Average Heart Rate","Elevation Gain","Calories","Total Steps",'
    '"Filename","Distance"\n'
    '"125","Nov 26, 2026, 3:14:00 PM","Intervals","Run","3231","3231","10.1",'
    '"178","154","0","659","1740","activities/125.fit.gz","10100"\n'
)


def _build_archive(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("activities.csv", _CSV)
        archive.writestr("activities/123.gpx.gz", gzip.compress(_GPX))


def test_import_bulk_archive_populates_db(tmp_path: Path) -> None:
    zip_path = tmp_path / "export.zip"
    _build_archive(zip_path)
    paths = resolve_paths(tmp_path / "data")
    conn = store.connect(paths.db_path)
    store.init_db(conn)

    stored = import_bulk_archive(conn, paths, zip_path)

    counts = store.table_counts(conn)
    assert (
        stored,
        counts["activities"],
        counts["stream_points"],
        counts["raw_files"],
    ) == (
        2,
        2,
        2,
        1,
    )


def test_import_bulk_archive_prefers_gpx_distance(tmp_path: Path) -> None:
    zip_path = tmp_path / "export.zip"
    _build_archive(zip_path)
    paths = resolve_paths(tmp_path / "data")
    conn = store.connect(paths.db_path)
    store.init_db(conn)
    import_bulk_archive(conn, paths, zip_path)

    # Activity 123 has a GPX track (~111 m); its CSV distance was 10 km. The
    # GPX-derived distance must win. Activity 124 (no track) keeps CSV distance.
    distances = {
        row["source_id"]: row["distance_m"]
        for row in conn.execute("SELECT source_id, distance_m FROM activities")
    }
    assert distances["124"] == 5000.0
    assert distances["123"] < 200.0


def test_import_bulk_archive_marks_gps_run_outdoor(tmp_path: Path) -> None:
    zip_path = tmp_path / "export.zip"
    _build_archive(zip_path)
    paths = resolve_paths(tmp_path / "data")
    conn = store.connect(paths.db_path)
    store.init_db(conn)
    import_bulk_archive(conn, paths, zip_path)

    # Activity 123 has a real GPX track, so it must not be flagged indoor.
    indoor = {
        row["source_id"]: row["is_indoor"]
        for row in conn.execute("SELECT source_id, is_indoor FROM activities")
    }
    assert indoor["123"] == 0


def test_import_bulk_archive_parses_fit_track(tmp_path: Path) -> None:
    zip_path = tmp_path / "export.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("activities.csv", _FIT_CSV)
        archive.writestr("activities/125.fit.gz", gzip.compress(_SAMPLE.read_bytes()))
    paths = resolve_paths(tmp_path / "data")
    conn = store.connect(paths.db_path)
    store.init_db(conn)

    stored = import_bulk_archive(conn, paths, zip_path)

    counts = store.table_counts(conn)
    # The FIT track supplies the per-second stream and the workout laps that the
    # CSV summary alone cannot carry.
    assert (stored, counts["stream_points"], counts["laps"]) == (1, 283, 2)


def test_import_bulk_archive_takes_cadence_from_fit_stream_without_steps(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "export.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("activities.csv", _FIT_CSV.replace('"1740"', '""'))
        archive.writestr("activities/125.fit.gz", gzip.compress(_SAMPLE.read_bytes()))
    paths = resolve_paths(tmp_path / "data")
    conn = store.connect(paths.db_path)
    store.init_db(conn)

    import_bulk_archive(conn, paths, zip_path)

    cadence = [row["avg_cadence"] for row in conn.execute("SELECT * FROM activities")]
    assert cadence == [160.4]
