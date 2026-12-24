"""Unit tests for the database read queries."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime

import pytest

from runlog.db import queries, store
from runlog.domain import (
    Activity,
    ActivityId,
    ActivityRecord,
    HealthMetric,
    Lap,
    SourceId,
    StreamPoint,
)


@pytest.mark.parametrize(
    ("count", "expected"),
    [(0, ""), (1, "?"), (3, "?,?,?")],
)
def test_in_placeholders(count: int, expected: str) -> None:
    assert queries.in_placeholders(count) == expected


def _store_run(
    hrs: list[float | None],
) -> tuple[sqlite3.Connection, ActivityId]:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=hr, velocity_mps=3.0)
        for i, hr in enumerate(hrs)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("s:1"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=float(len(hrs)) * 3.0,
                moving_s=len(hrs),
            ),
            stream=stream,
        ),
    )
    row = conn.execute("SELECT id FROM activities").fetchone()
    return conn, ActivityId(int(row[0]))


def test_hr_samples_returns_non_null_hr_for_given_runs() -> None:
    conn, activity_id = _store_run([150.0, None, 165.0])
    assert queries.hr_samples(conn, [activity_id]) == [150.0, 165.0]


def test_hr_samples_empty_for_no_runs() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    assert queries.hr_samples(conn, []) == []


def _add_activity(
    conn: sqlite3.Connection,
    source: str,
    source_id: str,
    stream: tuple[StreamPoint, ...] = (),
    laps: tuple[Lap, ...] = (),
) -> ActivityId:
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source=source,  # type: ignore[arg-type]
                source_id=SourceId(source_id),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=300.0,
                moving_s=100,
            ),
            stream=stream,
            laps=laps,
        ),
    )
    row = conn.execute(
        "SELECT id FROM activities WHERE source = ? AND source_id = ?",
        (source, source_id),
    ).fetchone()
    return ActivityId(int(row[0]))


def _link(conn: sqlite3.Connection, strava: ActivityId, apple: ActivityId) -> None:
    conn.execute(
        "INSERT INTO activity_links "
        "(strava_activity_id, apple_activity_id, match_confidence) VALUES (?, ?, 1.0)",
        (int(strava), int(apple)),
    )


def test_stream_bearing_id_falls_back_to_a_linked_twin() -> None:
    conn = _memory_db()
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=150.0, velocity_mps=3.0)
        for i in range(5)
    )
    strava = _add_activity(conn, "strava", "s:1")  # canonical row, no stream
    apple = _add_activity(conn, "apple_health", "a:1", stream)  # twin holds the trace
    _link(conn, strava, apple)
    assert queries.linked_twin_ids(conn, strava) == [int(apple)]
    assert queries.stream_bearing_id(conn, strava) == apple


def _runna_link(conn: sqlite3.Connection, runna: ActivityId, twin: ActivityId) -> None:
    conn.execute(
        "INSERT INTO runna_links "
        "(runna_activity_id, twin_activity_id, match_confidence) VALUES (?, ?, 1.0)",
        (int(runna), int(twin)),
    )


def test_stream_bearing_id_reaches_a_twin_two_hops_away() -> None:
    conn = _memory_db()
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=150.0, velocity_mps=3.0)
        for i in range(5)
    )
    # Cluster is a star through Apple: the Runna canonical links only to Apple,
    # which has no stream; the Strava twin carrying it is two hops away.
    runna = _add_activity(conn, "runna", "r:1")  # canonical, no stream
    apple = _add_activity(conn, "apple_health", "a:9")  # middle, no stream
    strava = _add_activity(conn, "strava", "s:9", stream)  # holds the trace
    _link(conn, strava, apple)
    _runna_link(conn, runna, apple)
    assert queries.stream_bearing_id(conn, runna) == strava


def test_stream_bearing_id_prefers_the_twin_holding_both_stream_and_laps() -> None:
    conn = _memory_db()
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=150.0, velocity_mps=3.0)
        for i in range(5)
    )
    laps = (Lap(lap_index=0, elapsed_s=3, distance_m=9.0, avg_hr=150.0),)
    # A long run whose Apple twin recorded the trace but no laps, and whose Strava
    # FIT twin carries both the trace and the workout's laps. The lap-bearing twin
    # must win so the interval overlay and the trace come from one recording.
    runna = _add_activity(conn, "runna", "r:2")  # canonical, nothing recorded
    apple = _add_activity(conn, "apple_health", "a:3", stream)  # trace, no laps
    strava = _add_activity(conn, "strava", "s:4", stream, laps)  # trace and laps
    _link(conn, strava, apple)
    _runna_link(conn, runna, apple)
    assert queries.stream_bearing_id(conn, runna) == strava


def test_stream_bearing_id_never_borrows_corrupted_points() -> None:
    conn = _memory_db()
    never_stopped = (
        StreamPoint(offset_s=0, distance_m=0.0),
        StreamPoint(offset_s=80_000, distance_m=300.0),
    )
    apple = _add_activity(conn, "apple_health", "a:5")  # sound, but without points
    _link(conn, _add_activity(conn, "strava", "s:5", never_stopped), apple)
    assert queries.stream_bearing_id(conn, apple) == apple


def test_stream_bearing_id_prefers_own_stream_else_itself() -> None:
    conn = _memory_db()
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, velocity_mps=3.0)
        for i in range(5)
    )
    owns = _add_activity(conn, "strava", "s:2", stream)
    twinless = _add_activity(conn, "strava", "s:3")
    _link(conn, owns, _add_activity(conn, "apple_health", "a:2"))  # twin, no stream
    assert queries.stream_bearing_id(conn, owns) == owns  # own stream wins
    assert queries.stream_bearing_id(conn, twinless) == twinless  # falls through


def _memory_db() -> sqlite3.Connection:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    return conn


def test_series_store_roundtrip_is_latest_wins() -> None:
    conn = _memory_db()
    queries.replace_series(
        conn,
        "ctl",
        "training",
        "load",
        [("2026-01-01", 10.0), ("2026-01-02", 12.0)],
        "2026-01-03T00:00:00+00:00",
    )
    assert queries.read_series(conn, "ctl") == (
        "training",
        "load",
        [("2026-01-01", 10.0), ("2026-01-02", 12.0)],
    )
    queries.replace_series(
        conn, "ctl", "training", "load", [("2026-01-05", 20.0)], "later"
    )
    assert queries.read_series(conn, "ctl") == (
        "training",
        "load",
        [("2026-01-05", 20.0)],
    )
    assert queries.read_series(conn, "missing") is None


def test_all_series_rows_sorted() -> None:
    conn = _memory_db()
    queries.replace_series(conn, "b", "recovery", "ms", [("2026-01-02", 2.0)], "t")
    queries.replace_series(conn, "a", "training", "km", [("2026-01-01", 1.0)], "t")
    assert queries.all_series_rows(conn) == [
        ("a", "training", "km", "2026-01-01", 1.0),
        ("b", "recovery", "ms", "2026-01-02", 2.0),
    ]


def test_scalar_store_is_upsert() -> None:
    conn = _memory_db()
    queries.upsert_scalar(conn, "vo2max", 61.6, "ml/kg/min", "t")
    queries.upsert_scalar(conn, "vo2max", 62.0, "ml/kg/min", "later")
    assert queries.all_scalars(conn) == [("vo2max", 62.0, "ml/kg/min")]


def test_health_data_through_leaves_out_the_day_of_the_export() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    assert queries.health_data_through(conn) is None
    store.insert_health_metrics(
        conn,
        [
            HealthMetric("resting_hr", datetime(2026, 7, 9, 6, tzinfo=UTC), 53.0),
            HealthMetric("resting_hr", datetime(2026, 7, 10, 6, tzinfo=UTC), 54.0),
        ],
    )
    # The morning reading on the 10th does not prove the day had no run.
    assert queries.health_data_through(conn) == date(2026, 7, 9)
