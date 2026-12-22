"""Unit tests for the race-time forecast."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime

import pytest

from runlog.analyze import forecast, metrics
from runlog.analyze.analytics import EffortRecord
from runlog.db import store
from runlog.domain import (
    Activity,
    ActivityRecord,
    RaceGoal,
    SourceId,
    StreamPoint,
)

_GOAL = RaceGoal(day=date(2026, 8, 30), distance_m=10000.0, target_s=2400.0)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(761.0, "12:41"), (3730.0, "1:02:10"), (725.4, "12:05"), (59.6, "1:00")],
)
def test_format_race_time(seconds: float, expected: str) -> None:
    assert forecast.format_race_time(seconds) == expected


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(connection)
    return connection


def _add_even_run(
    conn: sqlite3.Connection, day: date, distance_m: float, seconds: int
) -> None:
    speed = distance_m / seconds
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(day.isoformat()),
                sport_type="Run",
                start_time_utc=datetime(day.year, day.month, day.day, 7, tzinfo=UTC),
                distance_m=distance_m,
                moving_s=seconds,
                avg_pace_s_per_km=1000 / speed,
            ),
            stream=tuple(
                StreamPoint(offset_s=i, distance_m=speed * i, velocity_mps=speed)
                for i in range(seconds + 1)
            ),
        ),
    )


def test_race_forecast_scales_the_best_recent_effort(
    conn: sqlite3.Connection,
) -> None:
    _add_even_run(conn, date(2026, 1, 10), 5000.0, 1100)  # outside the window
    _add_even_run(conn, date(2026, 5, 20), 5000.0, 1250)
    _add_even_run(conn, date(2026, 5, 27), 10000.0, 3200)  # an easy 10 km
    runs = metrics.canonical_run_activities(conn)

    result = forecast.race_forecast(conn, runs, _GOAL, date(2026, 6, 2))

    assert result is not None
    assert (result.goal, result.basis) == (
        _GOAL,
        EffortRecord("5k", 5000.0, 1250.0, date(2026, 5, 20)),
    )
    # Equal VDOT gives 2591.7 s and Riegel 2606.2 s; the median lies between.
    assert [round(s) for s in (result.low_s, result.predicted_s, result.high_s)] == [
        2592,
        2599,
        2606,
    ]


def test_race_forecast_none_without_stream_efforts(conn: sqlite3.Connection) -> None:
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("no-stream"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=5000.0,
                moving_s=1500,
                avg_pace_s_per_km=300.0,
            )
        ),
    )
    runs = metrics.canonical_run_activities(conn)
    assert forecast.race_forecast(conn, runs, _GOAL, date(2026, 6, 2)) is None


@pytest.mark.parametrize(
    ("target_s", "ending"), [(2400.0, " · goal 40:00"), (None, "")]
)
def test_describe_names_the_effort_and_the_goal(
    target_s: float | None, ending: str
) -> None:
    result = forecast.RaceForecast(
        goal=RaceGoal(day=date(2026, 12, 6), distance_m=10000.0, target_s=target_s),
        predicted_s=2576.0,
        low_s=2560.0,
        high_s=2600.0,
        basis=EffortRecord("5k", 5000.0, 1242.0, date(2026, 11, 14)),
    )
    assert forecast.describe(result, date(2026, 11, 22)) == (
        "10 km on 2026-12-06 (14 d): 42:56 if raced today "
        f"(42:40-43:20, from 5k 20:42 on 14 Nov){ending}"
    )


def test_describe_gives_no_range_for_a_distance_already_run() -> None:
    result = forecast.RaceForecast(
        goal=RaceGoal(day=date(2026, 12, 6), distance_m=10000.0, target_s=None),
        predicted_s=2550.0,
        low_s=2550.0,
        high_s=2550.0,
        basis=EffortRecord("10k", 10000.0, 2550.0, date(2026, 11, 14)),
    )
    assert forecast.describe(result, date(2026, 11, 22)) == (
        "10 km on 2026-12-06 (14 d): 42:30 if raced today (from 10k 42:30 on 14 Nov)"
    )
