"""Unit tests for adding up what every week of running held."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC, date, datetime

import pytest

from runlog.analyze import metrics
from runlog.analyze.streams import StreamSample
from runlog.coach import training_weeks
from runlog.coach.training_weeks import TrainingWeek
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, Lap, SourceId, StreamPoint
from runlog.plan.progress import LapSplit
from runlog.plan.steps import Block, Step

# Seconds, and the speed in km/h they were run at.
Part = tuple[int, float]


def _laps(parts: Sequence[Part]) -> tuple[LapSplit, ...]:
    return tuple(
        LapSplit(
            index=n,
            seconds=seconds,
            distance_m=seconds * kmh / 3.6,
            pace_s_per_km=None,
            avg_hr=None,
        )
        for n, (seconds, kmh) in enumerate(parts)
    )


def _stream(parts: Sequence[Part]) -> list[StreamSample]:
    """A point every ten seconds."""
    metres = [0.0]
    for seconds, kmh in parts:
        metres += [metres[-1] + n * 10 * kmh / 3.6 for n in range(1, seconds // 10 + 1)]
    return [
        StreamSample(
            offset_s=n * 10,
            distance_m=covered_m,
            altitude_m=None,
            lat=None,
            lng=None,
            hr=None,
            velocity_mps=None,
        )
        for n, covered_m in enumerate(metres)
    ]


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        pytest.param(
            [(900, 9.5), *[(240, 15.0), (90, 8.0)] * 5, (600, 9.0)], 20.0, id="reps"
        ),
        pytest.param([(3600, 10.0), (900, 12.9)], 15.0, id="a faster finish"),
        pytest.param([(300, 11.8)], 5.0, id="12.0 on the belt, recorded lower"),
        pytest.param([(300, 11.7)], 0.0, id="slower than that"),
        pytest.param([(1800, 10.0), *[(30, 17.0)] * 6], 0.0, id="strides"),
        pytest.param([(60, 0.0)] * 6, 0.0, id="reps without a distance"),
        pytest.param([(60, 30.0)], 0.0, id="faster than anyone runs"),
    ],
)
def test_fast_minutes_by_laps(parts: list[Part], expected: float) -> None:
    assert training_weeks.fast_minutes(_laps(parts), []) == expected


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        pytest.param([(600, 10.0), (300, 13.0), (300, 9.0)], 5.0, id="one stretch"),
        pytest.param(
            [(600, 10.0), (120, 13.0), (300, 9.0), (60, 15.0)], 3.0, id="two stretches"
        ),
        pytest.param([(600, 10.0), (30, 17.0), (90, 8.0)], 0.0, id="a stride"),
        pytest.param([(120, 13.0), (300, 0.0), (120, 13.0)], 4.0, id="standing still"),
        pytest.param([], 0.0, id="nothing recorded"),
    ],
)
def test_fast_minutes_by_the_recorded_points(
    parts: list[Part], expected: float
) -> None:
    assert training_weeks.fast_minutes((), _stream(parts)) == expected


def test_fast_minutes_go_by_the_laps_where_a_run_has_them() -> None:
    laps, stream = _laps([(240, 15.0), (240, 9.0)]), _stream([(480, 13.0)])
    assert training_weeks.fast_minutes(laps, stream) == 4.0


@pytest.mark.parametrize(
    ("work", "expected"),
    [
        pytest.param((240, 15.0), 20.0, id="reps"),
        pytest.param((240, 12.0), 20.0, id="just fast enough"),
        pytest.param((240, 11.9), 0.0, id="just too slow"),
        pytest.param((30, 17.0), 0.0, id="too short"),
    ],
)
def test_planned_fast_minutes(work: Part, expected: float) -> None:
    warm_up = Step(name="Warm-up", effort=1, seconds=900, kmh=10.0)
    rep = Step(name="Rep", effort=5, seconds=work[0], kmh=work[1])
    jog = Step(name="Jog", effort=1, seconds=90, kmh=8.0)
    blocks = (Block(times=1, steps=(warm_up,)), Block(times=5, steps=(rep, jog)))
    assert training_weeks.planned_fast_minutes(blocks) == expected


def _save(conn: sqlite3.Connection, when: datetime, parts: Sequence[Part]) -> None:
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(f"s:{when.isoformat()}"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=sum(seconds * kmh / 3.6 for seconds, kmh in parts),
                moving_s=sum(seconds for seconds, _kmh in parts),
            ),
            laps=tuple(
                Lap(lap_index=n, elapsed_s=seconds, distance_m=seconds * kmh / 3.6)
                for n, (seconds, kmh) in enumerate(parts)
            ),
            stream=(
                StreamPoint(offset_s=0, distance_m=0.0),
                StreamPoint(offset_s=10, distance_m=30.0),
            ),
        ),
    )


def test_load_adds_up_every_week_with_a_run() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    _save(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), [(1800, 10.0), (600, 13.0)])
    _save(conn, datetime(2026, 6, 7, 7, tzinfo=UTC), [(1800, 10.0), (1200, 10.5)])
    _save(conn, datetime(2026, 6, 17, 7, tzinfo=UTC), [(900, 10.0), (300, 15.0)])
    runs = metrics.canonical_run_activities(conn)
    assert training_weeks.load(conn, runs) == (
        TrainingWeek(monday=date(2026, 6, 1), minutes=90.0, fast=10.0),
        TrainingWeek(monday=date(2026, 6, 15), minutes=20.0, fast=5.0),
    )
