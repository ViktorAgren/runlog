"""Unit tests for the plan-progress builder."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime

import pytest

from runlog.analyze import metrics
from runlog.analyze.analytics import EffortRecord
from runlog.db import store
from runlog.domain import (
    Activity,
    ActivityId,
    ActivityRecord,
    Lap,
    SourceId,
    StreamPoint,
)
from runlog.plan.progress import (
    IntervalGroup,
    IntervalSummary,
    LapSplit,
    build_progress,
    interval_summary,
    work_pace_s_per_km,
    work_reps,
    workout_detail,
)


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(connection)
    return connection


def _add_run(
    conn: sqlite3.Connection, when: datetime, *, distance_m: float = 5000.0
) -> None:
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=150.0)
        for i in range(0, 400)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(f"s:{when.isoformat()}"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=distance_m,
                moving_s=1500,
                avg_pace_s_per_km=300.0,
                avg_hr=150.0,
            ),
            stream=stream,
        ),
    )


def _add_structured_run(conn: sqlite3.Connection, when: datetime) -> None:
    # WU (slow) then three even reps (fast), with a rising HR stream so per-lap
    # max HR is recoverable and rep HR drifts up across the set.
    laps = (
        Lap(
            lap_index=0,
            elapsed_s=100,
            distance_m=250.0,
            avg_pace_s_per_km=400.0,
            avg_hr=140.0,
        ),
        Lap(
            lap_index=1,
            elapsed_s=60,
            distance_m=250.0,
            avg_pace_s_per_km=240.0,
            avg_hr=160.0,
        ),
        Lap(
            lap_index=2,
            elapsed_s=60,
            distance_m=250.0,
            avg_pace_s_per_km=240.0,
            avg_hr=170.0,
        ),
        Lap(
            lap_index=3,
            elapsed_s=60,
            distance_m=250.0,
            avg_pace_s_per_km=240.0,
            avg_hr=178.0,
        ),
    )
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.6, hr=float(150 + i % 40))
        for i in range(0, 281)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(f"s:struct:{when.isoformat()}"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=1000.0,
                moving_s=280,
                avg_pace_s_per_km=280.0,
                avg_hr=165.0,
            ),
            laps=laps,
            stream=stream,
        ),
    )


def _add_run_with_laps(
    conn: sqlite3.Connection, when: datetime, laps: tuple[Lap, ...]
) -> ActivityId:
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=150.0)
        for i in range(0, 400)
    )
    return store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(f"s:laps:{when.isoformat()}"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=1000.0,
                moving_s=300,
                avg_pace_s_per_km=300.0,
                avg_hr=150.0,
            ),
            laps=laps,
            stream=stream,
        ),
    )


def test_workout_detail_knows_which_activity_it_is(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC))
    _add_run(conn, datetime(2026, 6, 3, 7, tzinfo=UTC))
    runs = metrics.canonical_run_activities(conn)
    assert [workout_detail(conn, run, hr_max=190.0).activity_id for run in runs] == [
        1,
        2,
    ]


def test_workout_detail_holds_the_runs_best_efforts(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC))
    run = metrics.canonical_run_activities(conn)[0]
    detail = workout_detail(conn, run, hr_max=190.0)
    assert detail.efforts[-1] == EffortRecord(
        "1k", 1000.0, 1000 / 3, date(2026, 6, 1), avg_hr=150.0
    )


def test_workout_detail_surfaces_a_two_lap_split(conn: sqlite3.Connection) -> None:
    # A long run split into an easy block and a marathon-pace finish: two laps are
    # a real structure to show, not a full interval set.
    laps = (
        Lap(lap_index=0, elapsed_s=200, distance_m=600.0, avg_pace_s_per_km=333.0),
        Lap(lap_index=1, elapsed_s=100, distance_m=400.0, avg_pace_s_per_km=250.0),
    )
    _add_run_with_laps(conn, datetime(2026, 7, 7, 7, tzinfo=UTC), laps)
    run = metrics.canonical_run_activities(conn, min_distance_km=0.0)[0]

    detail = workout_detail(conn, run, hr_max=190.0)

    assert [lap.index for lap in detail.laps] == [0, 1]


def test_workout_detail_takes_the_laps_of_the_recording_with_the_points(
    conn: sqlite3.Connection,
) -> None:
    when = datetime(2026, 7, 9, 7, tzinfo=UTC)
    laps = (
        Lap(lap_index=0, elapsed_s=200, distance_m=600.0, avg_pace_s_per_km=333.0),
        Lap(lap_index=1, elapsed_s=100, distance_m=400.0, avg_pace_s_per_km=250.0),
    )
    strava = _add_run_with_laps(conn, when, laps)
    runna = store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="runna",
                source_id=SourceId("r:1"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=1000.0,
                moving_s=300,
                is_indoor=True,
            )
        ),
    )
    store.insert_runna_link(conn, runna, strava, 1.0)
    run = metrics.canonical_run_activities(conn, min_distance_km=0.0)[0]

    detail = workout_detail(conn, run, hr_max=190.0)

    assert (run.activity_id, [lap.distance_m for lap in detail.laps]) == (
        runna,
        [600.0, 400.0],
    )


def test_workout_detail_drops_a_lone_whole_run_lap(conn: sqlite3.Connection) -> None:
    laps = (
        Lap(lap_index=0, elapsed_s=300, distance_m=1000.0, avg_pace_s_per_km=300.0),
    )
    _add_run_with_laps(conn, datetime(2026, 7, 8, 7, tzinfo=UTC), laps)
    run = metrics.canonical_run_activities(conn, min_distance_km=0.0)[0]

    assert workout_detail(conn, run, hr_max=190.0).laps == ()


def test_workout_detail_surfaces_per_rep_max_hr_and_rep_set_stats(
    conn: sqlite3.Connection,
) -> None:
    _add_structured_run(conn, datetime(2026, 7, 6, 7, tzinfo=UTC))
    run = metrics.canonical_run_activities(conn, min_distance_km=0.0)[0]

    detail = workout_detail(conn, run, hr_max=190.0)

    # Every lap gets a per-rep max HR from the stream, and the three even reps
    # (avg HR 160 -> 178) give a drift of +18 with zero pace variation.
    assert all(lap.max_hr is not None for lap in detail.laps)
    assert (detail.rep_hr_drift, detail.rep_pace_cv) == (18.0, 0.0)


def test_workout_detail_surfaces_dynamics_drift_and_economy(
    conn: sqlite3.Connection,
) -> None:
    # HR drifts up while speed stays flat -> positive cardiac drift; power and
    # cadence flow from the activity; economy = speed / power.
    stream = tuple(
        StreamPoint(
            offset_s=i, distance_m=float(i) * 3.0, hr=150.0 + i * 0.05, velocity_mps=3.0
        )
        for i in range(0, 400)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("s:dyn"),
                sport_type="Run",
                start_time_utc=datetime(2026, 7, 6, 7, tzinfo=UTC),
                distance_m=5000.0,
                moving_s=1500,
                avg_pace_s_per_km=300.0,
                avg_hr=155.0,
                avg_cadence=170.0,
                avg_power_w=250.0,
                avg_stride_length_m=1.2,
            ),
            stream=stream,
        ),
    )
    run = metrics.canonical_run_activities(conn, min_distance_km=0.0)[0]

    detail = workout_detail(conn, run, hr_max=190.0)

    assert (detail.avg_cadence, detail.avg_power_w, detail.avg_stride_length_m) == (
        170.0,
        250.0,
        1.2,
    )
    # Economy = (5000/1500 m/s) / 250 W = 0.0133; drift positive (efficiency fell).
    assert detail.running_economy == 0.0133
    assert detail.cardiac_drift_pct is not None and detail.cardiac_drift_pct > 0


def test_workout_detail_dynamics_none_without_data(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 7, 6, 7, tzinfo=UTC))  # no power/cadence set
    run = metrics.canonical_run_activities(conn, min_distance_km=0.0)[0]

    detail = workout_detail(conn, run, hr_max=190.0)
    assert (detail.avg_power_w, detail.running_economy) == (None, None)


def test_build_progress_counts_only_runs_since_start(conn: sqlite3.Connection) -> None:
    # One run before the block, two inside it: only the latter two count.
    _add_run(conn, datetime(2026, 6, 20, 7, tzinfo=UTC), distance_m=8000.0)  # before
    _add_run(conn, datetime(2026, 7, 6, 7, tzinfo=UTC), distance_m=5000.0)
    _add_run(conn, datetime(2026, 7, 8, 7, tzinfo=UTC), distance_m=6000.0)

    progress = build_progress(
        conn, start=date(2026, 7, 5), hr_max=195.0, today=date(2026, 7, 12)
    )

    assert (progress.total_runs, progress.total_km, progress.weeks_elapsed) == (
        2,
        11.0,
        1,
    )
    assert progress.longest_run_km == 6.0
    assert progress.ctl_now is not None  # PMC computed over full history
    assert "1k" in progress.best_efforts  # from the in-window streams

    # Per-workout detail: one row per in-window run, with an HR-zone split.
    assert [w.day for w in progress.workouts] == [date(2026, 7, 6), date(2026, 7, 8)]
    # 150 bpm at HRmax 195 / resting 50 is (150-50)/(195-50)=69% reserve = Z2 easy
    # under Karvonen (the old %HRmax model wrongly called it Z3 moderate).
    assert progress.workouts[0].easy_pct == 100.0
    assert progress.workouts[0].kind == "Easy"
    # Both runs fall in plan week 1 (start .. start+6).
    assert [(pw.week, pw.runs) for pw in progress.plan_weeks] == [(1, 2)]


def _lap(index: int, dist: float, pace: float, hr: float, cad: float) -> LapSplit:
    return LapSplit(
        index=index,
        seconds=round(dist / 1000 * pace),
        distance_m=dist,
        pace_s_per_km=pace,
        avg_hr=hr,
        avg_cadence=cad,
    )


def test_work_pace_isolates_the_reps() -> None:
    laps = (
        _lap(0, 1000.0, 360.0, 150.0, 160.0),  # warm-up, excluded
        _lap(1, 400.0, 280.0, 170.0, 180.0),
        _lap(2, 400.0, 284.0, 171.0, 181.0),
        _lap(3, 400.0, 288.0, 172.0, 182.0),
        _lap(4, 1000.0, 370.0, 150.0, 160.0),  # cool-down, excluded
    )
    # Distance-weighted over the three reps only: (280+284+288)/3 at equal 400 m.
    assert work_pace_s_per_km(laps) == 284.0


def test_work_pace_none_without_laps() -> None:
    assert work_pace_s_per_km(()) is None


def test_interval_summary_splits_work_from_recovery() -> None:
    laps = (
        _lap(0, 1000.0, 360.0, 150.0, 160.0),  # warm-up
        _lap(1, 400.0, 240.0, 170.0, 180.0),  # work
        _lap(2, 200.0, 600.0, 150.0, 150.0),  # jog
        _lap(3, 400.0, 242.0, 172.0, 182.0),  # work
        _lap(4, 200.0, 600.0, 150.0, 150.0),  # jog
        _lap(5, 400.0, 244.0, 174.0, 184.0),  # work
        _lap(6, 1000.0, 360.0, 150.0, 160.0),  # cool-down
    )
    assert interval_summary(laps) == IntervalSummary(
        work=IntervalGroup("Work", 3, 242.0, 172.0, 182.0),
        recovery=IntervalGroup("Recovery", 2, 600.0, 150.0, 150.0),
        hr_drift=4.0,
        pace_cv=0.7,
    )


def test_work_reps_skips_untracked_and_short_laps() -> None:
    untracked = LapSplit(
        index=6, seconds=300, distance_m=0.0, pace_s_per_km=None, avg_hr=150.0
    )
    laps = (
        _lap(0, 2500.0, 360.0, 130.0, 160.0),  # warm-up
        _lap(1, 1000.0, 240.0, 165.0, 180.0),
        _lap(2, 150.0, 600.0, 150.0, 150.0),  # jog under 200 m
        _lap(3, 1000.0, 241.0, 168.0, 182.0),
        _lap(4, 150.0, 600.0, 150.0, 150.0),
        _lap(5, 130.0, 225.0, 160.0, 190.0),  # 30 s rep
        untracked,
        _lap(7, 1200.0, 450.0, 137.0, 155.0),  # cool-down
    )
    assert work_reps(laps) == (laps[1], laps[3])


def test_interval_summary_none_without_recovery_between_reps() -> None:
    # A steady run auto-split into same-pace km laps has no recovery -> not intervals.
    laps = tuple(_lap(i, 1000.0, 300.0 + i, 150.0, 170.0) for i in range(5))
    assert interval_summary(laps) is None
