"""Unit tests for rolling-baseline anomaly detection."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime, timedelta

from runlog.analyze import anomaly, metrics
from runlog.analyze.anomaly import Anomaly, Direction, RedFlagDay
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, Lap, SourceId


def _steady(start: date, value: float, days: int) -> list[tuple[date, float]]:
    """A flat baseline series of ``days`` identical readings."""
    return [(start + timedelta(days=i), value) for i in range(days)]


# Baseline alternating 48/52: median 50, MAD 2, so robust sigma = 1.4826*2.
def _wobble_baseline() -> list[tuple[date, float]]:
    return [
        (date(2026, 1, 1) + timedelta(days=i), 48.0 + (i % 2) * 4.0) for i in range(20)
    ]


def test_detect_series_flags_high_spike_after_stable_baseline() -> None:
    spike_day = date(2026, 1, 1) + timedelta(days=20)
    series = [*_wobble_baseline(), (spike_day, 65.0)]

    # (65 - 50) / (1.4826 * 2) = 5.06 robust sigmas above the baseline median.
    assert anomaly.detect_series(series, "resting_hr", Direction.HIGH) == [
        Anomaly(
            day=spike_day,
            metric="resting_hr",
            value=65.0,
            baseline=50.0,
            deviation=5.06,
            direction=Direction.HIGH,
        )
    ]


def test_detect_series_ignores_spike_in_the_unwatched_direction() -> None:
    # A LOW-direction detector must not flag an upward spike.
    series = [*_wobble_baseline(), (date(2026, 1, 21), 65.0)]

    assert anomaly.detect_series(series, "resting_hr", Direction.LOW) == []


def test_detect_series_skips_days_without_enough_baseline() -> None:
    # Only three prior readings -> below the minimum baseline, nothing judged.
    series = _steady(date(2026, 1, 1), 50.0, 3) + [(date(2026, 1, 4), 90.0)]

    assert anomaly.detect_series(series, "resting_hr", Direction.HIGH) == []


def test_red_flag_days_requires_two_distinct_signals() -> None:
    flag_day = date(2026, 2, 10)
    other_day = date(2026, 2, 11)
    anomalies = [
        Anomaly(flag_day, "resting_hr", 62.0, 50.0, 4.0, Direction.HIGH),
        Anomaly(flag_day, "hrv_sdnn", 30.0, 60.0, -4.0, Direction.LOW),
        Anomaly(other_day, "spo2", 0.90, 0.97, -3.0, Direction.LOW),
    ]

    assert anomaly.red_flag_days(anomalies) == [
        RedFlagDay(day=flag_day, metrics=("hrv_sdnn", "resting_hr"))
    ]


def _laps(*splits: tuple[int, float, float | None, float]) -> tuple[Lap, ...]:
    return tuple(
        Lap(
            lap_index=i,
            elapsed_s=seconds,
            distance_m=metres,
            avg_pace_s_per_km=pace,
            avg_hr=hr,
        )
        for i, (seconds, metres, pace, hr) in enumerate(splits)
    )


def _store_run(
    conn: sqlite3.Connection,
    day: date,
    avg_hr: float,
    laps: tuple[Lap, ...] = (),
    *,
    distance_m: float = 10000.0,
    moving_s: int = 3000,
) -> None:
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(day.isoformat()),
                sport_type="Run",
                start_time_utc=datetime(day.year, day.month, day.day, 7, tzinfo=UTC),
                distance_m=distance_m,
                moving_s=moving_s,
                avg_hr=avg_hr,
                avg_pace_s_per_km=moving_s / (distance_m / 1000),
            ),
            laps=laps,
        ),
    )


def test_performance_anomalies_skips_interval_sessions() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    # Eight steady 10 km runs at 200 m/min, alternating 160/165 bpm: EF 1.25 or
    # 1.212, so the baseline median is 1.231 with a MAD of 0.019.
    for day in range(1, 9):
        _store_run(conn, date(2026, 12, day), 160.0 if day % 2 else 165.0)
    # Activity #16410: its jogs, unmeasured 0 m lap and cool-down drag the
    # whole-session efficiency to 1.113 (-4.2 sigma), yet it is an interval set.
    rep_and_jog = ((240, 1000.0, 240.0, 166.0), (90, 150.0, 600.0, 150.0))
    intervals = _laps(
        (974, 2700.0, 360.0, 130.0),
        *(rep_and_jog * 5),
        (325, 0.0, None, 151.0),
        (559, 1240.0, 450.0, 137.0),
    )
    _store_run(
        conn, date(2026, 12, 9), 149.0, intervals, distance_m=9880.0, moving_s=3574
    )
    # A steady run at 190 bpm: EF 1.053, (1.053 - 1.231) / (1.4826 * 0.019) sigma.
    _store_run(conn, date(2026, 12, 10), 190.0)

    runs = metrics.canonical_run_activities(conn)
    assert anomaly.performance_anomalies(conn, runs) == [
        Anomaly(
            day=date(2026, 12, 10),
            metric="efficiency_factor",
            value=1.053,
            baseline=1.23,
            deviation=-6.32,
            direction=Direction.LOW,
        )
    ]
