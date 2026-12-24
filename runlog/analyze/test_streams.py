"""Unit tests for per-run stream analysis (GAP, climb, pacing)."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from runlog.analyze import streams
from runlog.analyze.streams import ClimbStats, PacingStats, StreamSample
from runlog.db import store
from runlog.domain import Activity, ActivityId, ActivityRecord, SourceId, StreamPoint


def _sample(offset: int, dist: float, alt: float | None = None) -> StreamSample:
    return StreamSample(
        offset_s=offset,
        distance_m=dist,
        altitude_m=alt,
        lat=None,
        lng=None,
        hr=None,
        velocity_mps=None,
    )


def _hr_sample(offset: int, hr: float | None) -> StreamSample:
    return StreamSample(
        offset_s=offset,
        distance_m=float(offset),
        altitude_m=None,
        lat=None,
        lng=None,
        hr=hr,
        velocity_mps=None,
    )


def test_lap_hr_stats_max_per_lap_window() -> None:
    # Two laps ending at 10 s and 20 s: max HR per window, plus a lap with no HR.
    stream = [
        _hr_sample(2, 150.0),
        _hr_sample(8, 165.0),  # lap 0 max
        _hr_sample(12, 170.0),
        _hr_sample(18, 175.0),  # lap 1 max
        _hr_sample(25, 140.0),  # past last boundary -> falls in the final lap
    ]
    assert streams.lap_hr_stats(stream, [10, 20, 30]) == [165.0, 175.0, 140.0]


def test_lap_hr_stats_empty_lap_is_none() -> None:
    stream = [_hr_sample(2, 150.0), _hr_sample(4, 160.0)]
    # Second lap (10-20 s) has no samples -> None.
    assert streams.lap_hr_stats(stream, [10, 20]) == [160.0, None]


@pytest.mark.parametrize(
    ("grade", "expected"),
    [(0.0, 1.0), (0.10, 1.658), (-0.10, 0.598)],
)
def test_grade_adjust_factor_matches_minetti(grade: float, expected: float) -> None:
    assert streams.grade_adjust_factor(grade) == pytest.approx(expected, abs=0.01)


def test_grade_adjusted_pace_equals_raw_pace_on_flat() -> None:
    # 100 m at 2 m/s (500 s/km), dead flat -> GAP == raw pace == 500 s/km.
    flat = [_sample(d // 2, float(d), alt=42.0) for d in range(0, 101, 10)]
    assert streams.grade_adjusted_pace_s_per_km(flat) == pytest.approx(500.0)


def test_grade_adjusted_pace_is_faster_than_raw_uphill() -> None:
    # 100 m at 2 m/s climbing 1 m per 10 m (10% grade): GAP credits the effort,
    # so flat-equivalent pace is faster (smaller s/km) than the raw 500 s/km.
    uphill = [_sample(d // 2, float(d), alt=float(d) / 10) for d in range(0, 101, 10)]
    gap = streams.grade_adjusted_pace_s_per_km(uphill)
    assert gap == pytest.approx(500.0 / streams.grade_adjust_factor(0.10), abs=1.0)


def test_grade_adjusted_pace_rejects_corrupted_stream() -> None:
    # 50 m of distance spread over 100000 s (a paused workout): the implied pace
    # is absurd, so it is dropped rather than skewing the trend.
    corrupted = [_sample(0, 0.0, alt=10.0), _sample(100_000, 50.0, alt=10.0)]
    assert streams.grade_adjusted_pace_s_per_km(corrupted) is None


def test_climb_stats_sums_ascent_and_rate() -> None:
    # 100 m climbing 10 m total in 50 s -> VAM 10 m / (50/3600 h) = 720 m/h.
    uphill = [_sample(d // 2, float(d), alt=float(d) / 10) for d in range(0, 101, 10)]
    assert streams.climb_stats(uphill) == ClimbStats(
        ascent_m=10.0, descent_m=0.0, vam_m_per_h=720.0, longest_climb_m=10.0
    )


def test_pacing_stats_detects_negative_split() -> None:
    # First km at 1 m/s (1000 s), second km at 2 m/s (500 s).
    first_km = [_sample(d, float(d)) for d in range(0, 1001, 100)]
    second_km = [_sample(1000 + i * 50, 1000.0 + i * 100) for i in range(1, 11)]
    assert streams.pacing_stats([*first_km, *second_km]) == PacingStats(
        even_cv=0.333, negative_split_pct=50.0
    )


def test_pacing_accessors_pull_fields_or_none() -> None:
    first_km = [_sample(d, float(d)) for d in range(0, 1001, 100)]
    second_km = [_sample(1000 + i * 50, 1000.0 + i * 100) for i in range(1, 11)]
    full = [*first_km, *second_km]
    assert streams.pacing_negative_split_pct(full) == 50.0
    assert streams.pacing_evenness_cv(full) == 0.333
    # Under a kilometre there are fewer than two splits, so both return None.
    short = [_sample(d, float(d)) for d in range(0, 501, 100)]
    assert streams.pacing_negative_split_pct(short) is None
    assert streams.pacing_evenness_cv(short) is None


def _store_run_with_stream(count: int = 10) -> tuple[sqlite3.Connection, ActivityId]:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, velocity_mps=3.0)
        for i in range(count)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("s:1"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=float(count) * 3.0,
                moving_s=count,
                avg_pace_s_per_km=333.0,
            ),
            stream=stream,
        ),
    )
    row = conn.execute("SELECT id FROM activities").fetchone()
    return conn, ActivityId(int(row[0]))


def test_stream_cache_memoizes_within_scope() -> None:
    conn, activity_id = _store_run_with_stream()
    with streams.stream_cache(conn):
        first = streams.full_stream(conn, activity_id)
        conn.execute("DELETE FROM stream_points")
        # Still served from the cache, so the mid-scope deletion is not observed.
        second = streams.full_stream(conn, activity_id)
    assert first and second == first
    # Outside the cache the deletion is visible, proving the scope closed.
    assert streams.full_stream(conn, activity_id) == []


def test_full_stream_cleans_implausible_samples() -> None:
    conn, activity_id = _store_run_with_stream(0)
    conn.executemany(
        "INSERT INTO stream_points "
        "(activity_id, seq, offset_s, distance_m, hr, velocity_mps) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (int(activity_id), 0, 0, 0.0, 150.0, 3.0),  # plausible
            (int(activity_id), 1, 1, 3.0, 0.0, 50.0),  # HR dropout + GPS glitch
        ],
    )
    cleaned = streams.full_stream(conn, activity_id)
    assert [(s.hr, s.velocity_mps) for s in cleaned] == [(150.0, 3.0), (None, None)]


def test_full_stream_reads_a_linked_twins_trace() -> None:
    # The canonical Strava row carries no stream; its Apple twin does. Loading by
    # the canonical id must find the twin's trace rather than return nothing.
    conn, strava_id = _store_run_with_stream(0)  # canonical, stream-less
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="apple_health",
                source_id=SourceId("a:1"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=300.0,
                moving_s=100,
            ),
            stream=tuple(
                StreamPoint(offset_s=i, distance_m=float(i) * 3.0, velocity_mps=3.0)
                for i in range(10)
            ),
        ),
    )
    apple_id = int(
        conn.execute(
            "SELECT id FROM activities WHERE source = 'apple_health'"
        ).fetchone()[0]
    )
    conn.execute(
        "INSERT INTO activity_links "
        "(strava_activity_id, apple_activity_id, match_confidence) VALUES (?, ?, 1.0)",
        (int(strava_id), apple_id),
    )
    assert len(streams.full_stream(conn, strava_id)) == 10


def _cad(offset: int, cadence: float | None) -> StreamSample:
    return StreamSample(
        offset_s=offset,
        distance_m=float(offset),
        altitude_m=None,
        lat=None,
        lng=None,
        hr=None,
        velocity_mps=None,
        cadence=cadence,
    )


def test_lap_cadence_stats_means_per_lap_and_normalizes() -> None:
    # Laps end at 2 and 4; per-leg rpm means (85, 105) double to spm.
    stream = [_cad(0, 80.0), _cad(1, 90.0), _cad(2, 100.0), _cad(3, 110.0)]
    assert streams.lap_cadence_stats(stream, [2, 4]) == [170.0, 210.0]


def test_lap_cadence_stats_none_for_a_lap_without_samples() -> None:
    stream = [_cad(0, 170.0), _cad(1, 172.0)]
    assert streams.lap_cadence_stats(stream, [2, 4]) == [171.0, None]
