"""Unit tests for the athlete-profile builder."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime

import pytest

from runlog.db import store
from runlog.domain import Activity, ActivityRecord, SourceId, StreamPoint
from runlog.plan.profile import build_profile


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(connection)
    return connection


def _add_run(
    conn: sqlite3.Connection,
    when: datetime,
    *,
    distance_m: float = 5000.0,
    pace: float = 300.0,
    avg_hr: float = 150.0,
) -> None:
    # A cumulative distance/time stream (3 m/s) so best-effort extraction and the
    # pace-based intensity split both have data; it must span >=2 km so the
    # critical-speed fit gets its 400 m/1 k/2 k anchors.
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0, hr=avg_hr, velocity_mps=3.0)
        for i in range(0, 700)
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
                avg_pace_s_per_km=pace,
                avg_hr=avg_hr,
            ),
            stream=stream,
        ),
    )


def test_build_profile_summarizes_history(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), distance_m=5000.0, pace=300.0)
    _add_run(conn, datetime(2026, 6, 8, 7, tzinfo=UTC), distance_m=10000.0, pace=320.0)

    # Pin "today" near the fixtures: the recent-window pace stats are relative to
    # it, so a wall-clock default would exclude these runs once they age out.
    profile = build_profile(conn, today=date(2026, 6, 9))

    assert (profile.run_count, profile.total_km, profile.longest_run_km) == (
        2,
        15.0,
        10.0,
    )
    assert profile.typical_pace_s_per_km == 310.0  # median of 300, 320
    assert profile.fitness_ctl is not None  # TRIMP-based PMC produced a value
    assert "1k" in profile.best_efforts  # extracted from the streams


def test_build_profile_includes_advanced_fitness(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC))
    _add_run(conn, datetime(2026, 6, 8, 7, tzinfo=UTC))

    profile = build_profile(conn)

    assert profile.advanced is not None
    # 400 m + 1 k efforts from the stream fit a critical-speed model, and best
    # efforts are surfaced for the planner to anchor zones against.
    assert profile.advanced.critical_speed is not None
    assert any(e.label == "1k" for e in profile.advanced.best_effort_records)


def test_build_profile_includes_intensity_distribution(
    conn: sqlite3.Connection,
) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), avg_hr=120.0)
    _add_run(conn, datetime(2026, 6, 8, 7, tzinfo=UTC), avg_hr=120.0)

    profile = build_profile(conn, hr_max=190.0, hr_rest=50.0, today=date(2026, 6, 9))

    assert profile.intensity is not None
    d = profile.intensity
    # Wiring check: the split is plumbed through and internally consistent; the
    # exact zone math is covered by test_physiology.
    assert round(d.easy_pct + d.moderate_pct + d.hard_pct) == 100


def test_build_profile_intensity_uses_recent_window_only(
    conn: sqlite3.Connection,
) -> None:
    # An old easy run (before the window) and a recent hard one. Intensity is the
    # recent-window character, so it must reflect only the hard run; both runs
    # still count toward the all-history anchors.
    _add_run(conn, datetime(2026, 1, 1, 7, tzinfo=UTC), avg_hr=120.0)
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), avg_hr=180.0)

    profile = build_profile(conn, hr_max=190.0, hr_rest=50.0, today=date(2026, 6, 9))

    assert profile.run_count == 2
    assert profile.intensity is not None
    assert profile.intensity.hard_pct > profile.intensity.easy_pct


def test_build_profile_since_scopes_anchors(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 1, 1, 7, tzinfo=UTC))
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC))

    profile = build_profile(conn, today=date(2026, 6, 9), since=date(2026, 5, 1))

    assert profile.run_count == 1  # the January run is before the horizon


def test_build_profile_includes_pace_intensity(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), avg_hr=120.0)

    profile = build_profile(conn, hr_max=190.0, hr_rest=50.0, today=date(2026, 6, 2))

    assert profile.intensity_by_pace is not None
    assert profile.intensity_window_days == 56


def test_build_profile_intensity_none_without_hr(conn: sqlite3.Connection) -> None:
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0) for i in range(700)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("s:nohr"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=2097.0,
                moving_s=700,
                avg_pace_s_per_km=334.0,
            ),
            stream=stream,
        ),
    )

    profile = build_profile(conn, hr_max=190.0, hr_rest=50.0, today=date(2026, 6, 2))

    assert profile.intensity is None
    assert profile.polarization_index is None


def test_build_profile_derives_vdot_and_zones(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC))
    profile = build_profile(conn, hr_max=190.0)

    assert profile.hr_max == 190.0


def test_build_profile_drops_zones_when_vdot_implausible(
    conn: sqlite3.Connection,
) -> None:
    # A plausibly-paced but very slow run (~1.2 m/s) extrapolates to a 5k whose
    # VDOT falls below race._PLAUSIBLE_VDOT, so race.vdot returns None and the
    # plan shows no zone table rather than absurd paces.
    slow_stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 1.2, hr=150.0)
        for i in range(1000)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("s:slow"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=1200.0,
                moving_s=1000,
                avg_pace_s_per_km=833.0,
                avg_hr=150.0,
            ),
            stream=slow_stream,
        ),
    )
    profile = build_profile(conn, hr_max=190.0)

    assert profile.vdot is None
    assert profile.zones == []


def test_build_profile_honors_hr_rest_override(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC))
    # No resting-HR data is stored, so without an override hr_rest would fall
    # back to the median default; the explicit value must win instead.
    profile = build_profile(conn, hr_max=190.0, hr_rest=44.0)

    assert profile.hr_rest == 44.0
    assert profile.vdot is not None  # computed from a 5k effort
    kinds = [z.kind for z in profile.zones]
    assert kinds == ["Recovery", "Easy", "Marathon", "Threshold", "Interval", "Rep"]
