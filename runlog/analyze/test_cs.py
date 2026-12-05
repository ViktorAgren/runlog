"""Unit tests for the Critical Speed model."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from runlog.analyze import cs, metrics
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, SourceId, StreamPoint

# A known athlete: CS = 5 m/s, D' = 200 m. Then t = (d - 200) / 5 for each d.
_CS = 5.0
_D_PRIME = 200.0


def _effort(distance_m: float) -> cs.CsPoint:
    return cs.CsPoint(distance_m=distance_m, seconds=(distance_m - _D_PRIME) / _CS)


class TestFitCs:
    def test_recovers_known_cs_and_d_prime(self) -> None:
        points = [_effort(d) for d in (400.0, 1000.0, 2000.0, 5000.0)]
        model = cs.fit_cs(points)
        assert model is not None
        # Collinear efforts: exact fit, zero-width CIs, and a short effort that
        # clearly outruns CS, so D' is anchored.
        assert (
            model.cs_mps,
            model.d_prime_m,
            model.r,
            model.cs_ci,
            model.d_prime_ci,
            model.d_prime_trustworthy,
        ) == (5.0, 200.0, 1.0, (5.0, 5.0), (200.0, 200.0), True)

    def test_scattered_efforts_widen_the_cs_interval(self) -> None:
        points = [
            cs.CsPoint(distance_m=400.0, seconds=70.0),
            cs.CsPoint(distance_m=1000.0, seconds=210.0),
            cs.CsPoint(distance_m=2000.0, seconds=470.0),
            cs.CsPoint(distance_m=5000.0, seconds=1300.0),
        ]
        model = cs.fit_cs(points)
        assert model is not None
        assert model.cs_ci is not None
        lo, hi = model.cs_ci
        assert lo < model.cs_mps < hi

    def test_predict_seconds_inverts_the_line(self) -> None:
        model = cs.fit_cs([_effort(d) for d in (400.0, 1000.0, 5000.0)])
        assert model is not None
        # t(3000 m) = (3000 - 200) / 5 = 560 s.
        assert model.predict_seconds(3000.0) == 560.0

    def test_predict_none_inside_anaerobic_reserve(self) -> None:
        model = cs.fit_cs([_effort(d) for d in (400.0, 1000.0, 5000.0)])
        assert model is not None
        assert model.predict_seconds(_D_PRIME - 1) is None

    def test_d_prime_untrustworthy_when_short_effort_is_not_near_sprint(self) -> None:
        # Every effort runs near 4 m/s, so the fastest barely exceeds CS and the
        # anaerobic reserve is unanchored.
        points = [cs.CsPoint(d, (d - 100.0) / 4.0) for d in (580.0, 1300.0, 4900.0)]
        model = cs.fit_cs(points)
        assert model is not None
        assert (model.cs_mps, model.d_prime_m, model.d_prime_trustworthy) == (
            4.0,
            100.0,
            False,
        )

    def test_none_with_fewer_than_three_points(self) -> None:
        assert cs.fit_cs([_effort(1000.0)]) is None
        assert cs.fit_cs([_effort(400.0), _effort(1000.0)]) is None

    def test_none_when_slope_non_positive(self) -> None:
        # Longer distances taking *less* time -> negative slope -> no model.
        points = [
            cs.CsPoint(distance_m=1000.0, seconds=400.0),
            cs.CsPoint(distance_m=2000.0, seconds=300.0),
            cs.CsPoint(distance_m=3000.0, seconds=200.0),
        ]
        assert cs.fit_cs(points) is None


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(connection)
    return connection


def _add_run_with_stream(
    conn: sqlite3.Connection, when: datetime, speed_mps: float
) -> None:
    # Constant-velocity 6 km run: cumulative distance = speed * offset each second.
    seconds = int(6000 / speed_mps)
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=speed_mps * i, velocity_mps=speed_mps)
        for i in range(seconds + 1)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(f"strava:{when.isoformat()}"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=6000.0,
                moving_s=seconds,
                avg_pace_s_per_km=1000 / speed_mps,
            ),
            stream=stream,
        ),
    )


def test_critical_speed_fits_from_constant_velocity_stream(
    conn: sqlite3.Connection,
) -> None:
    # A single 4 m/s run: every distance is covered at 4 m/s, so the best-effort
    # points are collinear through the origin -> CS = 4 m/s, D' = 0 m.
    _add_run_with_stream(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), speed_mps=4.0)
    runs = metrics.canonical_run_activities(conn)
    model = cs.critical_speed(conn, runs)
    assert model is not None
    assert (model.cs_mps, model.d_prime_m) == (4.0, 0.0)


def test_critical_speed_series_fits_window_bests_over_time(
    conn: sqlite3.Connection,
) -> None:
    from datetime import date

    # A 4 m/s run, then a faster 5 m/s run; a window covering both takes the
    # faster best efforts, so the latest sampled critical speed is 5 m/s.
    _add_run_with_stream(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), speed_mps=4.0)
    _add_run_with_stream(conn, datetime(2026, 7, 31, 7, tzinfo=UTC), speed_mps=5.0)
    runs = metrics.canonical_run_activities(conn)

    series = cs.critical_speed_series(
        conn, runs, today=date(2026, 10, 1), window_days=120, step_days=14
    )

    assert series
    assert series[-1][1].cs_mps == 5.0

    # LT2 is the CS velocity in km/h (5 m/s = 18 km/h); LT1 is 0.88 of it.
    lt = cs.lactate_threshold_speeds(series)
    assert lt[-1] == (series[-1][0], round(18.0 * cs.LT1_OF_LT2, 2), 18.0)
