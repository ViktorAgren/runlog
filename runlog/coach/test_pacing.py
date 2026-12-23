"""Unit tests for pacing a test by belt speed and heart rate."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from runlog.analyze import metrics, race
from runlog.analyze.test_road_page import build_road
from runlog.coach import pacing
from runlog.coach.pacing import Belt, Checks, EarlierTest, Pacing
from runlog.coach.road import PastTest, Road
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, SourceId, StreamPoint


@pytest.mark.parametrize(
    ("distance_m", "seconds", "expected"),
    [
        # 13.3 all the way takes 45:07, and 13.4 after a slower start 44:53.
        (10000.0, 2700.0, (1.0, 13.1, 13.4, 2692.7)),
        (5000.0, 1200.0, (0.5, 14.8, 15.1, 1194.5)),
        # Exactly the time that 12.3 and then 12.6 take, to the second.
        (10000.0, 2864.0, (1.0, 12.3, 12.6, 2864.1)),
        (10000.0, 2863.0, (1.0, 12.4, 12.7, 2841.5)),
    ],
)
def test_belt_is_the_slowest_that_is_fast_enough(
    distance_m: float, seconds: float, expected: tuple[float, float, float, float]
) -> None:
    found = pacing.belt(distance_m, seconds)
    opening_km, opening_kmh, kmh, took_s = expected
    assert replace(found, seconds=round(found.seconds, 1)) == Belt(
        opening_km=opening_km, opening_kmh=opening_kmh, kmh=kmh, seconds=took_s
    )


def test_belt_never_misses_the_time_and_never_goes_faster_than_it_has_to() -> None:
    for seconds in range(1800, 4200, 7):
        found = pacing.belt(10000.0, seconds)
        slower = found.kmh - 0.1
        would_take = 3600 / (slower - 0.3) + 9 * 3600 / slower
        assert round(found.seconds) <= seconds < round(would_take)


@pytest.mark.parametrize(
    ("distance_m", "expected"),
    [
        (
            10000.0,
            Checks(
                at_km=(3.0, 5.0, 7.0), faster_below=186, slower_from=190, last_part_km=8
            ),
        ),
        (
            5000.0,
            Checks(
                at_km=(1.5, 2.5, 3.5), faster_below=190, slower_from=194, last_part_km=4
            ),
        ),
        (3000.0, None),
    ],
)
def test_checks_sit_where_races_of_that_length_do(
    distance_m: float, expected: Checks | None
) -> None:
    assert pacing.checks(distance_m, hr_max=200.0) == expected


def _add_test(
    conn: sqlite3.Connection, day: date, distance_m: int, hr: tuple[int, int] | None
) -> None:
    """A walk, then a test at 4 m/s with heart rate rising once."""
    walk_s, total_s = 400, 400 + distance_m // 4

    def beats(at_s: int) -> float | None:
        if hr is None:
            return None
        if at_s < walk_s:
            return 120.0
        return float(hr[0] if at_s < (walk_s + total_s) / 2 else hr[1])

    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(day.isoformat()),
                sport_type="Run",
                start_time_utc=datetime(day.year, day.month, day.day, tzinfo=UTC),
                distance_m=float(walk_s + distance_m),
                moving_s=total_s,
            ),
            stream=tuple(
                StreamPoint(
                    offset_s=t,
                    distance_m=float(t if t < walk_s else walk_s + 4 * (t - walk_s)),
                    hr=beats(t),
                )
                for t in range(total_s + 1)
            ),
        ),
    )


def _road(conn: sqlite3.Connection) -> Road:
    """A road with a 10 km test ahead, past the tests in the database."""
    past = tuple(
        PastTest(test=test, needed_s=None, forecast=None)
        for test in race.race_tests(conn, metrics.canonical_run_activities(conn))
    )
    return replace(build_road(), past=past)


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = store.connect(tmp_path / "runlog.db")
    store.init_db(connection)
    return connection


_CHECKS = Checks(
    at_km=(3.0, 5.0, 7.0), faster_below=186, slower_from=190, last_part_km=8.0
)


def test_build_lays_the_last_shorter_test_next_to_a_race(
    conn: sqlite3.Connection,
) -> None:
    _add_test(conn, date(2026, 5, 1), 3000, hr=(180, 190))
    _add_test(conn, date(2026, 6, 1), 5000, hr=(170, 180))
    built = pacing.build(conn, _road(conn), hr_max=200.0)
    assert built is not None and built.earlier is not None
    points = dict(built.earlier.hr)
    assert replace(built, earlier=replace(built.earlier, hr=())) == Pacing(
        checks=_CHECKS,
        hr_max=200.0,
        earlier=EarlierTest(
            day=date(2026, 6, 1),
            distance_m=5000.0,
            seconds=1250.0,
            average_hr=175,
            raced_hr=188,
            was_easier=True,
            hr=(),
        ),
        spread_bpm=4,
    )
    # The 200 m around the middle straddle the rise.
    assert (len(points), [points[km] for km in (0.1, 2.4, 2.5, 2.6, 5.0)]) == (
        50,
        [170, 170, 175, 180, 180],
    )


def test_build_draws_heart_rate_up_to_the_finish_of_a_short_recording(
    conn: sqlite3.Connection,
) -> None:
    # 9,952 m in 2,488 s is 10 km in 2,500 s.
    _add_test(conn, date(2026, 6, 1), 9952, hr=(170, 180))
    built = pacing.build(conn, _road(conn), hr_max=200.0)
    assert built is not None and built.earlier is not None
    points = dict(built.earlier.hr)
    assert (built.earlier.seconds, len(points)) == (2500.0, 100)
    assert (points[5.0], points[10.0]) == (175, 180)


def test_build_prefers_a_test_over_the_same_distance(
    conn: sqlite3.Connection,
) -> None:
    _add_test(conn, date(2026, 3, 1), 10000, hr=(170, 180))
    _add_test(conn, date(2026, 6, 1), 5000, hr=(170, 180))
    built = pacing.build(conn, _road(conn), hr_max=200.0)
    assert built is not None and built.earlier is not None
    assert (built.earlier.day, built.earlier.raced_hr) == (date(2026, 3, 1), 184)


def test_build_is_for_the_first_test_ahead_and_skips_a_longer_one_behind(
    conn: sqlite3.Connection,
) -> None:
    _add_test(conn, date(2026, 6, 1), 10000, hr=(170, 180))
    road = _road(conn)
    trial = replace(road.ahead[0], day=date(2026, 7, 19), distance_m=5000.0)
    ahead = (trial, *road.ahead)
    assert pacing.build(conn, replace(road, ahead=ahead), hr_max=200.0) == Pacing(
        checks=Checks(
            at_km=(1.5, 2.5, 3.5), faster_below=190, slower_from=194, last_part_km=4.0
        ),
        hr_max=200.0,
        spread_bpm=4,
        earlier=None,
    )


def test_build_does_without_a_test_that_has_no_heart_rate(
    conn: sqlite3.Connection,
) -> None:
    _add_test(conn, date(2026, 6, 1), 5000, hr=None)
    assert pacing.build(conn, _road(conn), hr_max=200.0) == Pacing(
        checks=_CHECKS, hr_max=200.0, earlier=None, spread_bpm=4
    )


def test_build_knows_no_race_heart_rate_for_a_three_kilometre_test(
    conn: sqlite3.Connection,
) -> None:
    _add_test(conn, date(2026, 6, 1), 3000, hr=(180, 190))
    road = _road(conn)
    built = pacing.build(conn, road, hr_max=200.0)
    assert built is not None and built.earlier is not None
    assert (built.earlier.raced_hr, built.earlier.was_easier) == (None, False)
    ahead = (replace(road.ahead[0], distance_m=3000.0),)
    assert pacing.build(conn, replace(road, ahead=ahead), hr_max=200.0) is None


def test_build_none_without_a_test_ahead(conn: sqlite3.Connection) -> None:
    _add_test(conn, date(2026, 6, 1), 5000, hr=(170, 180))
    assert pacing.build(conn, replace(_road(conn), ahead=()), hr_max=200.0) is None


# Runners average 188 in 5 km races, most of them within 4 bpm of it.
@pytest.mark.parametrize(("bpm", "expected"), [(179, True), (180, False), (195, False)])
def test_build_calls_a_test_easier_only_below_nearly_every_racer(
    conn: sqlite3.Connection, bpm: int, expected: bool
) -> None:
    _add_test(conn, date(2026, 6, 1), 5000, hr=(bpm, bpm))
    built = pacing.build(conn, _road(conn), hr_max=200.0)
    assert built is not None and built.earlier is not None
    assert built.earlier.was_easier is expected
