"""Unit tests for holding tests and workouts against earlier ones."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from runlog.analyze.test_road_page import build_road
from runlog.coach import then_and_now
from runlog.coach.rep_sessions import Beat, RepSession, Thread
from runlog.coach.road import Road
from runlog.coach.test_pacing import _road
from runlog.coach.then_and_now import Chase, Chaser, Earlier, Repeat, Span, ThenAndNow
from runlog.db import store
from runlog.domain import Activity, ActivityId, ActivityRecord, SourceId, StreamPoint


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = store.connect(tmp_path / "runlog.db")
    store.init_db(connection)
    return connection


def _run_test(
    conn: sqlite3.Connection,
    day: date,
    parts: Sequence[tuple[int, int]],
    hr: float | None,
) -> None:
    """A run in parts of so many seconds and metres, each at an even speed."""
    points, at_s, covered_m = [(0, 0.0)], 0, 0
    for seconds, metres in parts:
        points += [
            (at_s + n, covered_m + metres * n / seconds) for n in range(1, seconds + 1)
        ]
        at_s, covered_m = at_s + seconds, covered_m + metres
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(day.isoformat()),
                sport_type="Run",
                start_time_utc=datetime(day.year, day.month, day.day, tzinfo=UTC),
                distance_m=float(covered_m),
                moving_s=at_s,
            ),
            stream=tuple(
                StreamPoint(offset_s=at, distance_m=metres, hr=hr)
                for at, metres in points
            ),
        ),
    )


def _chases(conn: sqlite3.Connection, road: Road, hr_max: float = 190.0) -> list[Chase]:
    built = then_and_now.build(conn, road, [], hr_max)
    return list(built.chases) if built else []


def _chaser(road: Road, day: date) -> Chaser:
    """The chaser a test should give, without what was measured on the way."""
    test = next(past.test for past in road.past if past.test.effort.when == day)
    return Chaser(test=test, covered_m=(), behind_m=0.0, was_all_out=None)


def _rounded(chase: Chase) -> Chase:
    return replace(
        chase,
        chasers=tuple(
            replace(each, behind_m=round(each.behind_m, 1)) for each in chase.chasers
        ),
    )


def test_build_holds_every_test_against_a_runner_at_goal_pace(
    conn: sqlite3.Connection,
) -> None:
    before, last, jog = date(2026, 4, 1), date(2026, 6, 1), (400, 1000)
    _run_test(conn, before, [jog, (490, 1960), (800, 3040)], hr=170.0)
    _run_test(conn, last, [jog, (1250, 5000), jog], hr=171.0)
    road = _road(conn)
    (chase,) = _chases(conn, road)
    assert _rounded(chase) == Chase(
        distance_m=5000.0,
        goal_s=1230.0,
        chasers=(
            replace(
                _chaser(road, last),
                covered_m=(*range(0, 5000, 40), 5000),
                behind_m=80.0,
                was_all_out=True,
            ),
            replace(
                _chaser(road, before),
                covered_m=(*range(0, 1960, 40), *range(1960, 5000, 38), 5000),
                behind_m=228.0,
                was_all_out=False,
            ),
        ),
    )


def test_build_measures_each_distance_and_each_test_on_its_own(
    conn: sqlite3.Connection,
) -> None:
    _run_test(conn, date(2026, 5, 1), [(1250, 5000)], hr=180.0)
    _run_test(conn, date(2026, 5, 15), [(750, 3000)], hr=None)
    _run_test(conn, date(2026, 6, 1), [(720, 3000)], hr=None)
    # Goal pace takes 738 s over 3 km. It has 73 m left when the faster test finishes,
    # and the slower one has 48 m left when goal pace does.
    assert [
        (chase.distance_m, chase.goal_s, [each.behind_m for each in chase.chasers])
        for chase in map(_rounded, _chases(conn, _road(conn)))
    ] == [(3000.0, 738.0, [-73.2, 48.0]), (5000.0, 1230.0, [80.0])]


@pytest.mark.parametrize("walk", [(), ((60, 60),)], ids=["alone", "between walks"])
def test_build_lets_a_recording_that_stops_short_finish(
    conn: sqlite3.Connection, walk: tuple[tuple[int, int], ...]
) -> None:
    # 2,990 m in 718 s is 3 km in 720.4 s, so there is a point at 720 s and at the end.
    _run_test(conn, date(2026, 6, 1), [*walk, (718, 2990), *walk], hr=None)
    (chase,) = _chases(conn, _road(conn))
    (short,) = chase.chasers
    assert short.was_all_out is None
    points = short.covered_m
    assert (len(points), points[:3], points[-2:]) == (74, (0, 42, 83), (2998, 3000))


@pytest.mark.parametrize(
    ("parts", "bpm", "expected"),
    [
        pytest.param([(700, 3000)], 180, True, id="3 km"),
        pytest.param([(700, 3000)], 179, False, id="3 km, easier"),
        pytest.param([(1250, 5000)], 180, True, id="5 km"),
        pytest.param([(1250, 5000)], 179, False, id="5 km, easier"),
        pytest.param([(2600, 10000)], 176, True, id="10 km"),
        pytest.param([(2600, 10000)], 175, False, id="10 km, easier"),
    ],
)
def test_build_calls_a_test_all_out_from_where_nearly_everyone_races_it(
    conn: sqlite3.Connection, parts: list[tuple[int, int]], bpm: int, expected: bool
) -> None:
    _run_test(conn, date(2026, 6, 1), parts, hr=float(bpm))
    (chase,) = _chases(conn, _road(conn), hr_max=200.0)
    assert [chaser.was_all_out for chaser in chase.chasers] == [expected]


def _ran(
    day: int,
    thread: Thread | None = "Threshold",
    rep_s: float = 240.0,
    beats: Sequence[Sequence[Beat]] = (),
) -> RepSession:
    return RepSession(
        day=date(2026, 6, day),
        activity_id=ActivityId(day),
        thread=thread,
        count=4,
        rep_s=rep_s,
        pace_s=270.0,
        peak_hr=171.0,
        is_indoor=True,
        is_timed=True,
        beats=tuple(map(tuple, beats)),
    )


def _repeats(
    conn: sqlite3.Connection, history: Sequence[RepSession]
) -> tuple[Repeat, ...]:
    built = then_and_now.build(conn, replace(build_road(), past=()), history, 190.0)
    return built.repeats if built else ()


def test_build_holds_the_last_workout_against_those_of_its_kind(
    conn: sqlite3.Connection,
) -> None:
    history = [
        _ran(1),
        _ran(2, "VO2"),
        _ran(3, None),
        _ran(4, "Goal pace", rep_s=60.0),
        _ran(8, rep_s=120.0),
        _ran(9, rep_s=119.0),
        _ran(10, "Goal pace", rep_s=59.0),
        _ran(15),
    ]
    assert _repeats(conn, history) == (
        Repeat(
            thread="Threshold",
            now=_ran(15),
            earlier=(
                Earlier(ran=_ran(8, rep_s=120.0), compared=(), bpm_change=None),
                Earlier(ran=_ran(1), compared=(), bpm_change=None),
            ),
        ),
    )


def test_build_leaves_out_a_workout_saved_as_two_recordings(
    conn: sqlite3.Connection,
) -> None:
    halves = [_ran(8), replace(_ran(8, "VO2"), activity_id=ActivityId(80))]
    strides = replace(_ran(15, rep_s=30.0), activity_id=ActivityId(150))
    history = [_ran(1), _ran(2, "VO2"), *halves, _ran(15), strides, _ran(16, "VO2")]
    assert [
        (
            repeat.thread,
            repeat.now.day.day,
            [each.ran.day.day for each in repeat.earlier],
        )
        for repeat in _repeats(conn, history)
    ] == [("Threshold", 15, [1]), ("VO2", 16, [2])]


def _rep(*parts: tuple[int, int]) -> tuple[Beat, ...]:
    """Heart rate every ten seconds, from the levels it had for so many seconds."""
    levels = [bpm for seconds, bpm in parts for _step in range(seconds // 10)]
    return tuple((n * 10, bpm) for n, bpm in enumerate(levels) if bpm)


@pytest.mark.parametrize(
    ("now", "then", "compared", "bpm_change"),
    [
        pytest.param(
            [_rep((180, 150), (10, 165), (50, 171))],
            [_rep((180, 165), (60, 173))],
            *([(180, 240)], -3.0),
            id="only the last minute counts",
        ),
        pytest.param(
            [_rep((180, 150), (60, 171))],
            [_rep((180, 160), (60, 170), (120, 178))],
            *([(180, 240)], 1.0),
            id="the last one both had",
        ),
        pytest.param(
            [_rep((240, 170)), _rep((240, 174))],
            [_rep((240, 171)), _rep((240, 172)), _rep((240, 190))],
            *([(180, 240), (180, 240)], 0.5),
            id="the reps both had",
        ),
        pytest.param(
            [_rep((180, 170)), _rep((170, 174))],
            [_rep((240, 165)), _rep((240, 165))],
            *([(120, 180), None], 5.0),
            id="three minutes is long enough",
        ),
        pytest.param(
            [_rep((240, 170)), _rep((240, 0)), _rep((240, 170))],
            [_rep((240, 168)), _rep((240, 168)), _rep((120, 168), (120, 0), (60, 175))],
            *([(180, 240), None, None], 2.0),
            id="heart rate that dropped out",
        ),
        pytest.param([], [_rep((240, 170))], [], None, id="no heart rate now"),
        pytest.param([_rep((240, 170))], [], [], None, id="none then"),
    ],
)
def test_build_compares_heart_rate_over_the_last_shared_minute_of_each_rep(
    conn: sqlite3.Connection,
    now: list[tuple[Beat, ...]],
    then: list[tuple[Beat, ...]],
    compared: list[Span | None],
    bpm_change: float | None,
) -> None:
    history = [_ran(1, beats=then), _ran(8, beats=now)]
    (repeat,) = _repeats(conn, history)
    assert repeat.earlier == (
        Earlier(ran=history[0], compared=tuple(compared), bpm_change=bpm_change),
    )


def test_build_none_without_anything_to_compare(conn: sqlite3.Connection) -> None:
    # The road's own tests here have no recordings.
    assert then_and_now.build(conn, build_road(), [_ran(1)], 190.0) is None
    both = then_and_now.build(conn, build_road(), [_ran(1), _ran(8)], 190.0)
    assert both == ThenAndNow(chases=(), repeats=_repeats(conn, [_ran(1), _ran(8)]))
