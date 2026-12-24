"""Unit tests for the road to the goal race."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from runlog.analyze import metrics
from runlog.analyze.analytics import EffortRecord
from runlog.analyze.forecast import RaceForecast
from runlog.analyze.race import RaceTest
from runlog.coach import road
from runlog.coach.road import Line, NextTest, PastTest, Road
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, RaceGoal, SourceId, StreamPoint
from runlog.plan import schedule

# The checkpoint sits halfway between the June test and the race.
_PLAN = """# Plan 2026-06-08

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jun 8 | Mon | Easy | 6:00-6:30/km | ≤150 | 40 min |
| Jul 2 | Thu | 10k CHECKPOINT | by feel | max | 10 k TT |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""
_JUNE, _JULY, _AUGUST = date(2026, 6, 1), date(2026, 7, 2), date(2026, 8, 2)


def _schedule(text: str = _PLAN) -> schedule.PlanSchedule:
    return schedule.parse_schedule(text, Path("p.md"), date(2026, 6, 8))


def _store(*tests: tuple[date, float, int]) -> sqlite3.Connection:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    for day, metres, seconds in tests:
        start = datetime(day.year, day.month, day.day, 7, tzinfo=UTC)
        store.store_record(
            conn,
            ActivityRecord(
                activity=Activity(
                    source="strava",
                    source_id=SourceId(day.isoformat()),
                    sport_type="Run",
                    start_time_utc=start,
                    distance_m=metres,
                    moving_s=seconds,
                ),
                stream=tuple(
                    StreamPoint(offset_s=t, distance_m=metres * t / seconds, hr=175.0)
                    for t in range(seconds + 1)
                ),
            ),
        )
    return conn


def _road(
    *tests: tuple[date, float, int], today: date, plan: str = _PLAN
) -> Road | None:
    conn = _store(*tests)
    runs = metrics.canonical_run_activities(conn)
    return road.build_road(conn, _schedule(plan), runs, today)


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        (_PLAN, (_JUNE, _AUGUST, 2460.0, 49.0)),
        (_PLAN.replace("10k RACE", "Long"), None),
    ],
)
def test_goal_line_runs_from_the_last_test_before_the_plan(
    plan: str, expected: tuple[date, date, float, float] | None
) -> None:
    conn = _store((_JUNE, 5000.0, 1250), (_JULY, 10000.0, 2460))
    runs = metrics.canonical_run_activities(conn)
    line = road.goal_line(conn, _schedule(plan), runs)
    # Halfway between VDOT 47.48 and 50.47 on the day of the checkpoint.
    assert expected == (
        line
        and (
            line.start.effort.when,
            line.race_day,
            line.target_s,
            round(line.vdot(_JULY), 1),
        )
    )


def test_build_road_draws_the_line_from_the_last_test_before_the_plan() -> None:
    built = _road((_JUNE, 5000.0, 1250), today=date(2026, 6, 20))
    assert built is not None
    checkpoint, race_day = built.ahead
    # Halfway between VDOT 47.48 (5k in 20:50) and 50.47 (10k in 41:00) is 42:04.
    assert (
        built.line.start.effort.when,
        [(t.test.effort.label, t.needed_s, t.forecast) for t in built.past],
        (checkpoint.day, round(checkpoint.needed_s, 1)),
        (race_day.day, round(race_day.needed_s, 1)),
        built.behind_s,
    ) == (
        _JUNE,
        [("5k", None, None)],
        (_JULY, 2524.0),
        (_AUGUST, 2460.0),
        None,
    )
    predicted = checkpoint.forecast
    assert predicted is not None
    assert [
        round(s, 1) for s in (predicted.low_s, predicted.predicted_s, predicted.high_s)
    ] == [2591.6, 2598.9, 2606.2]


def test_build_road_holds_a_test_against_the_line_without_hindsight() -> None:
    built = _road((_JUNE, 5000.0, 1250), (date(2026, 7, 1), 10000.0, 2550), today=_JULY)
    assert built is not None
    checkpoint = built.past[-1]
    assert checkpoint.forecast is not None
    # Run a day early, the checkpoint is done, and only the June test predicted it.
    assert (
        [t.day for t in built.ahead],
        round(checkpoint.forecast.predicted_s, 1),
        round(checkpoint.needed_s or 0),
        round(built.behind_s or 0),
    ) == ([_AUGUST], 2598.9, 2526, 24)


def test_build_road_keeps_the_line_whatever_the_next_test_shows() -> None:
    # So much better, so soon, that June's run would no longer count as a test.
    tested = date(2026, 6, 29)
    built = _road((_JUNE, 5000.0, 1250), (tested, 10000.0, 2460), today=_JULY)
    assert built is not None
    assert (
        built.line.start.effort.when,
        [past.test.effort.when for past in built.past],
        round(built.past[-1].needed_s or 0, 1),
        built.standing,
    ) == (_JUNE, [_JUNE, tested], 2530.3, "ON TRACK")


@pytest.mark.parametrize(
    ("tests", "plan"),
    [
        ([], _PLAN),  # nothing to start the line from
        ([(date(2026, 6, 20), 5000.0, 1250)], _PLAN),  # nor before the plan began
        ([(_JUNE, 5000.0, 1250)], _PLAN.replace("4:06/km", "by feel")),
        ([(_JUNE, 5000.0, 1250)], "# Plan 2026-06-08"),
    ],
)
def test_build_road_none_without_a_line_to_draw(
    tests: list[tuple[date, float, int]], plan: str
) -> None:
    assert _road(*tests, today=date(2026, 6, 25), plan=plan) is None


_START = PastTest(
    test=RaceTest(effort=EffortRecord("5k", 5000.0, 1250.0, _JUNE, 170.0), vdot=47.48),
    needed_s=None,
    forecast=None,
)
_AHEAD = NextTest(
    day=_JULY,
    distance_m=10000.0,
    needed_s=2524.0,
    forecast=RaceForecast(
        goal=RaceGoal(day=_JULY, distance_m=10000.0, target_s=None),
        predicted_s=2599.0,
        low_s=2592.0,
        high_s=2606.0,
        basis=_START.test.effort,
    ),
)


def _built(*past: PastTest, ahead: tuple[NextTest, ...] = (_AHEAD,)) -> Road:
    return Road(
        line=Line(
            start=_START.test,
            race_day=_AUGUST,
            distance_m=10000.0,
            target_s=2460.0,
            target_vdot=50.47,
        ),
        past=(_START, *past),
        ahead=ahead,
        same_speed=(),
    )


def _checked(seconds: float) -> PastTest:
    effort = EffortRecord("10k", 10000.0, seconds, _JULY, 178.0)
    return PastTest(
        test=RaceTest(effort=effort, vdot=48.0), needed_s=2523.6, forecast=None
    )


@pytest.mark.parametrize(
    ("built", "standing", "sentence"),
    [
        (
            _built(),
            "NOT TESTED YET",
            "The line to 41:00 starts at your 5k on 1 Jun, worth 43:12 over 10 km. "
            "No test since then.",
        ),
        (
            _built(_checked(2551.0)),
            "BEHIND",
            "Your 10k on 2 Jul took 42:31 and the line asked for 42:04: 0:27 behind.",
        ),
        (
            _built(_checked(2510.0)),
            "ON TRACK",
            "Your 10k on 2 Jul took 41:50 and the line asked for 42:04: 0:14 ahead.",
        ),
        (
            _built(_checked(2524.0)),
            "ON TRACK",
            "Your 10k on 2 Jul took 42:04 and the line asked for 42:04: right on it.",
        ),
    ],
)
def test_describe_says_where_the_last_test_stands(
    built: Road, standing: str, sentence: str
) -> None:
    assert (built.standing, road.describe(built, 185.0)[0]) == (standing, sentence)


def test_describe_names_the_next_test_and_what_it_takes() -> None:
    assert road.describe(_built(), hr_max=185.0)[1:] == [
        "Next: 10k on Thu 2 Jul. The line asks for 42:04 (4:12/km). Your runs so far "
        "predict 43:19 (43:12-43:26)."
    ]


def test_describe_gives_no_range_for_a_distance_already_run() -> None:
    checked = _checked(2551.0)
    race = NextTest(
        day=_AUGUST,
        distance_m=10000.0,
        needed_s=2460.0,
        forecast=RaceForecast(
            goal=RaceGoal(day=_AUGUST, distance_m=10000.0, target_s=None),
            predicted_s=2551.0,
            low_s=2551.0,
            high_s=2551.0,
            basis=checked.test.effort,
        ),
    )
    assert road.describe(_built(checked, ahead=(race,)), hr_max=185.0)[1:] == [
        "Next: 10k on Sun 2 Aug. The line asks for 41:00 (4:06/km). Your runs so far "
        "predict 42:31."
    ]


def test_describe_warns_when_the_prediction_rests_on_an_easy_test() -> None:
    assert road.describe(_built(), hr_max=195.0)[2:] == [
        "That prediction scales your 5k on 1 Jun, run at 87% of your maximum heart "
        "rate. A race sits at 90% or more, so it likely understates you."
    ]


def test_describe_stops_after_the_last_race() -> None:
    assert len(road.describe(_built(_checked(2551.0), ahead=()), hr_max=195.0)) == 1
