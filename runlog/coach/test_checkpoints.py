"""Unit tests for the checkpoints on the way to the goal time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.analyze.test_road_page import build_road
from runlog.coach import checkpoints
from runlog.coach.checkpoints import (
    Belts,
    Checkpoints,
    PaceCheck,
    Result,
    Stakes,
    TimeCheck,
)
from runlog.coach.progression import NextSpeed
from runlog.coach.rep_sessions import RepSession, Thread
from runlog.coach.road import NextTest, Road
from runlog.coach.test_paces import _reps
from runlog.domain import ActivityId
from runlog.plan.progress import WorkoutDetail
from runlog.plan.revise import Zone
from runlog.plan.schedule import PlanSchedule, RepSet, parse_schedule

_PLAN = """# Plan 2026-06-08

| Phase | Weeks | Dates | Focus | Weekly hrs |
|---|---|---|---|---|
| 1 · Build | 1–4 | Jun 8 – Jul 5 | threshold | ~4:00 |
| 2 · Sharpen | 5–8 | Jul 6 – Aug 2 | race pace | ~4:00 |

| Zone | Pace | Treadmill | HR |
|---|---|---|---|
| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · set 12.6 | 165–175 |
| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · set 14.1 | 175–185 |

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jun 9 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jun 11 | Thu | VO2 | 4:10–4:20/km | 175–185 | 5×[4 min VO2 · 90 s jog] |
| Jun 16 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jun 18 | Thu | Race pace | 4:06/km | by feel | 6×[90 s @ 4:06/km · 90 s jog] |
| Jun 25 | Thu | Race pace | 4:06/km | by feel | 8×[90 s @ 4:06/km · 90 s jog] |
| Jul 2 | Thu | 10k CHECKPOINT | by feel | max | WU 15 min → 10 km |
| Jul 7 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jul 9 | Thu | VO2 | 4:10–4:20/km | 175–185 | 5×[4 min VO2 · 90 s jog] |
| Jul 14 | Tue | Race pace | 4:06/km | by feel | 4×[4 min @ 4:06/km · 2 min jog] |
| Jul 16 | Thu | Race pace | 4:06/km | by feel | 8×[2 min @ 4:06/km · 1 min jog] |
| Jul 19 | Sun | 5k TIME TRIAL | by feel | max | WU 15 min → 5 km |
| Jul 21 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""
_ON_PLAN = (
    _reps(9, 3, 480, 285, 171.0),
    _reps(11, 5, 240, 255, 181.0),
    _reps(16, 3, 480, 284, 170.0),
)


def _plan() -> PlanSchedule:
    return parse_schedule(_PLAN, Path("p.md"), date(2026, 6, 8))


def _ahead(day: date, distance_m: float) -> NextTest:
    needed_s = build_road().line.seconds(day, distance_m)
    return NextTest(day=day, distance_m=distance_m, needed_s=needed_s, forecast=None)


_CHECKPOINT = _ahead(date(2026, 7, 2), 10000.0)
_TRIAL = _ahead(date(2026, 7, 19), 5000.0)
_RACE = _ahead(date(2026, 8, 2), 10000.0)


def _build(
    *ahead: NextTest,
    plan: PlanSchedule | None = None,
    history: Sequence[RepSession] = (),
    runs: Sequence[WorkoutDetail] = _ON_PLAN,
    speeds: Sequence[NextSpeed] = (),
) -> Checkpoints:
    road: Road = replace(build_road(), ahead=ahead)
    in_june = [replace(run, day=run.day.replace(month=6)) for run in runs]
    return checkpoints.build(plan or _plan(), road, history, in_june, speeds)


def test_build_lists_every_test_and_the_most_each_block_asks_for_at_goal_pace() -> None:
    plan = _plan()
    sessions = {session.day: session for session in plan.sessions}
    built = _build(_CHECKPOINT, _TRIAL, _RACE).every
    assert [
        (
            replace(check, needed_s=round(check.needed_s, 1))
            if isinstance(check, TimeCheck)
            else check
        )
        for check in built
    ] == [
        PaceCheck(
            session=sessions[date(2026, 6, 25)],
            reps=RepSet(count=8, seconds=90.0),
            belts=Belts(threshold=13.5, vo2=15.0),
        ),
        TimeCheck(
            session=sessions[date(2026, 7, 2)],
            distance_m=10000.0,
            needed_s=2523.9,
            belts=Belts(threshold=13.5, vo2=15.1),
        ),
        PaceCheck(  # the first of two with as many minutes
            session=sessions[date(2026, 7, 14)],
            reps=RepSet(count=4, seconds=240.0),
            belts=Belts(threshold=13.7, vo2=15.2),
        ),
        TimeCheck(
            session=sessions[date(2026, 7, 19)],
            distance_m=5000.0,
            needed_s=1200.2,
            belts=Belts(threshold=13.7, vo2=15.3),
        ),
        TimeCheck(
            session=sessions[date(2026, 8, 2)],
            distance_m=10000.0,
            needed_s=2459.8,
            belts=Belts(threshold=13.9, vo2=15.4),
        ),
    ]


def _stakes(
    runs: Sequence[WorkoutDetail] = _ON_PLAN,
    plan: PlanSchedule | None = None,
    speeds: Sequence[NextSpeed] = (),
) -> Stakes:
    built = _build(_CHECKPOINT, _TRIAL, _RACE, plan=plan, runs=runs, speeds=speeds)
    assert built.stakes is not None
    return built.stakes


def test_stakes_tell_what_every_result_means() -> None:
    stakes = _stakes()
    fastest, middle, slowest = (
        replace(
            result,
            worth_s=round(result.worth_s, 1),
            next_needed_s=round(result.next_needed_s, 1),
        )
        for result in (stakes.results[0], stakes.results[12], stakes.results[-1])
    )
    assert (stakes.test, stakes.after, stakes.first_day, stakes.in_use) == (
        _CHECKPOINT,
        _TRIAL,
        date(2026, 7, 7),
        Belts(threshold=12.6, vo2=14.1),
    )
    assert (len(stakes.results), fastest, middle, slowest) == (
        25,
        Result(
            seconds=2400,
            ahead_s=124,
            worth_s=2400.0,
            next_needed_s=1173.2,
            belts=Belts(threshold=14.2, vo2=15.8),
        ),
        Result(
            seconds=2520,
            ahead_s=4,
            worth_s=2520.0,
            next_needed_s=1199.4,
            belts=Belts(threshold=13.6, vo2=15.1),
        ),
        Result(
            seconds=2640,
            ahead_s=-116,
            worth_s=2640.0,
            next_needed_s=1224.1,
            belts=Belts(threshold=13.0, vo2=14.4),
        ),
    )


def test_stakes_steps_grow_with_the_distance() -> None:
    stakes = _build(_TRIAL, _RACE).stakes
    assert stakes is not None
    assert [
        (result.seconds, result.ahead_s, round(result.worth_s, 1))
        for result in stakes.results[::12]
    ] == [(1140, 60, 2363.6), (1200, 0, 2487.9), (1260, -60, 2612.4)]


def _next(zone: Zone, kmh: float) -> NextSpeed:
    return NextSpeed(
        zone=zone,
        day=date(2026, 6, 23),
        kmh=kmh,
        is_past_range=False,
        reason="ROOM",
        proposed=None,
        ran_on=date(2026, 6, 16),
        ran_kmh=kmh - 0.2,
        peak_hr=168.0,
        hr_middle=170,
        hr_high=175,
    )


_TOO_HARD = (
    _reps(9, 3, 480, 285, 178.0),
    _reps(11, 5, 240, 255, 181.0),
    _reps(16, 3, 480, 284, 179.0),
)
_TOO_FAST_A_PLAN = _PLAN.replace("4:40–4:50", "4:20–4:28").replace("12.6", "13.6")


@pytest.mark.parametrize(
    ("runs", "plan", "speeds", "expected"),
    [
        pytest.param(
            _ON_PLAN,
            _PLAN,
            [_next("Threshold", 13.2), _next("VO2", 14.3)],
            Belts(threshold=13.2, vo2=14.4),
            id="a speed already past the new middle stays",
        ),
        pytest.param(
            _TOO_HARD,
            _PLAN,
            [],
            Belts(threshold=12.6, vo2=14.4),
            id="a zone that didn't go to plan stays",
        ),
        pytest.param(
            _TOO_HARD,
            _TOO_FAST_A_PLAN,
            [],
            Belts(threshold=13.0, vo2=14.4),
            id="a range two sessions missed goes down",
        ),
    ],
)
def test_speeds_after_the_slowest_result(
    runs: Sequence[WorkoutDetail],
    plan: str,
    speeds: Sequence[NextSpeed],
    expected: Belts,
) -> None:
    schedule = parse_schedule(plan, Path("p.md"), date(2026, 6, 8))
    assert _stakes(runs, schedule, speeds).results[-1].belts == expected


@pytest.mark.parametrize(
    ("ahead", "plan"),
    [
        pytest.param([_RACE], _PLAN, id="only the race is left"),
        pytest.param([], _PLAN, id="the race is run"),
        pytest.param([_TRIAL, _RACE], _PLAN.split("| Jul 21")[0], id="nothing after"),
        pytest.param([_TRIAL, _RACE], _PLAN.replace("set 14.1", ""), id="no speeds"),
    ],
)
def test_no_stakes_without_a_test_that_changes_anything(
    ahead: list[NextTest], plan: str
) -> None:
    schedule = parse_schedule(plan, Path("p.md"), date(2026, 6, 8))
    assert _build(*ahead, plan=schedule).stakes is None


def _ran(day: int, thread: Thread | None) -> RepSession:
    return RepSession(
        day=date(2026, 6, day),
        activity_id=ActivityId(day),
        thread=thread,
        count=3,
        rep_s=480.0,
        pace_s=285.0,
        peak_hr=171.0,
        is_indoor=True,
        is_timed=True,
        beats=(),
    )


def test_build_finds_the_last_session_of_each_kind() -> None:
    last = _ran(16, "Threshold")
    history = [_ran(9, "Threshold"), last, _ran(18, None)]
    built = _build(_RACE, history=history)
    assert (built.threshold, built.vo2) == (last, None)
