"""Unit tests for the belt speed of the next threshold and VO2 session."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.analyze.test_road_page import build_road
from runlog.coach import paces, progression, rep_sessions, weekly
from runlog.coach.paces import Proposal
from runlog.coach.progression import NextSpeed, Reason
from runlog.coach.rep_sessions import RepSession
from runlog.coach.test_paces import _test
from runlog.domain import ActivityId
from runlog.plan import progress
from runlog.plan.progress import WorkoutDetail
from runlog.plan.revise import Band, BandChange, revise
from runlog.plan.schedule import PlanSchedule, parse_schedule
from runlog.plan.test_grading import _COOL_DOWN, _JOG, _WARM_UP, _detail, _lap
from runlog.plan.test_revise import PLAN

_SUNDAY = date(2026, 7, 19)


def _plan(text: str = PLAN) -> PlanSchedule:
    return parse_schedule(text, Path("p.md"), date(2026, 7, 6))


def _run(
    day: int, kmh: float, peak: float | None, count: int = 3, seconds: int = 480
) -> WorkoutDetail:
    rep = _lap(seconds, seconds * kmh / 3.6, 160.0, peak)
    laps = (_WARM_UP, *[rep, _JOG] * count, _COOL_DOWN)
    return replace(
        _detail(tuple(replace(lap, index=n) for n, lap in enumerate(laps))),
        activity_id=ActivityId(day),
        day=date(2026, 7, day),
    )


def _vo2(day: int, kmh: float, peak: float | None) -> WorkoutDetail:
    return _run(day, kmh, peak, count=5, seconds=240)


def _history(plan: PlanSchedule, runs: Sequence[WorkoutDetail]) -> list[RepSession]:
    found = []
    for run in sorted(runs, key=lambda each: each.day):
        reps = progress.work_reps(run.laps)
        pace_s = progress.work_pace_s_per_km(reps)
        assert pace_s is not None
        found.append(
            RepSession(
                day=run.day,
                activity_id=run.activity_id,
                thread=rep_sessions.thread_of(pace_s, plan.session_on(run.day), plan),
                count=len(reps),
                rep_s=reps[0].seconds or 0,
                pace_s=pace_s,
                peak_hr=reps[0].max_hr,
                is_indoor=True,
                is_timed=True,
                beats=(),
            )
        )
    return found


def _speeds(
    *runs: WorkoutDetail,
    plan: PlanSchedule | None = None,
    proposal: Proposal | None = None,
    through: date = _SUNDAY,
    today: date = _SUNDAY,
) -> tuple[NextSpeed, ...]:
    plan = plan or _plan()
    weeks = weekly.review_plan(plan, runs, through)
    reviews = [review for week in weeks for review in week.sessions]
    history = _history(plan, runs)
    return progression.next_speeds(reviews, history, proposal, through, today)


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        pytest.param(_run(14, 12.5, 170), ("ROOM", 12.7), id="a full step"),
        pytest.param(_run(14, 12.7, 162), ("ROOM", 12.8), id="what is left of one"),
        pytest.param(_run(14, 12.8, 170), ("AT THE TOP", 12.8), id="at the top"),
        pytest.param(_run(14, 13.1, 170), ("AT THE TOP", 13.1), id="above the top"),
        pytest.param(_run(14, 12.6, 171), ("ON TARGET", 12.6), id="upper half"),
        pytest.param(_run(14, 12.6, 175.4), ("ON TARGET", 12.6), id="at the ceiling"),
        pytest.param(_run(14, 12.6, 176), ("HEART RATE HIGH", 12.6), id="over it"),
        pytest.param(
            _run(14, 13.1, 176), ("HEART RATE HIGH", 12.8), id="over it, too fast"
        ),
        pytest.param(
            _run(14, 12.6, 168, count=2), ("NOT FINISHED", 12.6), id="a rep short"
        ),
        pytest.param(_run(14, 12.0, 160), ("RAN SLOWER", 12.6), id="under the range"),
        pytest.param(_run(14, 12.6, None), ("NO HEART RATE", 12.6), id="unknown"),
    ],
)
def test_next_speed_after_a_session(
    run: WorkoutDetail, expected: tuple[Reason, float]
) -> None:
    (speed,) = _speeds(run)
    assert (speed.reason, speed.kmh) == expected


_RACE = "| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |\n"


def _plan_with_reach() -> PlanSchedule:
    """Threshold can go from 12.8 to 13.9 before the race, VO2 from 14.3 to 15.4."""
    return progression.with_reach(_plan(PLAN + _RACE), build_road().line)


@pytest.mark.parametrize(
    ("reach_kmh", "expected"), [(None, 12.8), (12.5, 12.8), (13.9, 13.9)]
)
def test_top_is_the_faster_of_the_range_and_the_reach(
    reach_kmh: float | None, expected: float
) -> None:
    session = replace(_plan().sessions[0], reach_kmh=reach_kmh)
    band = Band(fast_s=280, slow_s=290)
    assert progression.top_kmh(session, band) == expected


def test_with_reach_goes_as_far_as_the_line_at_the_next_test() -> None:
    # Racing 5 km in 20:50 on 1 June and 10 km in 41:00 on 2 August, a runner trains
    # at 13.7 and 15.3 km/h on 18 July, and at 13.9 and 15.4 on race day.
    assert [(s.day.day, s.reach_kmh) for s in _plan_with_reach().sessions] == [
        *((7, 13.7), (9, 15.3), (14, 13.7), (16, 15.3), (18, None)),
        *((21, 13.9), (23, 15.4), (2, None)),
    ]


def test_with_reach_leaves_sessions_after_the_last_test_to_their_range() -> None:
    plan = progression.with_reach(_plan(), build_road().line)
    assert [s.reach_kmh for s in plan.sessions[-2:]] == [None, None]


def test_with_reach_changes_nothing_without_a_line() -> None:
    assert progression.with_reach(_plan(), None) == _plan()


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        pytest.param(_run(14, 12.7, 162), ("ROOM", 12.9, True), id="past the range"),
        pytest.param(_run(14, 13.8, 162), ("ROOM", 13.9, True), id="up to the reach"),
        pytest.param(_run(14, 13.9, 162), ("AT THE TOP", 13.9, True), id="at the top"),
        pytest.param(_run(14, 14.1, 162), ("AT THE TOP", 14.1, False), id="above it"),
        pytest.param(_run(14, 13.4, 174), ("ON TARGET", 13.4, True), id="upper half"),
        pytest.param(
            _run(14, 13.4, 176), ("HEART RATE HIGH", 13.2, True), id="a step back"
        ),
        pytest.param(
            _run(14, 12.9, 176), ("HEART RATE HIGH", 12.8, False), id="to the range"
        ),
        pytest.param(
            _run(14, 12.6, 176), ("HEART RATE HIGH", 12.6, False), id="inside it"
        ),
        pytest.param(
            _run(14, 14.2, 176), ("HEART RATE HIGH", 13.9, True), id="far too fast"
        ),
        pytest.param(
            _run(14, 13.4, 168, count=2), ("NOT FINISHED", 13.4, True), id="a rep short"
        ),
        pytest.param(
            _run(14, 13.4, 176, count=2),
            ("NOT FINISHED", 13.2, True),
            id="a rep short with heart rate over the range",
        ),
    ],
)
def test_next_speed_follows_the_line_past_the_range(
    run: WorkoutDetail, expected: tuple[Reason, float, bool]
) -> None:
    (speed,) = _speeds(run, plan=_plan_with_reach())
    assert (speed.reason, speed.kmh, speed.is_past_range) == expected


def test_next_speeds_go_with_the_next_session_of_their_zone() -> None:
    runs = (_run(7, 12.4, 176), _vo2(9, 14.0, 186), _run(14, 12.6, 169))
    assert _speeds(*runs, _vo2(16, 14.1, 183)) == (
        NextSpeed(
            zone="Threshold",
            day=date(2026, 7, 21),
            kmh=12.8,
            is_past_range=False,
            reason="ROOM",
            proposed=None,
            ran_on=date(2026, 7, 14),
            ran_kmh=12.6,
            peak_hr=169,
            hr_middle=170,
            hr_high=175,
        ),
        NextSpeed(
            zone="VO2",
            day=date(2026, 7, 23),
            kmh=14.1,
            is_past_range=False,
            reason="ON TARGET",
            proposed=None,
            ran_on=date(2026, 7, 16),
            ran_kmh=14.1,
            peak_hr=183,
            hr_middle=180,
            hr_high=185,
        ),
    )


@pytest.mark.parametrize(
    ("through", "today", "expected"),
    [
        pytest.param(13, 13, 14, id="tomorrow"),
        pytest.param(13, 14, 14, id="today"),
        pytest.param(13, 15, 21, id="yesterday, so it may be done already"),
        pytest.param(15, 15, 14, id="the day before yesterday, and not run then"),
        pytest.param(20, 20, 21, id="last week, so it was missed"),
    ],
)
def test_next_speeds_are_for_the_first_session_still_to_run(
    through: int, today: int, expected: int
) -> None:
    days = date(2026, 7, through), date(2026, 7, today)
    (speed,) = _speeds(_run(7, 12.6, 169), through=days[0], today=days[1])
    assert speed.day == date(2026, 7, expected)


def test_next_speeds_leave_out_a_zone_with_nothing_to_come() -> None:
    runs = _run(14, 12.6, 169), _vo2(16, 14.1, 180), _run(21, 12.8, 172)
    late = date(2026, 7, 21)
    assert [s.zone for s in _speeds(*runs, through=late, today=late)] == ["VO2"]


def test_other_reps_than_planned_say_nothing_about_a_zone() -> None:
    # VO2 reps on Tuesday, a threshold day, while Thursday's session is yet to come.
    days = date(2026, 7, 14), date(2026, 7, 15)
    runs = _run(7, 12.6, 169), _vo2(14, 14.1, 184)
    speeds = _speeds(*runs, through=days[0], today=days[1])
    assert [(s.zone, s.ran_on.day, s.kmh) for s in speeds] == [("Threshold", 7, 12.8)]


_FASTER = Band(fast_s=268, slow_s=281)


def _proposal(vdot: float, *runs: WorkoutDetail) -> Proposal | None:
    return paces.propose(_plan(), [_test(vdot)], runs, _SUNDAY)


@pytest.mark.parametrize(
    ("kmh", "expected"),
    [
        pytest.param(12.6, ("NEW RANGE", 13.1), id="up to the new middle"),
        pytest.param(13.0, ("ROOM", 13.2), id="a step takes it past that"),
        pytest.param(13.1, ("ROOM", 13.3), id="there already, so on from it"),
    ],
)
def test_a_faster_test_counts_at_once(kmh: float, expected: tuple[str, float]) -> None:
    runs = _run(7, 12.6, 169), _run(14, kmh, 170)
    (speed,) = _speeds(*runs, proposal=_proposal(47.0, *runs))
    assert (speed.reason, speed.kmh) == expected
    assert speed.proposed == _FASTER


def test_a_slower_test_waits_for_the_athlete() -> None:
    runs = _run(7, 12.6, 177), _run(14, 12.6, 178)
    proposal = _proposal(43.0, *runs)
    assert proposal is not None and proposal.zones[0].move == "SLOWER"
    (speed,) = _speeds(*runs, proposal=proposal)
    assert (speed.reason, speed.kmh, speed.proposed) == ("HEART RATE HIGH", 12.6, None)


@pytest.mark.parametrize(
    ("new", "kmh", "expected"),
    [
        pytest.param((268, 281), 12.6, ("NEW RANGE", 13.1), id="faster"),
        pytest.param((288, 302), 12.4, ("NEW RANGE", 12.2), id="slower"),
        pytest.param((268, 281), 13.1, ("ROOM", 13.3), id="faster, but there already"),
    ],
)
def test_a_new_range_in_the_plan_sets_the_speed(
    new: tuple[int, int], kmh: float, expected: tuple[str, float]
) -> None:
    change = BandChange(
        zone="Threshold",
        old=Band(fast_s=280, slow_s=290),
        new=Band(fast_s=new[0], slow_s=new[1]),
        first_day=date(2026, 7, 21),
    )
    revised = _plan(revise(PLAN, _plan(), [change], _SUNDAY, "a test"))
    (speed,) = _speeds(_run(14, kmh, 169), plan=revised)
    assert (speed.reason, speed.kmh) == expected


_SPEED = NextSpeed(
    zone="Threshold",
    day=date(2026, 7, 21),
    kmh=12.8,
    is_past_range=False,
    reason="ROOM",
    proposed=None,
    ran_on=date(2026, 7, 14),
    ran_kmh=12.6,
    peak_hr=172.6,
    hr_middle=170,
    hr_high=175,
)


@pytest.mark.parametrize(
    ("reason", "kmh", "expected"),
    [
        (
            "ROOM",
            12.8,
            "12.8 km/h, up from 12.6. Every rep on 14 Jul was finished with heart rate "
            "at 170 or lower, so there's room.",
        ),
        (
            "AT THE TOP",
            12.6,
            "12.6 km/h, the same as last time. Heart rate on 14 Jul left room, but "
            "this is as fast as it goes until the next test.",
        ),
        (
            "ON TARGET",
            12.6,
            "12.6 km/h, the same as last time. Heart rate reached 173 on 14 Jul, on "
            "target.",
        ),
        (
            "HEART RATE HIGH",
            12.6,
            "12.6 km/h, the same as last time. Heart rate went over 175 on 14 Jul.",
        ),
        (
            "NOT FINISHED",
            12.4,
            "12.4 km/h, down from 12.6. Not every rep on 14 Jul was run in full, so do "
            "that first.",
        ),
        (
            "RAN SLOWER",
            12.8,
            "12.8 km/h, up from 12.6. You ran slower than planned on 14 Jul, so this "
            "is the middle of your pace range.",
        ),
        (
            "NO HEART RATE",
            12.6,
            "12.6 km/h, the same as last time. There is no usable heart rate from 14 "
            "Jul to go by.",
        ),
        (
            "NEW RANGE",
            13.1,
            "13.1 km/h, up from 12.6. Your pace range has changed, and this is its "
            "middle.",
        ),
    ],
)
def test_describe_says_what_changes_and_why(
    reason: Reason, kmh: float, expected: str
) -> None:
    assert progression.describe(replace(_SPEED, reason=reason, kmh=kmh)) == expected


def test_describe_says_why_a_speed_is_past_the_range() -> None:
    past = replace(_SPEED, kmh=13.0, is_past_range=True)
    assert progression.describe(past) == (
        "13.0 km/h, up from 12.6. Every rep on 14 Jul was finished with heart rate at "
        "170 or lower, so there's room. That's faster than your pace range, so that "
        "you keep up with the line to your goal."
    )
    slower = replace(
        past, kmh=13.2, ran_kmh=13.4, reason="HEART RATE HIGH", peak_hr=176.0
    )
    assert progression.describe(slower) == (
        "13.2 km/h, down from 13.4. Heart rate went over 175 on 14 Jul. That's still "
        "faster than your pace range, so that you keep up with the line to your goal."
    )


def test_describe_asks_to_put_a_faster_range_in_the_plan() -> None:
    assert progression.describe(replace(_SPEED, kmh=13.2, proposed=_FASTER)) == (
        "13.2 km/h, up from 12.6. Every rep on 14 Jul was finished with heart rate at "
        "170 or lower, so there's room. Since your last test your pace range is "
        "4:28–4:41/km. Put that in the plan with: runlog paces --apply"
    )


@pytest.mark.parametrize(
    ("kmh", "expected"), [(12.5, 12.7), (12.7, 12.8), (12.8, None), (13.0, None)]
)
def test_raised_stops_at_the_top(kmh: float, expected: float | None) -> None:
    assert progression.raised(kmh, 12.8) == expected
