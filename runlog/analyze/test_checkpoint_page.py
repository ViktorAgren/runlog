"""Unit tests for laying out the checkpoints to the goal time."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import date

import pytest

from runlog.analyze import checkpoint_page
from runlog.analyze.checkpoint_page import Ladder, ResultView, Rung, State
from runlog.analyze.test_road_page import build_road
from runlog.coach.checkpoints import Belts, Checkpoints, TimeCheck
from runlog.coach.test_checkpoints import _CHECKPOINT, _RACE, _TRIAL, _build, _ran
from runlog.coach.weekly import SessionReview, Status
from runlog.plan.grading import RaceGrade, RepGrade, SessionGrade
from runlog.plan.test_grading import _detail

_HISTORY = [_ran(9, "VO2"), _ran(16, "Threshold")]


def _ladder(
    points: Checkpoints | None = None,
    reviews: Mapping[date, SessionReview] | None = None,
) -> Ladder:
    points = points or _build(_CHECKPOINT, _TRIAL, _RACE, history=_HISTORY)
    return checkpoint_page.build(points, build_road().line, reviews or {})


def _rung(
    day: date, what: str, note: str, belts: tuple[str, str], is_test: bool = True
) -> Rung:
    return Rung(
        day=day,
        what=what,
        note=note,
        is_test=is_test,
        state="AHEAD",
        threshold=belts[0],
        vo2=belts[1],
        has_threshold=False,
        has_vo2=False,
    )


def test_build_climbs_from_the_first_test_to_the_race() -> None:
    assert replace(_ladder(), decision=None) == Ladder(
        goal="41:00",
        start_day=date(2026, 6, 1),
        start="5 km in 20:50",
        start_note="Worth 43:12 over 10 km",
        threshold="12.6",
        vo2="12.6",
        rungs=(
            _rung(
                date(2026, 6, 25),
                "8 × 90 s at 4:06/km",
                "Your first 12 min at race pace",
                ("13.5", "15.0"),
                is_test=False,
            ),
            _rung(date(2026, 7, 2), "10 km in 42:04", "4:12/km", ("13.5", "15.1")),
            _rung(
                date(2026, 7, 14),
                "4 × 4 min at 4:06/km",
                "16 min at race pace",
                ("13.7", "15.2"),
                is_test=False,
            ),
            _rung(date(2026, 7, 19), "5 km in 20:00", "4:00/km", ("13.7", "15.3")),
            _rung(date(2026, 8, 2), "10 km in 41:00", "4:06/km", ("13.9", "15.4")),
        ),
        decision=None,
    )


def test_build_ticks_the_speeds_already_trained_at() -> None:
    fast = [replace(ran, pace_s=3600 / 13.52) for ran in _HISTORY]
    ladder = _ladder(_build(_RACE, history=fast))
    assert [(r.has_threshold, r.has_vo2) for r in ladder.rungs] == [
        *([(True, False)] * 2),
        *([(False, False)] * 3),
    ]


def test_build_without_any_session_yet() -> None:
    ladder = _ladder(_build(_RACE))
    assert (ladder.threshold, ladder.vo2, ladder.decision) == ("–", "–", None)


def test_build_marks_where_race_pace_is_held_and_where_it_is_on_the_road() -> None:
    points = _build(_RACE)
    first, test, reps, trial, race = points.every
    assert isinstance(test, TimeCheck)
    ladder = _ladder(
        replace(
            points,
            every=(
                first,
                replace(test, needed_s=2459.0),
                replace(reps, session=replace(reps.session, kind="Race pace (road)")),
                trial,
                race,
            ),
        )
    )
    assert [rung.note for rung in ladder.rungs] == [
        "Your first 12 min at race pace",
        "4:06/km: race pace, held for 10 km",
        "16 min at race pace, on the road",
        "4:00/km",
        "4:06/km",
    ]


_REPS = RepGrade(
    planned=8,
    full=8,
    paces=(245.0,) * 8,
    pace_s_per_km=245.0,
    pace_verdict="IN BAND",
    peak_hr=None,
    hr_verdict=None,
)
_REPS_DAY, _TEST_DAY = 0, 1


@pytest.mark.parametrize(
    ("rung", "status", "grade", "expected"),
    [
        (
            _TEST_DAY,
            "DONE",
            RaceGrade(distance_m=10000.0, seconds=2524.4, avg_hr=178.0),
            ("REACHED", "You ran 42:04"),
        ),
        (
            _TEST_DAY,
            "MOVED",
            RaceGrade(distance_m=10000.0, seconds=2524.6, avg_hr=178.0),
            ("NOT REACHED", "You ran 42:05"),
        ),
        (_REPS_DAY, "DONE", _REPS, ("REACHED", "You ran 8 at 4:05/km")),
        (
            _REPS_DAY,
            "DONE",
            replace(_REPS, full=7),
            ("NOT REACHED", "You ran 7 at 4:05/km"),
        ),
        (
            _REPS_DAY,
            "DONE",
            replace(_REPS, pace_s_per_km=252.0, pace_verdict="SLOWER"),
            ("NOT REACHED", "You ran 8 at 4:12/km"),
        ),
        (_REPS_DAY, "DONE", None, ("NOT REACHED", "The laps don't show it")),
        (_REPS_DAY, "MISSED", None, ("NOT REACHED", "Not run")),
        (_REPS_DAY, "OPEN", None, ("AHEAD", "Your first 12 min at race pace")),
    ],
)
def test_build_says_whether_a_checkpoint_was_reached(
    rung: int, status: Status, grade: SessionGrade | None, expected: tuple[State, str]
) -> None:
    points = _build(_CHECKPOINT, _TRIAL, _RACE)
    session = points.every[rung].session
    run = _detail() if status in ("DONE", "MOVED") else None
    review = SessionReview(session=session, status=status, run=run, grade=grade)
    found = _ladder(points, {session.day: review}).rungs[rung]
    assert (found.state, found.note) == expected


def test_decision_shows_what_each_result_means() -> None:
    decision = _ladder().decision
    assert decision is not None
    assert (
        decision.day,
        decision.distance,
        decision.after,
        decision.speeds_from,
        decision.asked,
        [decision.results[n] for n in (0, 12, 24)],
    ) == (
        date(2026, 7, 2),
        "10 km",
        "Then 5 km on 19 Jul",
        date(2026, 7, 7),
        12,
        [
            ResultView(
                time="40:00",
                against="2:04 ahead",
                speeds="14.2 / 15.8",
                after="19:33",
                meaning="It raises your threshold and VO2 speeds. That is worth 41:00 "
                "already.",
            ),
            ResultView(
                time="42:00",
                against="0:04 ahead",
                speeds="13.6 / 15.1",
                after="19:59",
                meaning="It raises your threshold and VO2 speeds. 1:00 left to 41:00 "
                "in 4 weeks, about 14 s a week.",
            ),
            ResultView(
                time="44:00",
                against="1:56 behind",
                speeds="13.0 / 14.4",
                after="20:24",
                meaning="It raises your threshold and VO2 speeds. 3:00 left to 41:00 "
                "in 4 weeks, about 41 s a week.",
            ),
        ],
    )


def test_decision_of_the_last_test_is_what_it_is_worth_in_the_race() -> None:
    decision = _ladder(_build(_TRIAL, _RACE)).decision
    assert decision is not None
    assert (
        decision.distance,
        decision.after,
        [(r.time, r.against, r.after) for r in decision.results[::12]],
    ) == (
        "5 km",
        "Worth over 10 km",
        [
            ("19:00", "1:00 ahead", "39:24"),
            ("20:00", "On the line", "41:28"),
            ("21:00", "1:00 behind", "43:32"),
        ],
    )


@pytest.mark.parametrize(
    ("belts", "ahead_s", "expected"),
    [
        ((13.0, 14.6), 10, "It raises your VO2 speed."),
        ((13.0, 14.4), 0, "It confirms your training speeds."),
        (
            (13.0, 14.4),
            -10,
            "Your training speeds stay: a slow test alone never lowers them.",
        ),
        (
            (12.6, 14.6),
            -90,
            "It lowers your threshold speed, because your last two sessions there "
            "didn't go to plan either.",
        ),
        (
            (12.6, 14.1),
            -90,
            "It lowers your threshold and VO2 speeds, because your last two sessions "
            "there didn't go to plan either.",
        ),
    ],
)
def test_decision_says_what_happens_to_the_training_speeds(
    belts: tuple[float, float], ahead_s: int, expected: str
) -> None:
    points = _build(_CHECKPOINT, _TRIAL, _RACE)
    assert points.stakes is not None
    result = replace(
        points.stakes.results[-1],
        belts=Belts(threshold=belts[0], vo2=belts[1]),
        ahead_s=ahead_s,
    )
    stakes = replace(
        points.stakes, in_use=Belts(threshold=13.0, vo2=14.4), results=(result,)
    )
    decision = _ladder(replace(points, stakes=stakes)).decision
    assert decision is not None
    assert decision.results[0].meaning == (
        f"{expected} 3:00 left to 41:00 in 4 weeks, about 41 s a week."
    )
