"""Unit tests for laying out tests and workouts next to earlier ones."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.analyze import progress_page
from runlog.analyze.analytics import EffortRecord
from runlog.analyze.progress_page import (
    ChaserView,
    ChaseView,
    NextView,
    ProgressView,
    RanView,
    RepeatView,
    ThenView,
)
from runlog.analyze.race import RaceTest
from runlog.analyze.test_road_page import build_road
from runlog.coach.checkpoints import Belts
from runlog.coach.rep_sessions import RepSession, Thread
from runlog.coach.road import NextTest
from runlog.coach.then_and_now import Chase, Chaser, Earlier, Repeat, ThenAndNow
from runlog.domain import ActivityId
from runlog.plan.schedule import parse_schedule

_SCHEDULE = parse_schedule(
    "| Jul 14 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |",
    Path("p.md"),
    date(2026, 7, 13),
)
_BELTS = Belts(threshold=13.9, vo2=15.4)


def _chaser(
    day: date,
    behind_m: float,
    bpm: float | None = 180.0,
    *,
    seconds: float = 1250.0,
    was_all_out: bool | None = True,
) -> Chaser:
    return Chaser(
        test=RaceTest(
            effort=EffortRecord("5k", 5000.0, seconds, day, avg_hr=bpm),
            vdot=47.5,
            indoor=day.month == 6,
        ),
        covered_m=(0, 40, 5000),
        behind_m=behind_m,
        was_all_out=was_all_out,
    )


def _view(
    chasers: Sequence[Chaser] = (),
    repeats: Sequence[Repeat] = (),
    ahead: Sequence[NextTest] = (),
) -> ProgressView:
    chase = Chase(distance_m=5000.0, goal_s=1230.0, chasers=tuple(chasers))
    return progress_page.build(
        ThenAndNow(chases=(chase,) if chasers else (), repeats=tuple(repeats)),
        replace(build_road(), ahead=tuple(ahead)),
        _BELTS,
        _SCHEDULE,
    )


def _trial(needed_s: float, distance_m: float = 5000.0) -> NextTest:
    return NextTest(
        day=date(2026, 7, 19), distance_m=distance_m, needed_s=needed_s, forecast=None
    )


def test_build_lines_the_tests_up_behind_goal_pace() -> None:
    chasers = [
        _chaser(date(2026, 6, 1), 80.4, 170.4, was_all_out=False),
        _chaser(date(2026, 4, 1), 244.6, None, seconds=1300.0, was_all_out=None),
    ]
    assert _view(chasers) == ProgressView(
        goal="41:00",
        pace="4:06",
        kmh="14.6",
        chases=(
            ChaseView(
                distance="5 km",
                distance_m=5000.0,
                goal_s=1230.0,
                chasers=(
                    ChaserView(
                        day=date(2026, 6, 1),
                        time="20:50",
                        note="treadmill, 170 bpm, not all-out",
                        seconds=1250.0,
                        covered_m=(0, 40, 5000),
                        gap="80 m behind",
                    ),
                    ChaserView(
                        day=date(2026, 4, 1),
                        time="21:40",
                        note="outside",
                        seconds=1300.0,
                        covered_m=(0, 40, 5000),
                        gap="240 m behind",
                    ),
                ),
                said="On 1 June you were 80 m behind when 41:00 pace finished 5 km.",
                next=None,
            ),
        ),
        repeats=(),
        covered_every_s=10,
        beat_every_s=10,
        day_to_day_bpm=5,
        study="https://pubmed.ncbi.nlm.nih.gov/15320683/",
    )


_LAST, _BEFORE, _FIRST = date(2026, 6, 1), date(2026, 5, 1), date(2026, 4, 1)
_BEHIND = "On 1 June you were 80 m behind when 41:00 pace finished 5 km."


@pytest.mark.parametrize(
    ("chasers", "said"),
    [
        pytest.param(
            [_chaser(_LAST, 5.1)],
            "On 1 June you were 10 m behind when 41:00 pace finished 5 km.",
            id="just behind",
        ),
        pytest.param(
            [_chaser(_LAST, -4.9)],
            "On 1 June you finished 5 km level with 41:00 pace.",
            id="level",
        ),
        pytest.param(
            [_chaser(_LAST, -1040.0)],
            "On 1 June you finished 5 km 1,040 m ahead of 41:00 pace.",
            id="ahead",
        ),
        pytest.param(
            [_chaser(_LAST, 80.0), _chaser(_BEFORE, 160.0), _chaser(_FIRST, 240.0)],
            f"{_BEHIND} On 1 April you were 240 m behind.",
            id="since the first",
        ),
        pytest.param(
            [
                _chaser(_LAST, 80.0),
                _chaser(_BEFORE, 160.0),
                _chaser(_FIRST, 900.0, was_all_out=False),
            ],
            f"{_BEHIND} On 1 May you were 160 m behind.",
            id="since the first that was run all-out",
        ),
        pytest.param(
            [
                _chaser(_LAST, 80.0),
                _chaser(_FIRST, 900.0, None, was_all_out=None),
            ],
            _BEHIND,
            id="nothing to tell how hard the first was",
        ),
    ],
)
def test_build_says_how_far_the_tests_were_from_goal_pace(
    chasers: list[Chaser], said: str
) -> None:
    (chase,) = _view(chasers).chases
    assert (chase.said, chase.next) == (said, None)


@pytest.mark.parametrize(
    ("needed_s", "said"),
    [
        (1240.0, "you should finish at most 40 m behind, in 20:40."),
        (1231.0, "you should finish level, in 20:31."),
        (1100.0, "you should finish at least 530 m ahead, in 18:20."),
    ],
)
def test_build_says_what_the_next_test_over_the_distance_has_to_be(
    needed_s: float, said: str
) -> None:
    ahead = [_trial(2520.0, 10000.0), _trial(needed_s), _trial(1000.0)]
    (chase,) = _view([_chaser(_LAST, 80.0)], ahead=ahead).chases
    assert (chase.said, chase.next) == (
        _BEHIND,
        NextView(day=date(2026, 7, 19), said=said),
    )


def _ran(day: date, kmh: float, *, is_indoor: bool = True) -> RepSession:
    return RepSession(
        day=day,
        activity_id=ActivityId(day.toordinal()),
        thread="Threshold",
        count=3,
        rep_s=481.0,
        pace_s=3600 / kmh,
        peak_hr=171.4,
        is_indoor=is_indoor,
        is_timed=is_indoor,
        beats=(((0, 150), (10, 155)),),
    )


def _repeat(
    then: RepSession,
    now: RepSession | None = None,
    bpm_change: float | None = None,
    thread: Thread = "Threshold",
) -> Repeat:
    earlier = Earlier(ran=then, compared=((420, 480),), bpm_change=bpm_change)
    return Repeat(
        thread=thread, now=now or _ran(date(2026, 7, 14), 12.6), earlier=(earlier,)
    )


def test_build_puts_a_workout_next_to_an_earlier_one() -> None:
    then = replace(_ran(date(2026, 6, 2), 12.0, is_indoor=False), peak_hr=None)
    view = _view(repeats=[_repeat(then, bpm_change=-0.7)])
    assert (view.chases, view.repeats) == (
        (),
        (
            RepeatView(
                kind="Threshold",
                needed_kmh="13.9",
                now=RanView(
                    day=date(2026, 7, 14),
                    what="3 × 8 min",
                    kmh="12.6",
                    peak_hr="171",
                    is_indoor=True,
                    beats=(((0, 150), (10, 155)),),
                ),
                earlier=(
                    ThenView(
                        ran=RanView(
                            day=date(2026, 6, 2),
                            what="3 × 1.6 km",
                            kmh="12.0",
                            peak_hr="–",
                            is_indoor=False,
                            beats=(((0, 150), (10, 155)),),
                        ),
                        compared=((420, 480),),
                        said="0.6 km/h faster at about the same heart rate (1 lower). "
                        "One was outside and one on a treadmill, so this is rough.",
                    ),
                ),
                sorting="",
            ),
        ),
    )


def test_build_names_the_speed_each_kind_needs_for_the_goal() -> None:
    then = _ran(date(2026, 6, 2), 12.0)
    kinds: tuple[Thread, ...] = ("Threshold", "VO2", "Goal pace")
    view = _view(repeats=[_repeat(then, thread=kind) for kind in kinds])
    assert [(repeat.kind, repeat.needed_kmh) for repeat in view.repeats] == [
        ("Threshold", "13.9"),
        ("VO2", "15.4"),
        ("Goal pace", "14.6"),
    ]


@pytest.mark.parametrize(
    ("kmh", "bpm_change", "said"),
    [
        (12.36, 5.4, "0.2 km/h faster at about the same heart rate (5 higher)."),
        (12.36, 5.6, "0.2 km/h faster with heart rate 6 higher."),
        (12.55, -6.0, "The same speed with heart rate 6 lower."),
        (12.55, 0.4, "The same speed at about the same heart rate."),
        (13.0, -0.5, "0.4 km/h slower at about the same heart rate."),
    ],
)
def test_build_compares_the_speeds_shown_and_allows_for_normal_heart_rate_changes(
    kmh: float, bpm_change: float, said: str
) -> None:
    now, then = _ran(date(2026, 7, 14), 12.64), _ran(date(2026, 6, 2), kmh)
    (repeat,) = _view(repeats=[_repeat(then, now, bpm_change)]).repeats
    assert repeat.earlier[0].said == said


def test_build_says_why_heart_rate_is_not_compared() -> None:
    now, then = _ran(date(2026, 7, 14), 12.6), _ran(date(2026, 6, 2), 12.0)
    missing = "0.6 km/h faster. Heart rate wasn't recorded properly on"
    assert [
        _view(repeats=[_repeat(*pair)]).repeats[0].earlier[0].said
        for pair in (
            (then, now),
            (replace(then, beats=()), now),
            (then, replace(now, beats=())),
        )
    ] == [
        "0.6 km/h faster. Heart rate can only be compared in reps of 3 minutes or "
        "more.",
        f"{missing} 2 June.",
        f"{missing} 14 July.",
    ]


@pytest.mark.parametrize(
    ("day", "sorting"),
    [
        (
            date(2026, 5, 18),
            "Sessions from before 19 May are sorted by heart rate: reps that went over "
            "175 count as VO2.",
        ),
        (date(2026, 5, 19), ""),
    ],
)
def test_build_says_when_heart_rate_told_the_kinds_apart(
    day: date, sorting: str
) -> None:
    (repeat,) = _view(repeats=[_repeat(_ran(day, 12.0))]).repeats
    assert repeat.sorting == sorting
