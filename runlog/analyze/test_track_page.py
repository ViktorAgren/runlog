"""Unit tests for whether training speeds keep up with the line to the goal."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.analyze import track_page
from runlog.analyze.test_road_page import build_road
from runlog.analyze.track_page import SessionAhead
from runlog.coach import progression, weekly
from runlog.coach.progression import NextSpeed
from runlog.coach.road import NextTest
from runlog.plan.progress import WorkoutDetail
from runlog.plan.revise import Band
from runlog.plan.schedule import PlanSchedule, parse_schedule
from runlog.plan.test_adherence import _reps

_PLAN = """# Plan 2026-07-06
| Jul 7 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jul 14 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jul 21 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jul 23 | Thu | VO2 | 4:10–4:20/km | 175–185 | 5×[4 min VO2 · 90 s jog] |
| Jul 28 | Tue | 5k TIME TRIAL | by feel | max | WU 12 min → 5 km |
| Jul 30 | Thu | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""
_CHECKPOINT = NextTest(
    day=date(2026, 7, 18), distance_m=5000.0, needed_s=1205.0, forecast=None
)
_TRIAL = NextTest(
    day=date(2026, 7, 28), distance_m=5000.0, needed_s=1195.0, forecast=None
)
_ROAD = build_road()
_SPEED = NextSpeed(
    zone="Threshold",
    day=date(2026, 7, 14),
    kmh=12.7,
    is_past_range=False,
    reason="ROOM",
    proposed=None,
    ran_on=date(2026, 7, 7),
    ran_kmh=12.5,
    peak_hr=168.0,
    hr_middle=170,
    hr_high=175,
)


def _schedule() -> PlanSchedule:
    plan = parse_schedule(_PLAN, Path("p.md"), date(2026, 7, 6))
    return progression.with_reach(plan, _ROAD.line)


def _ahead(day: int, asked_kmh: float, top_kmh: float) -> SessionAhead:
    return SessionAhead(day=date(2026, 7, day), asked_kmh=asked_kmh, top_kmh=top_kmh)


def test_build_holds_the_sessions_before_the_last_test_against_the_line() -> None:
    road = replace(_ROAD, ahead=(_CHECKPOINT, _TRIAL, *_ROAD.ahead))
    view = track_page.build(_schedule(), road, [_SPEED], [])
    assert view is not None
    (threshold,) = view.zones
    # From 5 km in 20:50 on 1 June to 10 km in 41:00 on 2 August.
    assert (
        (threshold.zone, threshold.room_hr, threshold.next_kmh, threshold.cut_short),
        threshold.ahead,
        [(day.isoformat()[5:], round(kmh, 2)) for day, kmh in threshold.line],
        (view.step_kmh, view.until),
    ) == (
        ("Threshold", 170, 12.7, ()),
        (_ahead(14, 13.7, 13.8), _ahead(21, 13.7, 13.8)),
        [
            *(("06-01", 13.21), ("06-08", 13.28), ("06-15", 13.36), ("06-22", 13.44)),
            *(("06-29", 13.51), ("07-06", 13.59), ("07-13", 13.66), ("07-20", 13.74)),
            *(("07-27", 13.81), ("08-02", 13.88)),
        ],
        (0.2, date(2026, 7, 28)),
    )


def test_build_looks_as_far_as_the_race_once_every_test_is_run() -> None:
    view = track_page.build(_schedule(), _ROAD, [_SPEED], [])
    assert view is not None
    assert ([s.day.day for s in view.zones[0].ahead], view.until) == (
        [14, 21, 30],
        date(2026, 8, 2),
    )


def test_build_lets_a_faster_range_go_further_than_the_line() -> None:
    faster = replace(_SPEED, proposed=Band(fast_s=250, slow_s=260))
    view = track_page.build(_schedule(), _ROAD, [faster], [])
    assert view is not None
    assert [session.top_kmh for session in view.zones[0].ahead] == [14.4] * 3


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        pytest.param(_reps(7, 3, 480, 288.0), (), id="every rep"),
        pytest.param(_reps(7, 2, 480, 288.0), (date(2026, 7, 7),), id="a rep short"),
        pytest.param(_reps(23, 4, 240, 255.0), (), id="a rep short in the other zone"),
    ],
)
def test_build_knows_the_sessions_that_were_cut_short(
    run: WorkoutDetail, expected: tuple[date, ...]
) -> None:
    schedule = _schedule()
    weeks = weekly.review_plan(schedule, [run], date(2026, 7, 26))
    view = track_page.build(schedule, _ROAD, [_SPEED], weeks)
    assert view is not None
    assert view.zones[0].cut_short == expected


def test_build_none_with_no_test_or_no_speed_left() -> None:
    plan_over = replace(_ROAD, ahead=())
    assert [
        track_page.build(_schedule(), plan_over, [_SPEED], []),
        track_page.build(_schedule(), _ROAD, [], []),
    ] == [None, None]
