"""Unit tests for pairing runs with the planned sessions they did."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.plan import adherence, schedule
from runlog.plan.progress import WorkoutDetail
from runlog.plan.test_grading import _detail, _lap

_PLAN = """
| Jul 13 | Mon | Recovery | 6:20–7:00/km | ≤130 | 35 min |
| Jul 14 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] · ~55 min |
| Jul 15 | Wed | Easy | 5:30–6:10/km | ≤150 | 65 min |
| Jul 16 | Thu | VO2 | 4:10–4:20/km | 175–185 | 5×[4 min VO2 · 90 s jog] · ~60 min |
| Jul 17 | Fri | Rest | — | — | Full rest |
| Jul 18 | Sat | Easy | 5:30–6:10/km | ≤150 | 60 min |
| Jul 19 | Sun | Long | 5:30–6:10/km | ≤150 | 1:50 |
| Jul 20 | Mon | Recovery | 6:20–7:00/km | ≤130 | 35 min |
| Jul 21 | Tue | 5k TIME TRIAL | by feel | max | WU 12 min → 5 km · ~45 min |
"""


def _run(day: int, minutes: int, hard_pct: float | None) -> WorkoutDetail:
    return replace(
        _detail(), day=date(2026, 7, day), moving_s=minutes * 60, hard_pct=hard_pct
    )


def _easy(day: int, minutes: int) -> WorkoutDetail:
    return _run(day, minutes, 2.0)


def _reps(day: int, count: int, seconds: int, pace: float) -> WorkoutDetail:
    jog = _lap(90, 200.0)
    rep = _lap(seconds, seconds / pace * 1000)
    laps = (_lap(900, 2500.0), *[rep, jog] * count, _lap(600, 1500.0))
    # Heart rate stayed low, so only the laps show a workout.
    return replace(_run(day, 57, 12.0), laps=laps)


def _threshold(day: int) -> WorkoutDetail:
    return _reps(day, 3, 480, 285.0)


def _vo2(day: int) -> WorkoutDetail:
    return _reps(day, 5, 240, 255.0)


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        pytest.param(
            [
                *(_easy(13, 40), _threshold(14), _easy(15, 58), _vo2(16)),
                *(_easy(18, 61), _easy(19, 112), _easy(20, 35), _run(21, 47, 45.0)),
            ],
            {13: 13, 14: 14, 15: 15, 16: 16, 18: 18, 19: 19, 20: 20, 21: 21},
            id="every session on its day",
        ),
        pytest.param(
            [_threshold(14), _easy(15, 65), _easy(17, 35)],
            {13: 17, 14: 14, 15: 15},
            id="skipped Monday caught up on Friday",
        ),
        pytest.param(
            [_vo2(14), _threshold(16)], {14: 16, 16: 14}, id="quality days swapped"
        ),
        pytest.param(
            [_easy(18, 108), _easy(19, 60)], {18: 19, 19: 18}, id="weekend swapped"
        ),
        pytest.param(
            [_easy(13, 35), _easy(14, 35), _threshold(15), _easy(16, 60)],
            {13: 13, 14: 15, 15: 16},
            id="easy day put in before a postponed threshold",
        ),
        pytest.param([_easy(20, 105)], {19: 20}, id="long run slipped to Monday"),
        pytest.param(
            [_easy(18, 60), _easy(19, 50)], {18: 18, 19: 19}, id="long run cut short"
        ),
        pytest.param([_easy(19, 30)], {}, id="too short to be the long run"),
        pytest.param(
            [_easy(13, 35), _easy(16, 36)], {13: 13}, id="too short for an easy day"
        ),
        pytest.param([_reps(14, 5, 300, 285.0)], {14: 14}, id="reps of another length"),
        pytest.param(
            [_vo2(15), _vo2(16)], {15: 15, 16: 16}, id="extra workout on an easy day"
        ),
        pytest.param([_vo2(15)], {16: 15}, id="workout done a day early"),
        pytest.param([_run(16, 58, 38.0)], {16: 16}, id="workout without laps"),
        pytest.param([_easy(14, 57)], {15: 14}, id="easy run in place of a workout"),
        pytest.param([_run(14, 57, None)], {14: 14}, id="no heart rate and no laps"),
        pytest.param([_easy(17, 200)], {}, id="nothing it could be"),
        pytest.param([], {}, id="no runs"),
    ],
)
def test_match_runs(runs: list[WorkoutDetail], expected: dict[int, int]) -> None:
    sessions = schedule.parse_schedule(_PLAN, Path("p.md"), date(2026, 7, 13)).sessions
    done = adherence.match_runs(sessions, runs)
    assert {day.day: run.day.day for day, run in done.items()} == expected


@pytest.mark.parametrize(
    ("reach_kmh", "expected"),
    [
        pytest.param(None, {15: 15}, id="too fast for its range"),
        pytest.param(13.6, {14: 15}, id="as fast as it may get"),
    ],
)
def test_match_runs_finds_a_moved_session_that_went_past_its_range(
    reach_kmh: float | None, expected: dict[int, int]
) -> None:
    sessions = [
        replace(session, reach_kmh=reach_kmh)
        for session in schedule.parse_schedule(
            _PLAN, Path("p.md"), date(2026, 7, 13)
        ).sessions
    ]
    done = adherence.match_runs(sessions, [_reps(15, 3, 480, 3600 / 13.6)])
    assert {day.day: run.day.day for day, run in done.items()} == expected
