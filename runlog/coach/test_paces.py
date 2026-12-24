"""Unit tests for the paces proposed after a race or time trial."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.analyze.analytics import EffortRecord
from runlog.analyze.race import RaceTest
from runlog.coach import paces
from runlog.coach.paces import Proposal
from runlog.plan import schedule
from runlog.plan.progress import WorkoutDetail
from runlog.plan.revise import Band, BandChange, Zone
from runlog.plan.test_grading import _COOL_DOWN, _JOG, _WARM_UP, _detail, _lap
from runlog.plan.test_revise import PLAN

_SUNDAY = date(2026, 7, 19)
_THRESHOLD_NOW = Band(fast_s=280, slow_s=290)
_VO2_NOW = Band(fast_s=250, slow_s=260)


def _reps(day: int, count: int, seconds: int, pace: int, peak: float) -> WorkoutDetail:
    rep = _lap(seconds, seconds / pace * 1000, peak - 6, peak)
    laps = (_WARM_UP, *[rep, _JOG] * count, _COOL_DOWN)
    return replace(_detail(laps=laps), day=date(2026, 7, day))


def _threshold(day: int, pace: int = 285, peak: float = 171.0) -> WorkoutDetail:
    return _reps(day, 3, 480, pace, peak)


def _vo2(day: int, count: int = 5) -> WorkoutDetail:
    return _reps(day, count, 240, 255, 181.0)


def _trial(peak: float | None = 188.0) -> WorkoutDetail:
    return replace(_detail(max_hr=peak), day=date(2026, 7, 18))


HELD = [_threshold(7), _vo2(9), _threshold(14, 284, 170.0), _vo2(16), _trial()]


def _test(vdot: float, day: date = date(2026, 7, 18)) -> RaceTest:
    effort = EffortRecord("5k", 5000.0, 1300.0, day, avg_hr=180.0)
    return RaceTest(effort=effort, vdot=vdot)


def proposed(
    vdot: float, runs: list[WorkoutDetail] | None = None, today: date = _SUNDAY
) -> Proposal:
    plan = schedule.parse_schedule(PLAN, Path("p.md"), date(2026, 7, 6))
    built = paces.propose(plan, [_test(vdot)], HELD if runs is None else runs, today)
    assert built is not None
    return built


@pytest.mark.parametrize("reach_kmh", [None, 13.9])
@pytest.mark.parametrize(("peak", "expected"), [(171.0, [7, 14]), (178.0, [7])])
def test_propose_leaves_out_a_session_that_went_wrong_past_its_range(
    peak: float, expected: list[int], reach_kmh: float | None
) -> None:
    plan = schedule.parse_schedule(PLAN, Path("p.md"), date(2026, 7, 6))
    sessions = tuple(replace(s, reach_kmh=reach_kmh) for s in plan.sessions)
    runs = [_threshold(7), _threshold(14, 270, peak)]
    built = paces.propose(
        replace(plan, sessions=sessions), [_test(47.0)], runs, _SUNDAY
    )
    assert built is not None
    assert [attempt.day.day for attempt in built.zones[0].recent] == expected


def _moves(proposal: Proposal) -> dict[str, tuple[str, Band]]:
    return {z.zone: (z.move, z.proposed) for z in proposal.zones}


@pytest.mark.parametrize(("zone", "expected"), [("Threshold", 13.1), ("VO2", 14.6)])
def test_belt_kmh_is_the_middle_of_the_range(zone: Zone, expected: float) -> None:
    assert round(paces.belt_kmh(47.0, zone), 1) == expected


@pytest.mark.parametrize(
    ("vdot", "runs", "expected"),
    [
        pytest.param(
            47.0,
            HELD,
            {
                "Threshold": ("FASTER", Band(fast_s=268, slow_s=281)),
                "VO2": ("FASTER", Band(fast_s=242, slow_s=252)),
            },
            id="a better test moves both up",
        ),
        pytest.param(
            47.0,
            [],
            {
                "Threshold": ("FASTER", Band(fast_s=268, slow_s=281)),
                "VO2": ("FASTER", Band(fast_s=242, slow_s=252)),
            },
            id="no sessions to speak against it",
        ),
        pytest.param(
            47.0,
            [_threshold(7), _vo2(9), _threshold(14), _vo2(16, count=3)],
            {
                "Threshold": ("FASTER", Band(fast_s=268, slow_s=281)),
                "VO2": ("STAYS", _VO2_NOW),
            },
            id="a session cut short holds its zone back",
        ),
        pytest.param(
            47.0,
            [_threshold(7), _vo2(9), _threshold(14, 270, 178.0), _vo2(16)],
            {
                "Threshold": ("FASTER", Band(fast_s=268, slow_s=281)),
                "VO2": ("FASTER", Band(fast_s=242, slow_s=252)),
            },
            id="one that went wrong past its range says nothing about it",
        ),
        pytest.param(
            45.0,
            HELD,
            {"Threshold": ("STAYS", _THRESHOLD_NOW), "VO2": ("STAYS", _VO2_NOW)},
            id="under two seconds apart is the same belt speed",
        ),
        pytest.param(
            43.0,
            HELD,
            {"Threshold": ("STAYS", _THRESHOLD_NOW), "VO2": ("STAYS", _VO2_NOW)},
            id="a slow test alone lowers nothing",
        ),
        pytest.param(
            43.0,
            [_threshold(7, 295), _vo2(9), _threshold(14, 285, 178.0), _vo2(16)],
            {
                "Threshold": ("SLOWER", Band(fast_s=288, slow_s=302)),
                "VO2": ("STAYS", _VO2_NOW),
            },
            id="a slow test and two hard sessions lower their zone",
        ),
        pytest.param(
            43.0,
            [_threshold(14, 295), _vo2(16, count=3)],
            {"Threshold": ("STAYS", _THRESHOLD_NOW), "VO2": ("STAYS", _VO2_NOW)},
            id="one hard session is not enough",
        ),
        pytest.param(
            43.0,
            [_threshold(7, 270, 178.0), _vo2(9), _threshold(14, 268, 179.0), _vo2(16)],
            {"Threshold": ("STAYS", _THRESHOLD_NOW), "VO2": ("STAYS", _VO2_NOW)},
            id="two hard sessions past the range lower nothing",
        ),
    ],
)
def test_propose(
    vdot: float, runs: list[WorkoutDetail], expected: dict[str, tuple[str, Band]]
) -> None:
    assert _moves(proposed(vdot, runs)) == expected


def test_propose_none_before_the_plan_has_had_a_test() -> None:
    plan = schedule.parse_schedule(PLAN, Path("p.md"), date(2026, 7, 6))
    earlier = _test(47.0, date(2026, 7, 4))
    assert paces.propose(plan, [earlier], HELD, _SUNDAY) is None


def test_propose_leaves_out_a_zone_with_nothing_left_to_run() -> None:
    runs = [*HELD, _threshold(21)]
    assert list(_moves(proposed(47.0, runs, date(2026, 7, 21)))) == ["VO2"]


def test_changes_start_at_each_zones_next_session() -> None:
    runs = [_threshold(7), _vo2(9), _threshold(14), _vo2(16, count=3)]
    assert paces.changes(proposed(47.0, runs)) == [
        BandChange(
            zone="Threshold",
            old=_THRESHOLD_NOW,
            new=Band(fast_s=268, slow_s=281),
            first_day=date(2026, 7, 21),
        )
    ]


_HELD_THRESHOLD = "7 Jul at 4:45/km, peak HR 171; 14 Jul at 4:44/km, peak HR 170"
_HELD_VO2 = "9 Jul at 4:15/km, peak HR 181; 16 Jul at 4:15/km, peak HR 181"
_HEART = (
    "Heart-rate bands stay: they are built on a maximum of 190, and this test peaked "
    "at 188."
)


@pytest.mark.parametrize(
    ("vdot", "runs", "expected"),
    [
        (
            47.0,
            HELD,
            [
                "Threshold: 4:40–4:50 → 4:28–4:41/km (12.8–13.4 km/h, belt 13.1). "
                "Your 5k is worth that, and your last sessions went to plan: "
                f"{_HELD_THRESHOLD}.",
                "VO2: 4:10–4:20 → 4:02–4:12/km (14.3–14.9 km/h, belt 14.6). "
                "Your 5k is worth that, and your last sessions went to plan: "
                f"{_HELD_VO2}.",
                _HEART,
            ],
        ),
        (
            45.0,
            HELD,
            [
                "Threshold: 4:40–4:50/km stays. Your 5k is worth 4:38–4:51/km, "
                "which confirms it.",
                "VO2: 4:10–4:20/km stays. Your 5k is worth 4:11–4:21/km, which "
                "confirms it.",
                _HEART,
            ],
        ),
        (
            43.0,
            [_threshold(7, 295), _threshold(14, 285, 178.0), _vo2(16), _trial()],
            [
                "Threshold: 4:40–4:50 → 4:48–5:02/km (11.9–12.5 km/h, belt 12.2). "
                "Your 5k is worth that, and your last two sessions didn't go to plan: "
                "7 Jul (slower than the band), 14 Jul (heart rate above the band).",
                "VO2: 4:10–4:20/km stays. Your 5k alone is worth 4:20–4:31/km, but "
                "you held this band in training: 16 Jul at 4:15/km, peak HR 181. "
                "What you hold decides.",
                _HEART,
            ],
        ),
        (
            43.0,
            [_threshold(14, 295), _trial()],
            [
                "Threshold: 4:40–4:50/km stays. Your 5k alone is worth 4:48–5:02/km, "
                "but it takes two sessions that didn't go to plan to lower a band.",
                "VO2: 4:10–4:20/km stays. Your 5k alone is worth 4:20–4:31/km, but "
                "it takes two sessions that didn't go to plan to lower a band.",
                _HEART,
            ],
        ),
        (
            47.0,
            [_threshold(14), _vo2(16, count=3), _trial(None)],
            [
                "Threshold: 4:40–4:50 → 4:28–4:41/km (12.8–13.4 km/h, belt 13.1). "
                "Your 5k is worth that, and your last session went to plan: 14 Jul at "
                "4:45/km, peak HR 171.",
                "VO2: 4:10–4:20/km stays. Your 5k is worth 4:02–4:12/km, but a recent "
                "session didn't go to plan: 16 Jul (3 of 5 full reps). Move up after "
                "one that does.",
            ],
        ),
    ],
)
def test_describe_gives_the_reason_for_every_zone(
    vdot: float, runs: list[WorkoutDetail], expected: list[str]
) -> None:
    assert paces.describe(proposed(vdot, runs), hr_max=190.0) == expected


def test_describe_points_out_a_new_maximum_heart_rate() -> None:
    runs = [*HELD[:-1], _trial(195.0)]
    assert paces.describe(proposed(45.0, runs), hr_max=190.0)[-1] == (
        "This test peaked at 195, above the maximum of 190 your heart-rate bands are "
        "built on. Unless that was a sensor spike, set hr_max = 195 in athlete.toml; "
        "the plan's bands then sit about 5 bpm too low."
    )


def test_describe_leaves_heart_rate_out_without_a_configured_maximum() -> None:
    assert len(paces.describe(proposed(45.0), hr_max=None)) == 2


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (
            date(2026, 7, 10),
            "No race or time trial since the plan began on 7 Jul, so your paces stay. "
            "Next: 5k on Sat 18 Jul.",
        ),
        (
            date(2026, 7, 19),
            "No race or time trial since the plan began on 7 Jul, so your paces stay.",
        ),
    ],
)
def test_waiting_names_the_test_that_will_decide(today: date, expected: str) -> None:
    plan = schedule.parse_schedule(PLAN, Path("p.md"), date(2026, 7, 6))
    assert paces.waiting(plan, today) == expected
