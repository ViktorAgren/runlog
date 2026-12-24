"""Unit tests for what the plan's page says about one workout."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.analyze import workout_card
from runlog.analyze.workout_card import Before, Compared, Guide, Kind, ThreadStep
from runlog.coach.rep_sessions import RepSession, Thread
from runlog.domain import ActivityId
from runlog.plan.grading import (
    FinishGrade,
    RaceGrade,
    RepGrade,
    SessionGrade,
    SteadyGrade,
)
from runlog.plan.schedule import PlannedSession, PlanSchedule, parse_schedule
from runlog.plan.test_grading import _detail

_PLAN = """# Plan 2026-07-13

| Zone | Pace | Treadmill | HR | RPE |
|---|---|---|---|---|
| Recovery | 6:20–7:00/km | 8.6–9.5 km/h · **set 9.0** | ≤130 | 2–3 |
| Easy | 5:30–6:10/km | 9.7–10.9 km/h · **set 10.0** | ≤150 | 3–4 |
| Marathon | 5:05–5:20/km | 11.2–11.8 km/h · **set 11.5** | 150–165 | 4–5 |
| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · **set 12.6** | 165–175 | 6–7 |
| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · **set 14.4** | 175–185 | 8–9 |

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jul 13 | Mon | Recovery | 6:20–7:00/km | ≤130 | 35 min |
| Jul 14 | Tue | Threshold | 4:40–4:50/km (12.4–12.9 km/h) | 165–175 | \
3×[8 min T · 90 s jog] · ~55 min |
| Jul 15 | Wed | Easy | 5:30–6:10/km | ≤150 | 60 min |
| Jul 16 | Thu | VO2 | 4:10–4:20/km | 175–185 | 5×[4 min VO2 · 90 s jog] |
| Jul 17 | Fri | Rest | — | — | Full rest |
| Jul 18 | Sat | Sharpener | 4:06/km | by feel | 6×[90 s @ 4:06/km · 90 s jog] |
| Jul 19 | Sun | Long | 5:30–6:10/km | ≤150 | \
1:50; last 15 min @ Marathon 5:05–5:20/km |
| Jul 21 | Tue | Threshold | 4:40–4:50/km | 165–175 | 4×[8 min T · 90 s jog] |
| Jul 23 | Thu | Speed | by feel | by feel | 8×30 s fast |
| Jul 26 | Sun | Long (easy) | 5:30–6:10/km | ≤150 | 90 min |
| Jul 28 | Tue | 5k TIME TRIAL | by feel | max | WU 12 min → 5 km · ~45 min |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""


def _schedule(text: str = _PLAN) -> PlanSchedule:
    return parse_schedule(text, Path("p.md"), date(2026, 7, 13))


def _session(schedule: PlanSchedule, day: int, month: int = 7) -> PlannedSession:
    session = schedule.session_on(date(2026, month, day))
    assert session is not None
    return session


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 7, 13), "Recovery"),
        (date(2026, 7, 14), "Threshold"),
        (date(2026, 7, 15), "Easy"),
        (date(2026, 7, 16), "VO2"),
        (date(2026, 7, 17), None),
        (date(2026, 7, 18), "Goal pace"),
        (date(2026, 7, 19), "Long run"),
        (date(2026, 7, 23), "Speed"),
        (date(2026, 7, 28), "Test"),
        (date(2026, 8, 2), "Race"),
    ],
)
def test_kind_of(day: date, expected: Kind | None) -> None:
    plan = _schedule()
    session = _session(plan, day.day, day.month)
    assert workout_card.kind_of(session, plan) == expected


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (
            13,
            Guide(
                purpose="Helps you recover from the last hard day. It shouldn't tire "
                "you.",
                how=("Keep heart rate under 130. If it goes over, slow down.",),
                rpe="2–3",
            ),
        ),
        (
            14,
            Guide(
                purpose="Raises the speed you can hold for about an hour. The higher "
                "that is, the easier 4:06/km gets.",
                how=(
                    "Heart rate should pass 165 by the second rep. Over 175, take 0.2 "
                    "km/h off.",
                    "Every rep at the same speed. Even beats fast.",
                    "Finish every rep with heart rate at 170 or lower, and the next "
                    "session goes to 12.8 km/h.",
                ),
                rpe="6–7",
            ),
        ),
        (
            15,
            Guide(
                purpose="Builds your base without costing you the next hard day.",
                how=("Keep heart rate under 150. If it goes over, slow down.",),
                rpe="3–4",
            ),
        ),
        (
            16,
            Guide(
                purpose="Raises your ceiling, the fastest you can run on oxygen alone. "
                "The further 4:06/km sits below it, the longer you can hold it.",
                how=(
                    "Heart rate should pass 175 by the second or third rep. Over 185, "
                    "take 0.2 km/h off.",
                    "Every rep at the same speed. Even beats fast.",
                    "14.4 km/h is as fast as it goes until the next test.",
                ),
                rpe="8–9",
            ),
        ),
        (17, None),
        (
            18,
            Guide(
                purpose="Teaches you to hold 4:06/km, a little longer each time.",
                how=(
                    "Every rep at the same speed, with quick, light steps.",
                    "If you can't hold it, stop the set there and jog home.",
                ),
                rpe=None,
            ),
        ),
        (
            19,
            Guide(
                purpose="Builds endurance, so the last kilometres of a race cost less.",
                how=(
                    "Keep heart rate under 150. If it goes over, slow down.",
                    "Then 15 min at 11.5 km/h.",
                ),
                rpe="3–4",
            ),
        ),
        (
            23,
            Guide(
                purpose="Short and fast, so 4:06/km feels controlled.",
                how=("Fast but relaxed. Take the whole rest.",),
                rpe=None,
            ),
        ),
        (
            28,
            Guide(
                purpose="Shows where you stand, and sets your next speeds.",
                how=(
                    "Open a little slower than the average you need, then build.",
                    "Commit in the last fifth.",
                ),
                rpe=None,
            ),
        ),
    ],
)
def test_guide_uses_the_numbers_of_the_session(
    day: int, expected: Guide | None
) -> None:
    plan, top_kmh = _schedule(), {14: 12.8, 16: 14.4}.get(day)
    assert workout_card.guide(_session(plan, day), plan, top_kmh) == expected


@pytest.mark.parametrize(
    ("top_kmh", "expected"),
    [
        pytest.param(
            13.9,
            "Finish every rep with heart rate at 170 or lower, and the next session "
            "goes to 12.8 km/h.",
            id="room to go up",
        ),
        pytest.param(
            12.6, "12.6 km/h is as fast as it goes until the next test.", id="no room"
        ),
        pytest.param(
            None,
            "The aim is to finish every rep with heart rate at 170 or lower.",
            id="the last of its kind",
        ),
    ],
)
def test_guide_says_what_comes_of_an_interval_session(
    top_kmh: float | None, expected: str
) -> None:
    plan = _schedule()
    guide = workout_card.guide(_session(plan, 14), plan, top_kmh)
    assert guide is not None
    assert guide.how[-1] == expected


def test_guide_to_the_race() -> None:
    plan = _schedule()
    assert workout_card.guide(_session(plan, 2, month=8), plan, None) == Guide(
        purpose="What all of this is for.",
        how=("Every kilometre in 4:06, halfway in 20:30.",),
        rpe=None,
    )


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            "Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog]",
            (
                "Heart rate should pass 165 by the second rep. Over 175, take 0.2 "
                "km/h off.",
                "Every rep at the same speed. Even beats fast.",
                "The aim is to finish every rep with heart rate at 170 or lower.",
            ),
        ),
        (
            "Threshold | by feel | by feel | 3×[8 min T · 90 s jog]",
            ("Every rep at the same speed. Even beats fast.",),
        ),
        ("Easy | by feel | by feel | 40 min", ("Slow enough to talk all the way.",)),
        (
            "Long | 5:30–6:10/km | ≤150 | 1:50; last 15 min @ Marathon 5:05–5:20/km",
            (
                "Keep heart rate under 150. If it goes over, slow down.",
                "Then 15 min at the faster pace.",
            ),
        ),
        ("10k RACE | by feel | max | go", ()),
    ],
)
def test_guide_does_without_what_the_plan_leaves_out(
    row: str, expected: tuple[str, ...]
) -> None:
    plan = _schedule(f"# Plan 2026-07-13\n| Jul 14 | Tue | {row} |\n")
    guide = workout_card.guide(plan.sessions[0], plan, 12.8)
    assert guide is not None
    assert guide.how == expected


_REPS = RepGrade(
    planned=3,
    full=3,
    paces=(285.0,) * 3,
    pace_s_per_km=285.0,
    pace_verdict="IN BAND",
    peak_hr=171.0,
    hr_verdict="IN BAND",
)
_STEADY = SteadyGrade(
    pace_s_per_km=350.0,
    pace_verdict="IN BAND",
    avg_hr=146.0,
    peak_hr=155.0,
    hr_verdict="UNDER CAP ON AVERAGE",
    finish=None,
)


def _row(what: str, planned: str, ran: str, off: str | None) -> Compared:
    return Compared(what=what, planned=planned, ran=ran, off=off)


@pytest.mark.parametrize(
    ("day", "grade", "moving_s", "expected"),
    [
        pytest.param(
            14,
            _REPS,
            2700,
            (
                _row("Reps", "3 × 8 min", "3 of 3", ""),
                _row("Pace", "4:40–4:50/km", "4:45/km", ""),
                _row("Highest heart rate", "165–175", "171", ""),
                _row("Time", "55 min", "45:00", None),
            ),
            id="reps as planned, in less time than the plan's estimate",
        ),
        pytest.param(
            14,
            replace(
                _REPS,
                full=2,
                pace_s_per_km=291.0,
                pace_verdict="SLOWER",
                peak_hr=178.4,
                hr_verdict="ABOVE BAND",
            ),
            3300,
            (
                _row("Reps", "3 × 8 min", "2 of 3", "fewer"),
                _row("Pace", "4:40–4:50/km", "4:51/km", "slower"),
                _row("Highest heart rate", "165–175", "178", "over"),
                _row("Time", "55 min", "55:00", None),
            ),
            id="reps that missed everything",
        ),
        pytest.param(
            14,
            replace(_REPS, pace_s_per_km=268.0, pace_verdict="WITHIN REACH"),
            3300,
            (
                _row("Reps", "3 × 8 min", "3 of 3", ""),
                _row("Pace", "4:40–4:50/km or faster", "4:28/km", ""),
                _row("Highest heart rate", "165–175", "171", ""),
                _row("Time", "55 min", "55:00", None),
            ),
            id="reps past their range, as they may be",
        ),
        pytest.param(
            18,
            replace(_REPS, planned=None, pace_verdict=None, hr_verdict=None),
            None,
            (
                _row("Pace", "4:06/km", "4:45/km", None),
                _row("Highest heart rate", "by feel", "171", None),
                _row("Time", "–", "–", None),
            ),
            id="reps the plan gives nothing to hold against",
        ),
        pytest.param(
            14,
            replace(_REPS, peak_hr=None, hr_verdict=None),
            3300,
            (
                _row("Reps", "3 × 8 min", "3 of 3", ""),
                _row("Pace", "4:40–4:50/km", "4:45/km", ""),
                _row("Time", "55 min", "55:00", None),
            ),
            id="reps without heart rate",
        ),
        pytest.param(
            13,
            replace(
                _STEADY,
                pace_s_per_km=432.0,
                pace_verdict="SLOWER",
                avg_hr=134.0,
                hr_verdict="OVER CAP",
            ),
            1679,
            (
                _row("Pace", "6:20–7:00/km", "7:12/km", ""),
                _row("Average heart rate", "under 130", "134", "over"),
                _row("Time", "35 min", "27:59", "shorter"),
            ),
            id="an easy run cut short, where slow is fine",
        ),
        pytest.param(
            19,
            replace(
                _STEADY,
                finish=FinishGrade(
                    seconds=900.0,
                    pace_s_per_km=300.0,
                    pace_verdict="FASTER",
                    avg_hr=160.0,
                ),
            ),
            5280,
            (
                _row("Pace", "5:30–6:10/km", "5:50/km", ""),
                _row("Average heart rate", "under 150", "146", ""),
                _row("Finish", "15 min at 5:05–5:20", "15:00 at 5:00", "faster"),
                _row("Time", "110 min", "1:28:00", ""),
            ),
            id="a long run with its finish, and four fifths of its length",
        ),
        pytest.param(
            19,
            replace(_STEADY, pace_s_per_km=None, avg_hr=None),
            6600,
            (
                _row("Finish", "15 min at 5:05–5:20", "not in the laps", "missing"),
                _row("Time", "110 min", "1:50:00", ""),
            ),
            id="a long run without its finish",
        ),
        pytest.param(
            28,
            RaceGrade(distance_m=5000.0, seconds=1190.4, avg_hr=174.0),
            2700,
            (_row("5 km", "19:50", "19:50", ""),),
            id="a test on time",
        ),
        pytest.param(
            28,
            RaceGrade(distance_m=5000.0, seconds=1191.0, avg_hr=174.0),
            2700,
            (_row("5 km", "19:50", "19:51", "slower"),),
            id="a test a second late",
        ),
        pytest.param(
            14, None, 3300, (_row("Time", "55 min", "55:00", None),), id="not graded"
        ),
    ],
)
def test_compare_puts_the_run_next_to_the_plan(
    day: int,
    grade: SessionGrade | None,
    moving_s: int | None,
    expected: tuple[Compared, ...],
) -> None:
    run = replace(_detail(), moving_s=moving_s)
    needed_s = 1190.0 if day == 28 else None
    session = _session(_schedule(), day)
    assert workout_card.compare(session, run, grade, needed_s) == expected


def test_compare_a_test_the_line_asks_nothing_of() -> None:
    grade = RaceGrade(distance_m=5000.0, seconds=1190.0, avg_hr=None)
    session = _session(_schedule(), 28)
    assert workout_card.compare(session, _detail(), grade, None) == (
        _row("5 km", "–", "19:50", None),
    )


def _step(day: int, label: str, minutes: float, faster: float = 0.0) -> ThreadStep:
    return ThreadStep(
        day=date(2026, 7, day), label=label, minutes=minutes, faster=faster
    )


def test_threads_follow_the_kinds_that_come_back() -> None:
    assert workout_card.threads(_schedule()) == {
        "Threshold": (_step(14, "3 × 8 min", 24.0), _step(21, "4 × 8 min", 32.0)),
        "Long run": (
            _step(19, "110 min, last 15 faster", 110.0, 15.0),
            _step(26, "90 min", 90.0),
        ),
    }


def _ran(
    day: int, thread: Thread | None, rep_s: float, *, is_timed: bool = True
) -> RepSession:
    return RepSession(
        day=date(2026, 7, day),
        activity_id=ActivityId(day),
        thread=thread,
        count=5,
        rep_s=rep_s,
        pace_s=255.0,
        peak_hr=None if day == 9 else 180.6,
        is_indoor=is_timed,
        is_timed=is_timed,
        beats=(),
    )


def test_before_lists_what_was_run_newest_first() -> None:
    history = [
        _ran(2, "VO2", 207.0, is_timed=False),
        _ran(3, "Threshold", 641.0, is_timed=False),
        _ran(4, "Threshold", 257.0, is_timed=False),
        _ran(7, "VO2", 71.0),
        _ran(9, "VO2", 91.4),
        _ran(10, None, 60.0),
        _ran(14, "Threshold", 478.0),
        _ran(16, "VO2", 272.0),
    ]

    def row(day: int, kind: Kind, what: str, peak_hr: str) -> Before:
        return Before(
            day=date(2026, 7, day), kind=kind, what=what, kmh="14.1", peak_hr=peak_hr
        )

    assert workout_card.before(history) == (
        row(16, "VO2", "5 × 4:30", "181"),
        row(14, "Threshold", "5 × 8 min", "181"),
        row(9, "VO2", "5 × 90 s", "–"),
        row(7, "VO2", "5 × 70 s", "181"),
        row(4, "Threshold", "5 × 1 km", "181"),
        row(3, "Threshold", "5 × 2.5 km", "181"),
        row(2, "VO2", "5 × 800 m", "181"),
    )
