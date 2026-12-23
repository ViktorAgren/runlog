"""The checkpoints to the goal time, laid out for the plan's page.

Pure formatting of what ``coach.checkpoints`` works out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, assert_never

from runlog.analyze import workout_card
from runlog.analyze.forecast import format_race_time
from runlog.coach import pacing as pacings
from runlog.coach.checkpoints import PaceCheck, TimeCheck
from runlog.plan.grading import RaceGrade, RepGrade

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

    from runlog.coach.checkpoints import Belts, Checkpoint, Checkpoints, Result, Stakes
    from runlog.coach.pacing import Belt, Checks, EarlierTest, Pacing
    from runlog.coach.rep_sessions import RepSession
    from runlog.coach.road import Line
    from runlog.coach.weekly import SessionReview

State = Literal["REACHED", "NOT REACHED", "AHEAD"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Rung:
    """One thing that has to be true by a day."""

    day: date
    what: str
    note: str
    is_test: bool
    state: State
    threshold: str  # belt speeds that go with it
    vo2: str
    has_threshold: bool  # trained at that speed already
    has_vo2: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class ResultView:
    """What one result in the next test means."""

    start: str  # the speeds that get there
    time: str
    against: str
    speeds: str  # threshold and VO2 from then on
    after: str
    meaning: str


@dataclass(frozen=True, slots=True, kw_only=True)
class EarlierView:
    """Heart rate in a test that was run."""

    day: date
    what: str
    hr: tuple[tuple[float, int], ...]  # by kilometre
    note: str  # empty when it was run as hard as a race


@dataclass(frozen=True, slots=True, kw_only=True)
class HeartRateView:
    """When heart rate says to change speed in the next test."""

    checks: Checks
    rules: tuple[str, ...]
    hr_max: int
    spread_bpm: int
    earlier: EarlierView | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Decision:
    """The next test, with a range of results to try."""

    day: date
    distance: str
    km: float
    heart_rate: HeartRateView | None
    after: str  # what the last number on each result is
    speeds_from: date
    results: tuple[ResultView, ...]
    asked: int  # the result closest to what the line asks for


@dataclass(frozen=True, slots=True, kw_only=True)
class Ladder:
    goal: str
    start_day: date
    start: str
    start_note: str
    threshold: str  # trained at now
    vo2: str
    rungs: tuple[Rung, ...]
    decision: Decision | None


def _km(distance_m: float) -> str:
    return f"{distance_m / 1000:g} km"


def _outcome(check: Checkpoint, review: SessionReview | None) -> tuple[State, str]:
    """Whether a checkpoint was reached, and what was run once it is behind."""
    if review is None or review.status == "OPEN":
        return "AHEAD", ""
    if review.run is None:
        return "NOT REACHED", "Not run"
    match check, review.grade:
        case TimeCheck(needed_s=needed_s), RaceGrade(seconds=seconds):
            on_time = round(seconds) <= round(needed_s)
            ran = f"You ran {format_race_time(seconds)}"
            return "REACHED" if on_time else "NOT REACHED", ran
        case PaceCheck(reps=reps), RepGrade(full=full, pace_s_per_km=pace_s) as grade:
            held = full >= reps.count and grade.pace_verdict != "SLOWER"
            ran = f"You ran {full} at {format_race_time(pace_s)}/km"
            return "REACHED" if held else "NOT REACHED", ran
        case _:
            return "NOT REACHED", "The laps don't show it"


def _time_rung(check: TimeCheck, goal_pace: str) -> tuple[str, str]:
    distance = _km(check.distance_m)
    pace = f"{format_race_time(check.needed_s / (check.distance_m / 1000))}/km"
    what = f"{distance} in {format_race_time(check.needed_s)}"
    if pace == goal_pace and not check.session.is_race:
        return what, f"{pace}: race pace, held for {distance}"
    return what, pace


def _pace_rung(check: PaceCheck, goal_pace: str, is_first: bool) -> tuple[str, str]:
    count, seconds = check.reps.count, check.reps.seconds
    note = f"{count * seconds / 60:g} min at race pace"
    if is_first:
        note = f"Your first {note}"
    elif "road" in check.session.kind.lower():
        note = f"{note}, on the road"
    return f"{count} × {workout_card.length(seconds)} at {goal_pace}", note


def _rung(
    check: Checkpoint,
    trained: tuple[float, float],
    review: SessionReview | None,
    goal_pace: str,
    is_first: bool,
) -> Rung:
    match check:
        case TimeCheck():
            what, note = _time_rung(check, goal_pace)
        case PaceCheck():
            what, note = _pace_rung(check, goal_pace, is_first)
        case _:
            assert_never(check)
    state, ran = _outcome(check, review)
    return Rung(
        day=check.session.day,
        what=what,
        note=ran or note,
        is_test=isinstance(check, TimeCheck),
        state=state,
        threshold=f"{check.belts.threshold:.1f}",
        vo2=f"{check.belts.vo2:.1f}",
        has_threshold=trained[0] >= check.belts.threshold,
        has_vo2=trained[1] >= check.belts.vo2,
    )


def _speeds_sentence(result: Result, in_use: Belts, is_asked: bool) -> str:
    changes = {
        "threshold": result.belts.threshold - in_use.threshold,
        "VO2": result.belts.vo2 - in_use.vo2,
    }
    slower = [zone for zone, change in changes.items() if change < 0]
    faster = [zone for zone, change in changes.items() if change > 0]
    speeds = "speeds" if len(slower or faster) > 1 else "speed"
    if slower:
        return (
            f"It lowers your {' and '.join(slower)} {speeds}, because your last two "
            "sessions there didn't go to plan either."
        )
    if faster:
        return f"It raises your {' and '.join(faster)} {speeds}."
    # What the line asks for falls between two results, seconds from the nearest.
    if result.ahead_s < 0 and not is_asked:
        return "Your training speeds stay: a slow test alone never lowers them."
    return "It confirms your training speeds."


def _left(result: Result, line: Line, weeks: float) -> str:
    goal, left_s = format_race_time(line.target_s), result.worth_s - line.target_s
    if round(left_s) <= 0:
        return f"That is worth {goal} already."
    return (
        f"{format_race_time(left_s)} left to {goal} in {weeks:.0f} weeks, about "
        f"{left_s / weeks:.0f} s a week."
    )


def _start(belt: Belt) -> str:
    metres = round(1000 * belt.opening_km)
    opening = "kilometre" if metres == 1000 else f"{metres} m"
    return f"First {opening} at {belt.opening_kmh:.1f} km/h, then {belt.kmh:.1f}."


def _result(result: Result, stakes: Stakes, line: Line, is_asked: bool) -> ResultView:
    against = "On the line"
    if result.ahead_s:
        side = "ahead" if result.ahead_s > 0 else "behind"
        against = f"{format_race_time(abs(result.ahead_s))} {side}"
    weeks = (line.race_day - stakes.test.day).days / 7
    is_last = stakes.after.day == line.race_day
    return ResultView(
        start=_start(pacings.belt(stakes.test.distance_m, result.seconds)),
        time=format_race_time(result.seconds),
        against=against,
        speeds=f"{result.belts.threshold:.1f} / {result.belts.vo2:.1f}",
        after=format_race_time(result.worth_s if is_last else result.next_needed_s),
        meaning=" ".join(
            [
                _speeds_sentence(result, stakes.in_use, is_asked),
                _left(result, line, weeks),
            ]
        ),
    )


def _rules(checks: Checks) -> tuple[str, ...]:
    *most, last = (f"{km:g}" for km in checks.at_km)
    return (
        f"At {', '.join(most)} and {last} km, look at your heart rate. Under "
        f"{checks.faster_below}: up {pacings.STEP_KMH:g}, if your legs agree. "
        f"{checks.slower_from} or more: down {pacings.STEP_KMH:g}.",
        f"From {checks.last_part_km:g} km, as fast as you can hold.",
    )


def _earlier(test: EarlierTest) -> EarlierView:
    what = f"{_km(test.distance_m)} in {format_race_time(test.seconds)}"
    note = (
        f"Your {what} on {test.day:%-d %b} averaged {test.average_hr} bpm. Runners who "
        f"race that distance average {test.raced_hr} at your maximum, so you had more "
        "to give."
    )
    return EarlierView(
        day=test.day, what=what, hr=test.hr, note=note if test.was_easier else ""
    )


def _heart_rate(pacing: Pacing) -> HeartRateView:
    return HeartRateView(
        checks=pacing.checks,
        rules=_rules(pacing.checks),
        hr_max=round(pacing.hr_max),
        spread_bpm=pacing.spread_bpm,
        earlier=_earlier(pacing.earlier) if pacing.earlier else None,
    )


def _decision(stakes: Stakes, line: Line, pacing: Pacing | None) -> Decision:
    after, results = stakes.after, stakes.results
    asked = min(range(len(results)), key=lambda n: abs(results[n].ahead_s))
    return Decision(
        day=stakes.test.day,
        distance=_km(stakes.test.distance_m),
        km=stakes.test.distance_m / 1000,
        heart_rate=_heart_rate(pacing) if pacing else None,
        after=(
            f"Worth over {_km(line.distance_m)}"
            if after.day == line.race_day
            else f"Then {_km(after.distance_m)} on {after.day:%-d %b}"
        ),
        speeds_from=stakes.first_day,
        results=tuple(
            _result(result, stakes, line, is_asked=n == asked)
            for n, result in enumerate(results)
        ),
        asked=asked,
    )


def _kmh(ran: RepSession | None) -> float:
    return round(ran.kmh, 1) if ran else 0.0


def build(
    checkpoints: Checkpoints,
    line: Line,
    reviews: Mapping[date, SessionReview],
    pacing: Pacing | None,
) -> Ladder:
    """The checkpoints as rungs, from the test the line starts at to the race."""
    start = line.start.effort
    trained = _kmh(checkpoints.threshold), _kmh(checkpoints.vo2)
    goal_pace = f"{format_race_time(line.target_s / (line.distance_m / 1000))}/km"
    first = next((c for c in checkpoints.every if isinstance(c, PaceCheck)), None)
    return Ladder(
        goal=format_race_time(line.target_s),
        start_day=start.when,
        start=f"{_km(start.distance_m)} in {format_race_time(start.seconds)}",
        start_note=(
            f"Worth {format_race_time(line.worth_s(line.start))} over "
            f"{_km(line.distance_m)}"
        ),
        threshold=f"{trained[0]:.1f}" if trained[0] else "–",
        vo2=f"{trained[1]:.1f}" if trained[1] else "–",
        rungs=tuple(
            _rung(
                check,
                trained,
                reviews.get(check.session.day),
                goal_pace,
                check is first,
            )
            for check in checkpoints.every
        ),
        decision=(
            _decision(checkpoints.stakes, line, pacing) if checkpoints.stakes else None
        ),
    )
