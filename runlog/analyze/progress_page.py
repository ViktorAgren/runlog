"""Tests next to goal pace and workouts next to earlier ones, for the plan's page.

Pure formatting of what ``coach.then_and_now`` works out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from runlog.analyze import workout_card
from runlog.analyze.forecast import format_race_time
from runlog.coach import rep_sessions
from runlog.coach.rep_sessions import BEAT_EVERY_S
from runlog.coach.then_and_now import COVERED_EVERY_S, SETTLED_S

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from runlog.coach.checkpoints import Belts
    from runlog.coach.rep_sessions import Beat, RepSession, Thread
    from runlog.coach.road import NextTest, Road
    from runlog.coach.then_and_now import (
        Chase,
        Chaser,
        Earlier,
        Repeat,
        Span,
        ThenAndNow,
    )
    from runlog.plan.schedule import PlanSchedule

# Near the maximum, heart rate at the same effort differs about this much between days.
_DAY_TO_DAY_BPM = 5
_STUDY = "https://pubmed.ncbi.nlm.nih.gov/15320683/"


@dataclass(frozen=True, slots=True, kw_only=True)
class ChaserView:
    day: date
    time: str
    note: str
    seconds: float
    covered_m: tuple[int, ...]
    gap: str  # to goal pace, once either has finished


@dataclass(frozen=True, slots=True, kw_only=True)
class NextView:
    """What the next test over a distance has to be."""

    day: date
    said: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ChaseView:
    """The tests over one distance, against a runner who holds the goal's pace."""

    distance: str
    distance_m: float
    goal_s: float
    chasers: tuple[ChaserView, ...]  # newest first
    said: str
    next: NextView | None


@dataclass(frozen=True, slots=True, kw_only=True)
class RanView:
    day: date
    what: str
    kmh: str
    peak_hr: str
    is_indoor: bool
    beats: tuple[tuple[Beat, ...], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ThenView:
    """An earlier workout, and how the latest went against it."""

    ran: RanView
    compared: tuple[Span | None, ...]
    said: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RepeatView:
    kind: Thread
    needed_kmh: str  # on race day, for the goal
    now: RanView
    earlier: tuple[ThenView, ...]  # newest first
    sorting: str  # how the oldest got their kind; empty when the plan's paces tell


@dataclass(frozen=True, slots=True, kw_only=True)
class ProgressView:
    goal: str
    pace: str  # per km, as is kmh
    kmh: str
    chases: tuple[ChaseView, ...]
    repeats: tuple[RepeatView, ...]
    covered_every_s: int
    beat_every_s: int
    day_to_day_bpm: int
    study: str


def _gap(behind_m: float) -> str:
    """To the nearest 10 m, because a recorded distance is no more exact."""
    metres = round(abs(behind_m), -1)
    if not metres:
        return "level"
    return f"{metres:,.0f} m {'behind' if behind_m > 0 else 'ahead'}"


def _chaser(chaser: Chaser) -> ChaserView:
    effort = chaser.test.effort
    notes = ["treadmill" if chaser.test.indoor else "outside"]
    if effort.avg_hr is not None:
        notes.append(f"{effort.avg_hr:.0f} bpm")
    if chaser.was_all_out is False:
        notes.append("not all-out")
    return ChaserView(
        day=effort.when,
        time=format_race_time(effort.seconds),
        note=", ".join(notes),
        seconds=effort.seconds,
        covered_m=chaser.covered_m,
        gap=_gap(chaser.behind_m),
    )


def _latest_said(chaser: Chaser, km: str, goal: str) -> str:
    on, gap = f"On {chaser.test.effort.when:%-d %B} you", _gap(chaser.behind_m)
    if gap == "level":
        return f"{on} finished {km} level with {goal} pace."
    if chaser.behind_m > 0:
        return f"{on} were {gap} when {goal} pace finished {km}."
    return f"{on} finished {km} {gap} of {goal} pace."


def _next(chase: Chase, ahead: Sequence[NextTest]) -> NextView | None:
    test = next((t for t in ahead if t.distance_m == chase.distance_m), None)
    if test is None:
        return None
    end_s = min(chase.goal_s, test.needed_s)
    behind_m = chase.distance_m * (end_s / chase.goal_s - end_s / test.needed_s)
    gap = _gap(behind_m)
    if gap != "level":
        gap = f"at {'most' if behind_m > 0 else 'least'} {gap}"
    time = format_race_time(test.needed_s)
    return NextView(day=test.day, said=f"you should finish {gap}, in {time}.")


def _chase(chase: Chase, goal: str, ahead: Sequence[NextTest]) -> ChaseView:
    km, (latest, *earlier) = f"{chase.distance_m / 1000:g} km", chase.chasers
    said = _latest_said(latest, km, goal)
    # An easier run would make the progress since then look bigger than it is.
    first = next((each for each in reversed(earlier) if each.was_all_out), None)
    if first is not None:
        said += f" On {first.test.effort.when:%-d %B} you were {_gap(first.behind_m)}."
    return ChaseView(
        distance=km,
        distance_m=chase.distance_m,
        goal_s=chase.goal_s,
        chasers=tuple(map(_chaser, chase.chasers)),
        said=said,
        next=_next(chase, ahead),
    )


def _speed_change(now: RepSession, then: RepSession) -> str:
    faster = round(round(now.kmh, 1) - round(then.kmh, 1), 1)
    if not faster:
        return "The same speed"
    return f"{abs(faster):.1f} km/h {'faster' if faster > 0 else 'slower'}"


def _compared(now: RepSession, earlier: Earlier) -> str:
    then, speed = earlier.ran, _speed_change(now, earlier.ran)
    missing = next((ran for ran in (then, now) if not ran.beats), None)
    if missing is not None:
        on = f"{missing.day:%-d %B}"
        return f"{speed}. Heart rate wasn't recorded properly on {on}."
    if earlier.bpm_change is None:
        return (
            f"{speed}. Heart rate can only be compared in reps of {SETTLED_S // 60} "
            "minutes or more."
        )
    change = round(earlier.bpm_change)
    off = f"{abs(change)} {'higher' if change > 0 else 'lower'}"
    if abs(change) > _DAY_TO_DAY_BPM:
        said = f"{speed} with heart rate {off}."
    else:
        said = f"{speed} at about the same heart rate{f' ({off})' if change else ''}."
    if now.is_indoor != then.is_indoor:
        said += " One was outside and one on a treadmill, so this is rough."
    return said


def _ran(ran: RepSession) -> RanView:
    return RanView(
        day=ran.day,
        what=workout_card.reps_said(ran),
        kmh=f"{ran.kmh:.1f}",
        peak_hr=f"{ran.peak_hr:.0f}" if ran.peak_hr is not None else "–",
        is_indoor=ran.is_indoor,
        beats=ran.beats,
    )


def _sorting(first: RepSession, schedule: PlanSchedule) -> str:
    fit_from = rep_sessions.paces_fit_from(schedule)
    hr_range = rep_sessions.threshold_hr(schedule)
    if first.day >= fit_from or hr_range is None:
        return ""
    return (
        f"Sessions from before {fit_from:%-d %B} are sorted by heart rate: reps that "
        f"went over {hr_range[1]} count as VO2."
    )


def _repeat(repeat: Repeat, needed_kmh: float, schedule: PlanSchedule) -> RepeatView:
    return RepeatView(
        kind=repeat.thread,
        needed_kmh=f"{needed_kmh:.1f}",
        now=_ran(repeat.now),
        earlier=tuple(
            ThenView(
                ran=_ran(earlier.ran),
                compared=earlier.compared,
                said=_compared(repeat.now, earlier),
            )
            for earlier in repeat.earlier
        ),
        sorting=_sorting(repeat.earlier[-1].ran, schedule),
    )


def build(
    compared: ThenAndNow, road: Road, belts: Belts, schedule: PlanSchedule
) -> ProgressView:
    """``belts`` are the training speeds that go with the goal."""
    line = road.line
    goal, km_s = format_race_time(line.target_s), 1000 * line.target_s / line.distance_m
    needed: dict[Thread, float] = {
        "Threshold": belts.threshold,
        "VO2": belts.vo2,
        "Goal pace": 3600 / km_s,
    }
    return ProgressView(
        goal=goal,
        pace=format_race_time(km_s),
        kmh=f"{3600 / km_s:.1f}",
        chases=tuple(_chase(chase, goal, road.ahead) for chase in compared.chases),
        repeats=tuple(
            _repeat(each, needed[each.thread], schedule) for each in compared.repeats
        ),
        covered_every_s=COVERED_EVERY_S,
        beat_every_s=BEAT_EVERY_S,
        day_to_day_bpm=_DAY_TO_DAY_BPM,
        study=_STUDY,
    )
