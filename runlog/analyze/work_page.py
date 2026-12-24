"""The weeks of running behind every test, for the plan's page.

Pure formatting. The page adds the weeks ahead itself, because they change with the days
off that are picked there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from runlog.analyze.forecast import format_race_time
from runlog.coach.training_weeks import FAST_KMH

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from datetime import date

    from runlog.analyze.race import RaceTest
    from runlog.coach.road import Line, NextTest, Road
    from runlog.coach.then_and_now import ThenAndNow
    from runlog.coach.training_weeks import TrainingWeek


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkTest:
    """A test that was run, or one that is still to come."""

    day: date
    what: str
    note: str
    worth_s: int  # over the goal race's distance
    is_run: bool
    is_best: bool
    was_held_back: bool  # run, but not all-out


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkView:
    weeks: tuple[TrainingWeek, ...]  # that were run
    tests: tuple[WorkTest, ...]  # by day, the goal race last
    distance: str  # of the goal race
    fast_pace: str  # per km, the same speed as fast_kmh
    fast_kmh: str


def _what(distance_m: float, seconds: float) -> str:
    return f"{distance_m / 1000:g} km in {format_race_time(seconds)}"


def _past(
    test: RaceTest, line: Line, best: RaceTest, held_back: Collection[date]
) -> WorkTest:
    effort, was_held_back = test.effort, test.effort.when in held_back
    notes = [
        *(["your best so far"] if test is best else []),
        *(["not all-out"] if was_held_back else []),
    ]
    return WorkTest(
        day=effort.when,
        what=_what(effort.distance_m, effort.seconds),
        note=", ".join(notes),
        worth_s=round(line.worth_s(test)),
        is_run=True,
        is_best=test is best,
        was_held_back=was_held_back,
    )


def _ahead(test: NextTest, line: Line) -> WorkTest:
    return WorkTest(
        day=test.day,
        what=_what(test.distance_m, test.needed_s),
        note="the race" if test.day == line.race_day else "",
        worth_s=round(line.seconds(test.day, line.distance_m)),
        is_run=False,
        is_best=False,
        was_held_back=False,
    )


def build(weeks: Sequence[TrainingWeek], road: Road, compared: ThenAndNow) -> WorkView:
    line = road.line
    ran = [past.test for past in road.past]
    best = max(ran, key=lambda test: test.vdot)
    held_back = {
        chaser.test.effort.when
        for chase in compared.chases
        for chaser in chase.chasers
        if chaser.was_all_out is False
    }
    return WorkView(
        weeks=tuple(weeks),
        tests=(
            *(_past(test, line, best, held_back) for test in ran),
            *(_ahead(test, line) for test in road.ahead),
        ),
        distance=f"{line.distance_m / 1000:g} km",
        fast_pace=format_race_time(3600 / FAST_KMH),
        fast_kmh=f"{FAST_KMH:g}",
    )
