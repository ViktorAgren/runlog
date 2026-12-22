"""What has to be true by when, to run the goal time.

The line from the last test to the goal gives a race fitness (VDOT) for every day. For a
test that is a time. For training it is the belt speeds a runner at that fitness does
threshold and VO2 reps at, from the same tables new paces come from. Sessions at goal
pace are checkpoints too, because each block asks for more minutes at it.
"""

from __future__ import annotations

import itertools
import statistics
from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import TYPE_CHECKING

from runlog.analyze import race
from runlog.analyze.analytics import EffortRecord
from runlog.analyze.race import RaceTest
from runlog.coach import paces, rep_sessions
from runlog.plan.revise import zone_of

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from runlog.coach.paces import Proposal
    from runlog.coach.progression import NextSpeed
    from runlog.coach.rep_sessions import RepSession, Thread
    from runlog.coach.road import Line, NextTest, Road
    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.revise import Zone
    from runlog.plan.schedule import PlannedSession, PlanSchedule, RepSet

_RESULTS_EACH_WAY = 12  # a second per km apart, around what the line asks for


@dataclass(frozen=True, slots=True, kw_only=True)
class Belts:
    """Belt speeds in km/h for the two kinds of reps that are led by pace."""

    threshold: float
    vo2: float


@dataclass(frozen=True, slots=True, kw_only=True)
class TimeCheck:
    """A race or time trial on the line, the goal race included."""

    session: PlannedSession
    distance_m: float
    needed_s: float
    belts: Belts  # what the line goes with on that day


@dataclass(frozen=True, slots=True, kw_only=True)
class PaceCheck:
    """The most minutes at goal pace that a block of the plan asks for."""

    session: PlannedSession
    reps: RepSet
    belts: Belts


Checkpoint = TimeCheck | PaceCheck


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """What running the next test in a given time would mean."""

    seconds: int
    ahead_s: int  # of the line, negative when behind it
    worth_s: float  # over the race distance
    next_needed_s: float  # what the test after it then takes
    belts: Belts  # of the sessions after it


@dataclass(frozen=True, slots=True, kw_only=True)
class Stakes:
    """What the next test decides, for a range of results from fast to slow."""

    test: NextTest
    after: NextTest
    first_day: date  # of the new speeds
    in_use: Belts  # what the sessions before it are run at
    results: tuple[Result, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Checkpoints:
    every: tuple[Checkpoint, ...]  # by day, past ones included, the race last
    threshold: RepSession | None  # the last session of each kind
    vo2: RepSession | None
    stakes: Stakes | None  # None when no test is left before the race


def _belt(vdot: float, zone: Zone) -> float:
    fast_s, slow_s = paces.zone_paces(vdot, zone)
    return round(3600 / statistics.fmean((fast_s, slow_s)), 1)


def _belts(vdot: float) -> Belts:
    """The middle of the pace ranges that go with a race fitness."""
    return Belts(threshold=_belt(vdot, "Threshold"), vo2=_belt(vdot, "VO2"))


def _time_checks(schedule: PlanSchedule, line: Line) -> list[TimeCheck]:
    return [
        TimeCheck(
            session=session,
            distance_m=distance_m,
            needed_s=line.seconds(session.day, distance_m),
            belts=_belts(line.vdot(session.day)),
        )
        for session in schedule.sessions
        if (distance_m := session.test_distance_m) is not None
    ]


def _pace_checks(schedule: PlanSchedule, line: Line) -> list[PaceCheck]:
    """The first session with the most minutes at goal pace in each block."""
    starts = [phase.monday for phase in schedule.phases]
    at_goal_pace = [
        PaceCheck(session=s, reps=reps, belts=_belts(line.vdot(s.day)))
        for s in schedule.sessions
        if (reps := s.rep_set) is not None
        and rep_sessions.planned_thread(s, schedule) == "Goal pace"
    ]
    blocks = itertools.groupby(
        at_goal_pace, key=lambda check: bisect_right(starts, check.session.day)
    )
    return [
        max(checks, key=lambda check: check.reps.count * check.reps.seconds)
        for _block, checks in blocks
    ]


def _in_use(schedule: PlanSchedule, speeds: Sequence[NextSpeed]) -> Belts | None:
    """What the next sessions are run at; None when the plan gives no speeds."""
    current = {speed.zone: speed.kmh for speed in speeds}
    threshold = current.get("Threshold", schedule.belt_kmh("threshold"))
    vo2 = current.get("VO2", schedule.belt_kmh("vo2"))
    if threshold is None or vo2 is None:
        return None
    return Belts(threshold=threshold, vo2=vo2)


def _belts_after(proposal: Proposal | None, in_use: Belts) -> Belts:
    """A test moves a zone to its new range, and never slows it down on the way up."""
    after = {"Threshold": in_use.threshold, "VO2": in_use.vo2}
    for zone in proposal.zones if proposal else ():
        belt = float(zone.proposed.belt)
        if zone.move == "FASTER":
            after[zone.zone] = max(belt, after[zone.zone])
        elif zone.move == "SLOWER":
            after[zone.zone] = belt
    return Belts(threshold=after["Threshold"], vo2=after["VO2"])


def _run_in(test: NextTest, seconds: int) -> RaceTest | None:
    """The test as if it had been run in a time; None for one nobody runs."""
    vdot = race.vdot(test.distance_m, seconds)
    if vdot is None:
        return None
    effort = EffortRecord(
        label=f"{test.distance_m / 1000:g}k",
        distance_m=test.distance_m,
        seconds=seconds,
        when=test.day,
    )
    return RaceTest(effort=effort, vdot=vdot)


def _stakes(
    schedule: PlanSchedule,
    road: Road,
    workouts: Sequence[WorkoutDetail],
    in_use: Belts,
) -> Stakes | None:
    if len(road.ahead) < 2:
        return None
    test, after = road.ahead[:2]
    first_day = next(
        (s.day for s in schedule.sessions if s.day > test.day and zone_of(s.kind)), None
    )
    if first_day is None:
        return None
    apart_s = round(test.distance_m / 1000)
    middle = round(test.needed_s / apart_s)
    results = []
    for steps in range(middle - _RESULTS_EACH_WAY, middle + _RESULTS_EACH_WAY + 1):
        seconds = steps * apart_s
        run = _run_in(test, seconds)
        if run is None:
            continue
        proposal = paces.propose(schedule, [run], workouts, test.day + timedelta(1))
        from_there = replace(road.line, start=run)
        results.append(
            Result(
                seconds=seconds,
                ahead_s=round(test.needed_s) - seconds,
                worth_s=road.line.worth_s(run),
                next_needed_s=from_there.seconds(after.day, after.distance_m),
                belts=_belts_after(proposal, in_use),
            )
        )
    return Stakes(
        test=test,
        after=after,
        first_day=first_day,
        in_use=in_use,
        results=tuple(results),
    )


def _last(history: Sequence[RepSession], thread: Thread) -> RepSession | None:
    return next((ran for ran in reversed(history) if ran.thread == thread), None)


def build(
    schedule: PlanSchedule,
    road: Road,
    history: Sequence[RepSession],
    workouts: Sequence[WorkoutDetail],
    speeds: Sequence[NextSpeed],
) -> Checkpoints:
    every: list[Checkpoint] = [
        *_time_checks(schedule, road.line),
        *_pace_checks(schedule, road.line),
    ]
    in_use = _in_use(schedule, speeds)
    return Checkpoints(
        every=tuple(sorted(every, key=lambda check: check.session.day)),
        threshold=_last(history, "Threshold"),
        vo2=_last(history, "VO2"),
        stakes=_stakes(schedule, road, workouts, in_use) if in_use else None,
    )
