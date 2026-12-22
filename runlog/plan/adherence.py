"""Pair runs with the planned sessions they did, allowing for days that moved.

A rep session is done by a run with reps of its length and pace, any other by a run
of about its time, with easy running and workouts kept apart. Where several fit, a
day's move weighs as much as a run a third longer or shorter. A session nothing fits
takes its own day's run when that was an attempt at it, such as other reps.

Pure: takes the parsed plan and the loaded runs, touches neither database nor clock.
"""

from __future__ import annotations

import math
import statistics
from datetime import timedelta
from typing import TYPE_CHECKING

from runlog.plan import progress

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.schedule import PlannedSession

# Monday's session can wait until Friday, the usual rest day.
_MAX_SHIFT_DAYS = 4
_DAY_COST = math.log(4 / 3)
# Rep length and pace are what tell one workout from another, so both must be close.
_REP_LENGTH_WITHIN = 1.25
_REP_PACE_WITHIN = 1.05
# On another day, a run this many times longer or shorter was not the session.
_TIME_WITHIN = 1.6
# On its own day, a run under this share of the planned time was not even an attempt.
_CUT_SHORT = 0.4
# Reps put a fifth of a run or more into Z4-5, even with heart rate lagging behind
# them. A long run's marathon-pace finish stays under that.
_WORKOUT_HARD_PCT = 20.0


def _is_workout(run: WorkoutDetail) -> bool:
    hard = run.hard_pct is not None and run.hard_pct >= _WORKOUT_HARD_PCT
    return hard or bool(progress.work_reps(run.laps))


def _can_move(planned: date, ran: date) -> bool:
    if planned.isocalendar()[:2] == ran.isocalendar()[:2]:
        return abs((ran - planned).days) <= _MAX_SHIFT_DAYS
    # Sunday's long run can slip to Monday.
    return ran - planned == timedelta(days=1)


def _shows_the_reps(session: PlannedSession, run: WorkoutDetail) -> bool:
    """Whether a run's laps hold reps of the planned length and pace."""
    reps = progress.work_reps(run.laps)
    pace = progress.work_pace_s_per_km(reps)
    lengths = [lap.seconds for lap in reps if lap.seconds]
    if session.rep_set is None or pace is None or not lengths:
        return False
    ratio = statistics.median(lengths) / session.rep_set.seconds
    low = session.pace_low_s if session.pace_low_s is not None else pace
    high = session.pace_high_s if session.pace_high_s is not None else pace
    return (
        1 / _REP_LENGTH_WITHIN <= ratio <= _REP_LENGTH_WITHIN
        and low / _REP_PACE_WITHIN <= pace <= high * _REP_PACE_WITHIN
    )


def _same_kind(session: PlannedSession, run: WorkoutDetail) -> bool:
    return session.rep_set is None and session.is_easy != _is_workout(run)


def _rank_on_its_day(
    session: PlannedSession, run: WorkoutDetail, share: float | None
) -> tuple[int, float] | None:
    if share is not None and share < _CUT_SHORT:
        return None
    if _same_kind(session, run):
        return 1, abs(math.log(share)) if share else 0.0
    if run.hard_pct is None and not run.laps:
        return 1, 0.0  # nothing recorded says it was another run
    return (2, 0.0) if session.is_easy or _is_workout(run) else None


def _rank(session: PlannedSession, run: WorkoutDetail) -> tuple[int, float] | None:
    """Sort key for a run as the answer to a session; None when it can't be one."""
    days = abs((run.day - session.day).days)
    if not _can_move(session.day, run.day):
        return None
    if _shows_the_reps(session, run):
        return 0, days * _DAY_COST
    planned_s = (session.minutes or 0.0) * 60
    share = run.moving_s / planned_s if planned_s and run.moving_s else None
    if days == 0:
        return _rank_on_its_day(session, run, share)
    if share is None or not _same_kind(session, run):
        return None
    off = abs(math.log(share))
    return (1, days * _DAY_COST + off) if off <= math.log(_TIME_WITHIN) else None


def match_runs(
    sessions: Sequence[PlannedSession], runs: Sequence[WorkoutDetail]
) -> dict[date, WorkoutDetail]:
    """The run that did each planned session, keyed by the day it was planned for."""
    ranked = sorted(
        (rank, session.day, position)
        for session in sessions
        if not session.is_rest
        for position, run in enumerate(runs)
        if (rank := _rank(session, run)) is not None
    )
    done: dict[date, WorkoutDetail] = {}
    taken: set[int] = set()
    for _, day, position in ranked:
        if day not in done and position not in taken:
            done[day] = runs[position]
            taken.add(position)
    return done
