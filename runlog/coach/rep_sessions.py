"""Interval sessions as they were run, and the kind of work each one was.

Speeds come from the laps. Heart rate is only kept when it was really recorded: it drops
in the jog before a rep and climbs through the rep, so a session where most reps show no
climb holds values an export filled in.
"""

from __future__ import annotations

import itertools
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from runlog.analyze import streams
from runlog.plan import progress
from runlog.plan.revise import zone_of

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Mapping, Sequence
    from datetime import date

    from runlog.analyze.metrics import Run
    from runlog.analyze.streams import StreamSample
    from runlog.domain import ActivityId
    from runlog.plan.progress import LapSplit
    from runlog.plan.schedule import PlannedSession, PlanSchedule

Thread = Literal["Threshold", "VO2", "Goal pace"]

# A rep's opening is held against its end, a minute of each or half of a shorter rep.
_EDGE_S = 60.0
_SHORTEST_S = 60
_MIN_CLIMB_BPM = 8.0
# This far outside a pace range, a run was another kind of session.
_NEAR = 1.05


@dataclass(frozen=True, slots=True, kw_only=True)
class RepSession:
    """The work reps of one run."""

    day: date
    activity_id: ActivityId
    thread: Thread | None  # None for reps of another kind
    count: int
    rep_s: float  # of a typical rep
    pace_s: float
    peak_hr: float | None  # None when it wasn't really recorded

    @property
    def kmh(self) -> float:
        return 3600 / self.pace_s


def _climb(rep_s: float, start_s: float, stream: Sequence[StreamSample]) -> float:
    edge_s, end_s = min(_EDGE_S, rep_s / 2), start_s + rep_s
    first, last = (
        [s.hr for s in stream if s.hr is not None and begin <= s.offset_s < end]
        for begin, end in ((start_s, start_s + edge_s), (end_s - edge_s, end_s))
    )
    return statistics.fmean(last) - statistics.fmean(first) if first and last else 0.0


def peak_hr(laps: tuple[LapSplit, ...], stream: Sequence[StreamSample]) -> float | None:
    """The highest heart rate in the reps; None when it wasn't really recorded."""
    offsets = itertools.accumulate((lap.seconds or 0 for lap in laps), initial=0)
    starts = {lap.index: start for lap, start in zip(laps, offsets, strict=False)}
    reps = progress.work_reps(laps)
    climbs = [
        _climb(rep.seconds, starts[rep.index], stream) >= _MIN_CLIMB_BPM
        for rep in reps
        if rep.seconds and rep.seconds >= _SHORTEST_S
    ]
    if sum(climbs) * 2 <= len(climbs):
        return None
    return max((rep.max_hr for rep in reps if rep.max_hr is not None), default=None)


def planned_thread(session: PlannedSession, schedule: PlanSchedule) -> Thread | None:
    """The kind of rep work a planned session is; None for any other session."""
    race = schedule.race
    if session.rep_set is None:
        return None
    if race and session.pace_low_s and session.pace_low_s == race.pace_low_s:
        return "Goal pace"
    return zone_of(session.kind)


def _off(pace_s: float, low_s: float, high_s: float) -> float:
    """How many times faster or slower than a range a pace is; 1 inside it."""
    return max(low_s / pace_s, pace_s / high_s, 1.0)


def thread_of(
    pace_s: float, planned: PlannedSession | None, schedule: PlanSchedule
) -> Thread | None:
    """What the plan calls a run's reps, or the nearest range when it has none."""
    if planned is not None:
        low, high = planned.pace_low_s or pace_s, planned.pace_high_s or pace_s
        thread = planned_thread(planned, schedule)
        if thread is not None and _off(pace_s, low, high) <= _NEAR:
            return thread
    off: dict[Thread, float] = {}
    for session in schedule.sessions:
        thread = planned_thread(session, schedule)
        if thread and session.pace_low_s and session.pace_high_s:
            distance = _off(pace_s, session.pace_low_s, session.pace_high_s)
            off.setdefault(thread, distance)
    nearest = min(off, key=lambda thread: off[thread], default=None)
    return nearest if nearest and off[nearest] <= _NEAR else None


def load(
    conn: sqlite3.Connection,
    runs: Sequence[Run],
    schedule: PlanSchedule,
    planned: Mapping[ActivityId, PlannedSession],
    since: date,
) -> tuple[RepSession, ...]:
    """Every interval session from a day on, oldest first.

    ``planned`` holds the session each run did, for the runs that did one.
    """
    found: list[RepSession] = []
    for run in sorted(runs, key=lambda r: r.start):
        day = run.start.date()
        if day < since:
            continue
        stream = streams.full_stream(conn, run.activity_id)
        laps = progress.lap_splits(conn, run, stream)
        reps = progress.work_reps(laps)
        pace_s = progress.work_pace_s_per_km(reps)
        lengths = [rep.seconds for rep in reps if rep.seconds]
        if pace_s is None or not lengths:
            continue
        found.append(
            RepSession(
                day=day,
                activity_id=run.activity_id,
                thread=thread_of(pace_s, planned.get(run.activity_id), schedule),
                count=len(reps),
                rep_s=statistics.median(lengths),
                pace_s=pace_s,
                peak_hr=peak_hr(laps, stream),
            )
        )
    return tuple(found)
