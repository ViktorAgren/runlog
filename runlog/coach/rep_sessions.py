"""Interval sessions as they were run, and the kind of work each one was.

Speeds come from the laps. Heart rate is only kept when it was really recorded: it drops
in the jog before a rep and climbs through the rep, so a session where most reps show no
climb holds values an export filled in.
"""

from __future__ import annotations

import itertools
import statistics
from dataclasses import dataclass
from datetime import timedelta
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
Beat = tuple[int, int]  # seconds into a rep, bpm

BEAT_EVERY_S = 10
# The plan's paces fit the sessions from this long before it too. Further back, what is
# threshold pace now was VO2 work.
_PACES_FIT = timedelta(weeks=8)
# Heart rate takes about this long to show how hard a rep is.
_TELLING_S = 120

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
    is_indoor: bool
    is_timed: bool  # the reps ended on time, not at a distance
    beats: tuple[tuple[Beat, ...], ...]  # by rep, empty when it wasn't recorded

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


def _starts(laps: tuple[LapSplit, ...]) -> dict[int, float]:
    """When each lap began, by its index."""
    offsets = itertools.accumulate((lap.seconds or 0 for lap in laps), initial=0)
    return {lap.index: start for lap, start in zip(laps, offsets, strict=False)}


def _rep_beats(
    rep_s: float, start_s: float, stream: Sequence[StreamSample]
) -> tuple[Beat, ...]:
    steps: dict[int, list[float]] = {}
    for sample in stream:
        into_s = sample.offset_s - start_s
        if sample.hr is not None and 0 <= into_s < rep_s:
            step = int(into_s // BEAT_EVERY_S) * BEAT_EVERY_S
            steps.setdefault(step, []).append(sample.hr)
    return tuple((at, round(statistics.fmean(hr))) for at, hr in sorted(steps.items()))


def beats(
    laps: tuple[LapSplit, ...], stream: Sequence[StreamSample]
) -> tuple[tuple[Beat, ...], ...]:
    """Heart rate through each rep, averaged every ``BEAT_EVERY_S``."""
    starts = _starts(laps)
    return tuple(
        _rep_beats(rep.seconds, starts[rep.index], stream)
        for rep in progress.work_reps(laps)
        if rep.seconds
    )


def peak_hr(laps: tuple[LapSplit, ...], stream: Sequence[StreamSample]) -> float | None:
    """The highest heart rate in the reps; None when it wasn't really recorded."""
    starts = _starts(laps)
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


def threshold_hr(schedule: PlanSchedule) -> tuple[int, int] | None:
    """The heart rate range the plan ends on for threshold reps."""
    ranges = [
        (session.hr_low, session.hr_high)
        for session in schedule.sessions
        if planned_thread(session, schedule) == "Threshold"
        and session.hr_low is not None
        and session.hr_high is not None
    ]
    return ranges[-1] if ranges else None


def paces_fit_from(schedule: PlanSchedule) -> date:
    """The first day whose sessions can be told apart by the plan's paces."""
    return schedule.sessions[0].day - _PACES_FIT


def _thread_by_effort(
    pace_s: float, rep_s: float, peak: float | None, schedule: PlanSchedule
) -> Thread | None:
    """What reps were at the time, going by heart rate where it can tell."""
    nearest, hr_range = thread_of(pace_s, None, schedule), threshold_hr(schedule)
    if peak is None or hr_range is None or rep_s < _TELLING_S:
        return nearest
    low, high = hr_range
    if round(peak) > high:
        return "VO2"
    return nearest or ("Threshold" if round(peak) >= low else None)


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
        rep_s, peak = statistics.median(lengths), peak_hr(laps, stream)
        found.append(
            RepSession(
                day=day,
                activity_id=run.activity_id,
                thread=(
                    thread_of(pace_s, planned.get(run.activity_id), schedule)
                    if day >= paces_fit_from(schedule)
                    else _thread_by_effort(pace_s, rep_s, peak, schedule)
                ),
                count=len(reps),
                rep_s=rep_s,
                pace_s=pace_s,
                peak_hr=peak,
                is_indoor=run.is_indoor,
                is_timed=run.is_indoor or run.activity_id in planned,
                beats=beats(laps, stream) if peak is not None else (),
            )
        )
    return tuple(found)
