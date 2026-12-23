"""Earlier runs next to the latest one: tests against goal pace, workouts by heart rate.

A test is held against a runner at the goal's pace, by the distance between them. A
workout is held against an earlier one of its kind over the last minute both had of each
rep, because before that heart rate says more about the rest than about the rep.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, get_args

import numpy as np

from runlog.analyze import analytics, streams
from runlog.coach import pacing
from runlog.coach.rep_sessions import BEAT_EVERY_S, Thread
from runlog.coach.road import RACE_EFFORT

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence

    from runlog.analyze.analytics import EffortRecord
    from runlog.analyze.race import RaceTest
    from runlog.coach.rep_sessions import Beat, RepSession
    from runlog.coach.road import Line, Road

Span = tuple[int, int]  # seconds into a rep

COVERED_EVERY_S = 10
# Heart rate is compared over the end of a rep, once it has had time to settle.
_COMPARED_S = 60
SETTLED_S = 180
# Shorter reps are strides, whatever their pace.
_SHORTEST_S: dict[Thread, float] = {"Threshold": 120, "VO2": 120, "Goal pace": 60}


@dataclass(frozen=True, slots=True, kw_only=True)
class Chaser:
    """A test, as the distance covered along the way."""

    test: RaceTest
    covered_m: tuple[int, ...]  # every COVERED_EVERY_S from the start, and at the end
    behind_m: float  # once either has finished; negative when ahead
    was_all_out: bool | None  # None without heart rate


@dataclass(frozen=True, slots=True, kw_only=True)
class Chase:
    """The tests over one distance, against a runner who holds the goal's pace."""

    distance_m: float
    goal_s: float  # how long that runner takes
    chasers: tuple[Chaser, ...]  # newest first


@dataclass(frozen=True, slots=True, kw_only=True)
class Earlier:
    """An earlier workout, held against the latest of its kind."""

    ran: RepSession
    compared: tuple[Span | None, ...]  # by rep, None where heart rate can't tell
    bpm_change: float | None  # how much higher it is now over those; None without any


@dataclass(frozen=True, slots=True, kw_only=True)
class Repeat:
    """A kind of workout that came back."""

    thread: Thread
    now: RepSession
    earlier: tuple[Earlier, ...]  # newest first


@dataclass(frozen=True, slots=True, kw_only=True)
class ThenAndNow:
    chases: tuple[Chase, ...]  # shortest distance first
    repeats: tuple[Repeat, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Track:
    """A test, point by point."""

    test: RaceTest
    seconds: list[float]
    metres: list[float]

    def at(self, seconds: float) -> float:
        return float(np.interp(seconds, self.seconds, self.metres))

    @property
    def covered_m(self) -> tuple[int, ...]:
        steps = range(0, math.ceil(self.test.effort.seconds), COVERED_EVERY_S)
        return *(round(self.at(step)) for step in steps), round(self.metres[-1])


def _track(conn: sqlite3.Connection, test: RaceTest) -> _Track | None:
    if test.activity_id is None:
        return None
    effort = test.effort
    points = [
        (sample.offset_s, sample.distance_m)
        for sample in streams.full_stream(conn, test.activity_id)
    ]
    stretch = analytics.effort_stretch(points, effort.distance_m)
    if stretch is None:
        return None
    ran = points[stretch[0] : stretch[1] + 1]
    (first_s, first_m), (last_s, last_m) = ran[0], ran[-1]
    # A recording can end a few metres off the distance, and its time allows for that.
    each_s = effort.seconds / (last_s - first_s)
    each_m = effort.distance_m / (last_m - first_m)
    return _Track(
        test=test,
        seconds=[(at_s - first_s) * each_s for at_s, _metres in ran],
        metres=[(covered_m - first_m) * each_m for _seconds, covered_m in ran],
    )


def _was_all_out(effort: EffortRecord, hr_max: float) -> bool | None:
    if effort.avg_hr is None:
        return None
    share = pacing.lowest_raced(effort.distance_m) or RACE_EFFORT
    return effort.avg_hr >= share * hr_max


def _chaser(track: _Track, goal_s: float, hr_max: float) -> Chaser:
    effort = track.test.effort
    end_s = min(goal_s, effort.seconds)
    return Chaser(
        test=track.test,
        covered_m=track.covered_m,
        behind_m=effort.distance_m * end_s / goal_s - track.at(end_s),
        was_all_out=_was_all_out(effort, hr_max),
    )


def _chase(tracks: Sequence[_Track], line: Line, hr_max: float) -> Chase:
    distance_m = tracks[0].test.effort.distance_m
    goal_s = line.target_s * distance_m / line.distance_m
    return Chase(
        distance_m=distance_m,
        goal_s=goal_s,
        chasers=tuple(_chaser(track, goal_s, hr_max) for track in reversed(tracks)),
    )


def _chases(conn: sqlite3.Connection, road: Road, hr_max: float) -> tuple[Chase, ...]:
    found: dict[float, list[_Track]] = {}
    for past in road.past:
        if (track := _track(conn, past.test)) is not None:
            found.setdefault(past.test.effort.distance_m, []).append(track)
    return tuple(
        _chase(tracks, road.line, hr_max) for _m, tracks in sorted(found.items())
    )


def _compare_rep(
    now: Sequence[Beat], then: Sequence[Beat]
) -> tuple[Span, float] | None:
    """The last minute both had of a rep, and the change in heart rate over it."""
    if not now or not then:
        return None
    end_s = min(now[-1][0], then[-1][0]) + BEAT_EVERY_S
    start_s = end_s - _COMPARED_S
    one, other = (
        [bpm for at_s, bpm in beats if start_s <= at_s < end_s] for beats in (now, then)
    )
    if end_s < SETTLED_S or not one or not other:
        return None
    return (start_s, end_s), statistics.fmean(one) - statistics.fmean(other)


def _compare(now: RepSession, then: RepSession) -> Earlier:
    reps = [
        _compare_rep(one, other)
        for one, other in zip(now.beats, then.beats, strict=False)
    ]
    changes = [rep[1] for rep in reps if rep is not None]
    return Earlier(
        ran=then,
        compared=tuple(rep[0] if rep else None for rep in reps),
        bpm_change=statistics.fmean(changes) if changes else None,
    )


def _repeats(history: Sequence[RepSession]) -> tuple[Repeat, ...]:
    ran = [r for r in history if r.thread and r.rep_s >= _SHORTEST_S[r.thread]]
    on_day = Counter(each.day for each in ran)
    found = []
    for thread in get_args(Thread):
        # A workout saved as two recordings is whole in neither of them.
        alike = [
            each for each in ran if each.thread == thread and on_day[each.day] == 1
        ]
        if len(alike) > 1:
            *earlier, now = alike
            compared = tuple(_compare(now, then) for then in reversed(earlier))
            found.append(Repeat(thread=thread, now=now, earlier=compared))
    return tuple(found)


def build(
    conn: sqlite3.Connection, road: Road, history: Sequence[RepSession], hr_max: float
) -> ThenAndNow | None:
    """None until there is a test, or a kind of workout that was run twice."""
    chases, repeats = _chases(conn, road, hr_max), _repeats(history)
    return ThenAndNow(chases=chases, repeats=repeats) if chases or repeats else None
