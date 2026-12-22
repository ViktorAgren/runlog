"""Compare heart rate between workouts at the same belt speed.

Times only come on test days. In between, heart rate at a given speed shows whether
the same work is getting cheaper, but it climbs through a rep and from one rep to the
next. So every session is read at one fixed point: the fourth minute of the second and
third rep, or minutes 15 to 30 of a steady run. Treadmill runs only: outside, hills,
wind and GPS error hide small changes.

A rep where heart rate hardly climbs is left out. The jog before it lets heart rate
drop and the rep drives it up again, so a level line was never measured: recordings
fill the gaps a sensor leaves with one.

Pure: takes loaded laps and streams.
"""

from __future__ import annotations

import itertools
import statistics
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

from runlog.analyze import stats
from runlog.plan import progress

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import date

    from runlog.analyze.stats import TrendTest
    from runlog.analyze.streams import StreamSample
    from runlog.plan.progress import LapSplit

Point = Literal["reps", "steady"]
Direction = Literal["falling", "rising", "no clear change"]

_REP_WINDOW_S = (180, 240)
_REP_OPENING_S = 60
_MIN_CLIMB_BPM = 10.0  # from a rep's first minute to its fourth
_REP_SLACK_S = 5  # a four-minute rep is often stopped a second or two early
_STEADY_WINDOW_S = (900, 1800)
_STEADY_BLOCKS = 3
_MIN_HR_SAMPLES = 3
# Belts move in steps of 0.1 km/h, worth well under a beat a minute each.
_SAME_KMH = 0.15
# A trend through fewer sessions than this says nothing about the athlete.
_MIN_SESSIONS = 4
_RECENT = timedelta(days=35)


@dataclass(frozen=True, slots=True, kw_only=True)
class Reading:
    """Heart rate at the comparison point of one session."""

    day: date
    kmh: float
    hr: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SameSpeed:
    """Sessions run at one belt speed, oldest first."""

    kmh: float  # of the newest session
    point: Point
    readings: tuple[Reading, ...]

    @property
    def trend(self) -> TrendTest | None:
        return stats.trend_test([(r.day, r.hr) for r in self.readings])

    @property
    def direction(self) -> Direction:
        """Falling or rising only when the scatter can't explain the change."""
        if self.trend is None:
            return "no clear change"
        low, high = self.trend.ci_30d
        if high < 0:
            return "falling"
        return "rising" if low > 0 else "no clear change"


def _mean_hr(
    stream: Sequence[StreamSample], start_s: float, end_s: float
) -> float | None:
    beats = [s.hr for s in stream if s.hr is not None and start_s <= s.offset_s < end_s]
    return statistics.fmean(beats) if len(beats) >= _MIN_HR_SAMPLES else None


def _rep_hr(stream: Sequence[StreamSample], start_s: float) -> float | None:
    """Heart rate in a rep's fourth minute; None when it never climbed to it."""
    begin, end = _REP_WINDOW_S
    opening = _mean_hr(stream, start_s, start_s + _REP_OPENING_S)
    hr = _mean_hr(stream, start_s + begin, start_s + end)
    if opening is None or hr is None or hr - opening < _MIN_CLIMB_BPM:
        return None
    return hr


def rep_reading(
    day: date, laps: tuple[LapSplit, ...], stream: Sequence[StreamSample]
) -> Reading | None:
    """The fourth minute of reps two and three; None without two such reps."""
    reps = progress.work_reps(laps)[1:3]
    measured = [
        (rep.index, rep.seconds, rep.distance_m)
        for rep in reps
        if rep.seconds and rep.distance_m
    ]
    shortest = _REP_WINDOW_S[1] - _REP_SLACK_S
    if len(measured) < 2 or any(seconds < shortest for _i, seconds, _m in measured):
        return None
    speeds = [metres / seconds * 3.6 for _i, seconds, metres in measured]
    if max(speeds) - min(speeds) > _SAME_KMH:
        return None
    offsets = itertools.accumulate((lap.seconds or 0 for lap in laps), initial=0)
    starts = {lap.index: start for lap, start in zip(laps, offsets, strict=False)}
    beats = [
        hr
        for index, _s, _m in measured
        if (hr := _rep_hr(stream, starts[index])) is not None
    ]
    if len(beats) < 2:
        return None
    return Reading(day=day, kmh=statistics.fmean(speeds), hr=statistics.fmean(beats))


def _speed_kmh(
    stream: Sequence[StreamSample], start_s: float, end_s: float
) -> float | None:
    window = [s for s in stream if start_s <= s.offset_s <= end_s]
    if len(window) < 2 or window[-1].offset_s == window[0].offset_s:
        return None
    metres = window[-1].distance_m - window[0].distance_m
    return metres / (window[-1].offset_s - window[0].offset_s) * 3.6


def steady_reading(day: date, stream: Sequence[StreamSample]) -> Reading | None:
    """Minutes 15 to 30, when the belt held one speed all the way through."""
    begin, end = _STEADY_WINDOW_S
    if not stream or stream[-1].offset_s < end:
        return None
    block = (end - begin) / _STEADY_BLOCKS
    speeds = [
        kmh
        for n in range(_STEADY_BLOCKS)
        if (kmh := _speed_kmh(stream, begin + n * block, begin + (n + 1) * block))
        is not None
    ]
    hr = _mean_hr(stream, begin, end)
    if hr is None or len(speeds) < _STEADY_BLOCKS:
        return None
    if max(speeds) - min(speeds) > _SAME_KMH:
        return None
    return Reading(day=day, kmh=statistics.fmean(speeds), hr=hr)


def group_by_speed(
    readings: Iterable[Reading], point: Point, today: date
) -> tuple[SameSpeed, ...]:
    """The speeds still being run, each with every session at it, fastest first."""
    groups: list[list[Reading]] = []
    for reading in sorted(readings, key=lambda r: r.day, reverse=True):
        home = next(
            (g for g in groups if abs(g[0].kmh - reading.kmh) <= _SAME_KMH), None
        )
        if home is None:
            groups.append([reading])
        else:
            home.append(reading)
    return tuple(
        SameSpeed(kmh=round(g[0].kmh, 1), point=point, readings=tuple(reversed(g)))
        for g in sorted(groups, key=lambda g: g[0].kmh, reverse=True)
        if len(g) >= _MIN_SESSIONS and today - g[0].day <= _RECENT
    )
