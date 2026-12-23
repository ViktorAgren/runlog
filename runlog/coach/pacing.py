"""How to run a test: the belt speeds for a finishing time, and when to change them.

A belt only shows the speed it is set to, so a test on one can stop well short of what
the runner has. The heart rate that others hold in races shows when it does.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING

from runlog.analyze import analytics, streams

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from datetime import date

    from runlog.analyze.race import RaceTest
    from runlog.analyze.streams import StreamSample
    from runlog.coach.road import PastTest, Road

# Average heart rate in races, as a share of the maximum: figure 3 of
# https://doi.org/10.1371/journal.pone.0002943
_RACED = {5_000: 0.94, 10_000: 0.92}
# How far from it two in three of the runners were: figures 3 and 4.
_SPREAD = 0.02
# Halfway through and at the end of the 10 km races: figure 1.
_HALFWAY, _FINISH = 0.93, 0.95

STEP_KMH = 0.2  # at each check
_SLOWER_START_KMH = 0.3
_POINT_EVERY_M = 100

# Shares of the distance.
_START = 0.1
_CHECKS = (0.3, 0.5, 0.7)
_LAST_PART = 0.8


@dataclass(frozen=True, slots=True, kw_only=True)
class Belt:
    """Speeds that reach a finishing time without any change on the way."""

    opening_km: float
    opening_kmh: float
    kmh: float  # after the opening
    seconds: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Checks:
    """Where to look at heart rate in a test, and when to change speed."""

    at_km: tuple[float, ...]
    faster_below: int
    slower_from: int
    last_part_km: float  # where the last part starts, run without checks


@dataclass(frozen=True, slots=True, kw_only=True)
class EarlierTest:
    """Heart rate in a test that was run."""

    day: date
    distance_m: float
    seconds: float
    average_hr: int
    raced_hr: int | None  # what runners average in races of that distance
    was_easier: bool  # than nearly all of those races
    hr: tuple[tuple[float, int], ...]  # by kilometre


@dataclass(frozen=True, slots=True, kw_only=True)
class Pacing:
    """What heart rate has to say in the next test."""

    checks: Checks
    hr_max: float
    spread_bpm: int  # how far most runners are from the averages behind the checks
    earlier: EarlierTest | None


def _belt(km: float, kmh: float) -> Belt:
    opening_km, opening_kmh = _START * km, kmh - _SLOWER_START_KMH
    return Belt(
        opening_km=opening_km,
        opening_kmh=round(opening_kmh, 1),
        kmh=kmh,
        seconds=3600 * (opening_km / opening_kmh + (km - opening_km) / kmh),
    )


def belt(distance_m: float, seconds: float) -> Belt:
    """The slowest speeds that are fast enough, a tenth of a km/h at a time."""
    km = distance_m / 1000
    average = math.floor(36_000 * km / seconds)  # in tenths of a km/h
    speeds = (_belt(km, tenths / 10) for tenths in count(average))
    return next(each for each in speeds if round(each.seconds) <= round(seconds))


def lowest_raced(distance_m: float) -> float | None:
    """The share of the maximum that nearly everyone races a distance above."""
    raced = _RACED.get(round(distance_m))
    return raced - 2 * _SPREAD if raced else None


def checks(distance_m: float, hr_max: float) -> Checks | None:
    """None for a distance without known race heart rates."""
    raced = _RACED.get(round(distance_m))
    if raced is None:
        return None
    # There is no such curve for 5 km races: theirs moves up with their average.
    km, above_10k = distance_m / 1000, raced - _RACED[10_000]
    return Checks(
        at_km=tuple(round(share * km, 2) for share in _CHECKS),
        faster_below=round((_HALFWAY + above_10k) * hr_max),
        slower_from=round((_FINISH + above_10k) * hr_max),
        last_part_km=round(_LAST_PART * km, 2),
    )


def _hr_by_km(
    stretch: Sequence[StreamSample], distance_m: float
) -> tuple[tuple[float, int], ...]:
    """Heart rate every 100 m, averaged over the 200 m around it."""
    first, last = stretch[0].distance_m, stretch[-1].distance_m
    # A recording can end a few metres off the distance.
    each_m = distance_m / (last - first)
    points = []
    for metres in range(_POINT_EVERY_M, round(distance_m) + 1, _POINT_EVERY_M):
        beats = [
            sample.hr
            for sample in stretch
            if sample.hr is not None
            and abs((sample.distance_m - first) * each_m - metres) <= _POINT_EVERY_M
        ]
        if beats:
            points.append((metres / 1000, round(statistics.fmean(beats))))
    return tuple(points)


def _comparable(past: Sequence[PastTest], distance_m: float) -> RaceTest | None:
    """The last test over a distance, or else the last one over a shorter distance."""
    tests = [each.test for each in past if each.test.effort.distance_m <= distance_m]
    return max(
        tests,
        key=lambda test: (test.effort.distance_m == distance_m, test.effort.when),
        default=None,
    )


def _earlier(
    conn: sqlite3.Connection, test: RaceTest | None, hr_max: float
) -> EarlierTest | None:
    if test is None or test.activity_id is None:
        return None
    effort, stream = test.effort, streams.full_stream(conn, test.activity_id)
    stretch = analytics.effort_stretch(
        [(sample.offset_s, sample.distance_m) for sample in stream], effort.distance_m
    )
    if stretch is None or effort.avg_hr is None:
        return None
    start, end = stretch
    raced = _RACED.get(round(effort.distance_m))
    lowest = lowest_raced(effort.distance_m)
    return EarlierTest(
        day=effort.when,
        distance_m=effort.distance_m,
        seconds=effort.seconds,
        average_hr=round(effort.avg_hr),
        raced_hr=round(raced * hr_max) if raced else None,
        was_easier=lowest is not None and effort.avg_hr < lowest * hr_max,
        hr=_hr_by_km(stream[start : end + 1], effort.distance_m),
    )


def build(conn: sqlite3.Connection, road: Road, hr_max: float) -> Pacing | None:
    """For the next test; None without one, or without races to hold it against."""
    if not road.ahead:
        return None
    distance_m = road.ahead[0].distance_m
    limits = checks(distance_m, hr_max)
    if limits is None:
        return None
    return Pacing(
        checks=limits,
        hr_max=hr_max,
        spread_bpm=round(_SPREAD * hr_max),
        earlier=_earlier(conn, _comparable(road.past, distance_m), hr_max),
    )
