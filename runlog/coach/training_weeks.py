"""What every week of running held: how long it was, and how much of it was fast."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING

from runlog.analyze import streams
from runlog.analyze.metrics import PLAUSIBLE_PACE_S_PER_KM
from runlog.plan import progress
from runlog.plan.schedule import monday_of

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator, Sequence
    from datetime import date

    from runlog.analyze.metrics import Run
    from runlog.analyze.streams import StreamSample
    from runlog.plan.progress import LapSplit
    from runlog.plan.steps import Block

# The same all year, so that every week counts alike.
FAST_KMH = 12.0
# A belt at 12.0 is recorded anywhere from 11.8 to 12.2 km/h.
_RECORDED = 0.98
# Anything shorter is a stride, whatever its pace.
_SHORTEST_S = 60
_BLOCK_S = 30


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingWeek:
    """The running of one Monday-to-Sunday week."""

    monday: date
    minutes: float
    fast: float  # of those, at FAST_KMH or faster


def _is_fast(seconds: float, distance_m: float) -> bool:
    if distance_m <= 0:
        return False
    pace_s = 1000 * seconds / distance_m
    return PLAUSIBLE_PACE_S_PER_KM[0] <= pace_s <= 3600 / (FAST_KMH * _RECORDED)


def _fast_laps(laps: Sequence[LapSplit]) -> float:
    return sum(
        lap.seconds
        for lap in laps
        if lap.seconds
        and lap.seconds >= _SHORTEST_S
        and _is_fast(lap.seconds, lap.distance_m or 0.0)
    )


def _blocks(stream: Sequence[StreamSample]) -> Iterator[tuple[int, float]]:
    """The seconds and metres of every half minute."""
    start = stream[0]
    for sample in stream:
        seconds = sample.offset_s - start.offset_s
        if seconds >= _BLOCK_S:
            yield seconds, sample.distance_m - start.distance_m
            start = sample


def _fast_stretches(stream: Sequence[StreamSample]) -> float:
    if not stream:
        return 0.0
    stretches = [
        sum(seconds for seconds, _metres in blocks)
        for is_fast, blocks in groupby(_blocks(stream), lambda block: _is_fast(*block))
        if is_fast
    ]
    return sum(seconds for seconds in stretches if seconds >= _SHORTEST_S)


def fast_minutes(laps: Sequence[LapSplit], stream: Sequence[StreamSample]) -> float:
    """Minutes at a fast pace, by the laps where a run has them.

    The recorded points lose some seconds around every rep.
    """
    return (_fast_laps(laps) if laps else _fast_stretches(stream)) / 60


def planned_fast_minutes(blocks: Sequence[Block]) -> float:
    """The same for a planned session, from its belt settings."""
    seconds = sum(
        block.times * step.seconds
        for block in blocks
        for step in block.steps
        if step.kmh >= FAST_KMH and step.seconds >= _SHORTEST_S
    )
    return seconds / 60


def load(conn: sqlite3.Connection, runs: Sequence[Run]) -> tuple[TrainingWeek, ...]:
    """Every week with a run in it, by its Monday."""
    minutes: dict[date, float] = defaultdict(float)
    fast: dict[date, float] = defaultdict(float)
    for run in runs:
        monday = monday_of(run.start.date())
        stream = streams.full_stream(conn, run.activity_id)
        minutes[monday] += (run.moving_s or 0) / 60
        fast[monday] += fast_minutes(progress.lap_splits(conn, run, stream), stream)
    return tuple(
        TrainingWeek(monday=monday, minutes=minutes[monday], fast=fast[monday])
        for monday in sorted(minutes)
    )
