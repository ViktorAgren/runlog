"""High-level derived training analytics (the calculations, not raw plots).

Everything here is pure and read-only. It builds on :mod:`runlog.analyze.
metrics` for canonical runs and adds the heavier models:

* Banister TRIMP -> Performance Management Chart (Fitness/Fatigue/Form).
* Acute:chronic workload ratio (injury-risk indicator).
* Efficiency factor (speed per heartbeat) with a fitted linear trend, and per
  run over its steady laps only.
* Aerobic decoupling (cardiac drift) over each long run's steady stretch, from
  the HR + velocity streams.
* True best efforts (fastest continuous 1k/5k/10k) via a sliding window over
  the per-point distance/time streams.
"""

from __future__ import annotations

import heapq
import itertools
import math
import statistics
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING

from runlog.analyze import metrics, streams
from runlog.db import quality, queries

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence

    from runlog.analyze.metrics import Run
    from runlog.analyze.streams import StreamSample
    from runlog.config import Sex
    from runlog.domain import ActivityId
    from runlog.plan.progress import LapSplit

# Banister TRIMP weighting factors by sex (HRr is the heart-rate reserve
# fraction): the exponential weights hard efforts, differently for each sex.
_TRIMP_COEFFS: dict[str, tuple[float, float]] = {
    "male": (0.64, 1.92),
    "female": (0.86, 1.67),
}


def trimp_coefficients(sex: Sex | None) -> tuple[float, float]:
    """The (a, b) Banister weights for ``sex``; male is the default/unknown case."""
    return _TRIMP_COEFFS.get(sex or "male", _TRIMP_COEFFS["male"])


CTL_DAYS = 42  # "Fitness" time constant
_ATL_DAYS = 7  # "Fatigue" time constant
# A run recorded without HR takes the load rate of this many runs nearest to it
# in pace, from within one fitness time constant: HR at a given pace drifts.
_LOAD_NEIGHBOURS = 5
_ACWR_ACUTE_DAYS = 7
_ACWR_CHRONIC_DAYS = 28
_ACWR_MIN_ACTIVE_DAYS = 14  # chronic base must be established before ACWR is valid
# Distances for both the best-effort pace record (bars) and the progression
# lines, so the two charts stay consistent.
_EFFORT_DISTANCES: tuple[tuple[str, float], ...] = (
    ("200m", 200.0),
    ("400m", 400.0),
    ("1k", 1000.0),
    ("2k", 2000.0),
    ("3k", 3000.0),
    ("5k", 5000.0),
    ("10k", 10000.0),
)


# --- Linear trend -----------------------------------------------------------


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson correlation, or None when it is undefined (flat input)."""
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    return sxy / math.sqrt(sxx * syy)


def correlation_matrix(
    labeled: Sequence[tuple[str, Sequence[tuple[date, float]]]],
    min_overlap: int = 5,
) -> tuple[list[str], list[list[float | None]]]:
    """Pairwise Pearson matrix over each pair's common dates (None if too few)."""
    labels = [label for label, _ in labeled]
    by_day = [dict(series) for _, series in labeled]
    size = len(labels)
    matrix: list[list[float | None]] = [[None] * size for _ in range(size)]
    for i in range(size):
        matrix[i][i] = 1.0
        for j in range(i + 1, size):
            common = sorted(set(by_day[i]) & set(by_day[j]))
            if len(common) >= min_overlap:
                value = pearson(
                    [by_day[i][day] for day in common],
                    [by_day[j][day] for day in common],
                )
                matrix[i][j] = matrix[j][i] = value
    return labels, matrix


@dataclass(frozen=True)
class Trend:
    slope_per_day: float
    intercept: float
    r: float
    fitted: list[tuple[date, float]]

    @property
    def per_30_days(self) -> float:
        return self.slope_per_day * 30


def linear_trend(points: Sequence[tuple[date, float]]) -> Trend | None:
    """Ordinary least-squares fit of value vs. day; None if under two points."""
    if len(points) < 2:
        return None
    base = points[0][0].toordinal()
    xs = [p[0].toordinal() - base for p in points]
    ys = [p[1] for p in points]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    syy = sum((y - mean_y) ** 2 for y in ys)
    slope = sxy / sxx if sxx else 0.0
    intercept = mean_y - slope * mean_x
    r = sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0
    fitted = [(p[0], slope * x + intercept) for p, x in zip(points, xs, strict=True)]
    return Trend(slope_per_day=slope, intercept=intercept, r=r, fitted=fitted)


# --- TRIMP & Performance Management Chart ------------------------------------


def run_trimp(
    run: Run, hr_max: float, hr_rest: float, sex: Sex | None = None
) -> float | None:
    """Banister training impulse for one run (needs avg HR and duration)."""
    if run.avg_hr is None or not run.moving_s or hr_max <= hr_rest:
        return None
    reserve = (run.avg_hr - hr_rest) / (hr_max - hr_rest)
    reserve = max(0.0, min(1.0, reserve))
    minutes = run.moving_s / 60
    a, b = trimp_coefficients(sex)
    return minutes * reserve * a * math.exp(b * reserve)


def _estimated_trimp(run: Run, scored: Sequence[tuple[Run, float]]) -> float | None:
    if run.avg_pace_s_per_km is None or not run.moving_s:
        return None
    rates = [
        (abs(other.avg_pace_s_per_km - run.avg_pace_s_per_km), score / other.moving_s)
        for other, score in scored
        if other.avg_pace_s_per_km is not None
        and other.moving_s
        and abs((other.start.date() - run.start.date()).days) <= CTL_DAYS
    ]
    if not rates:
        return None
    nearest = heapq.nsmallest(_LOAD_NEIGHBOURS, rates)
    return statistics.median(rate for _gap, rate in nearest) * run.moving_s


def daily_trimp(
    runs: Sequence[Run], hr_max: float, hr_rest: float, sex: Sex | None = None
) -> list[tuple[date, float]]:
    """Total TRIMP per calendar day, estimating runs recorded without HR."""
    scores = [(run, run_trimp(run, hr_max, hr_rest, sex)) for run in runs]
    scored = [(run, score) for run, score in scores if score is not None]
    totals: dict[date, float] = {}
    for run, measured in scores:
        score = measured if measured is not None else _estimated_trimp(run, scored)
        if score is not None:
            totals[run.start.date()] = totals.get(run.start.date(), 0.0) + score
    return sorted(totals.items())


def fill_daily(
    daily: Sequence[tuple[date, float]], through: date | None = None
) -> list[tuple[date, float]]:
    """Every calendar day of a sparse series (0 on rest days), on to ``through``."""
    if not daily:
        return []
    lookup = dict(daily)
    day, last = daily[0][0], daily[-1][0]
    if through is not None:
        last = max(last, through)
    filled: list[tuple[date, float]] = []
    while day <= last:
        filled.append((day, lookup.get(day, 0.0)))
        day += timedelta(days=1)
    return filled


@dataclass(frozen=True)
class PmcPoint:
    day: date
    fitness: float  # CTL
    fatigue: float  # ATL
    form: float  # TSB = yesterday's (CTL - ATL)

    @property
    def next_form(self) -> float:
        """The form the next run starts from, once this day's load is in."""
        return self.fitness - self.fatigue


def performance_management(
    daily: Sequence[tuple[date, float]], through: date | None = None
) -> list[PmcPoint]:
    """Fitness/Fatigue/Form via exponentially weighted TRIMP (the PMC).

    Ends on the last loaded day unless ``through`` is later. Pass the last day known
    to be complete: rest days since the last run lower fatigue, so the last run's
    own point is not how the athlete stands now.
    """
    ctl = atl = 0.0
    points: list[PmcPoint] = []
    for day, load in fill_daily(daily, through):
        form = ctl - atl  # form reflects balance *before* today's load
        ctl += (load - ctl) / CTL_DAYS
        atl += (load - atl) / _ATL_DAYS
        points.append(PmcPoint(day=day, fitness=ctl, fatigue=atl, form=form))
    return points


def acwr_series(
    daily: Sequence[tuple[date, float]], through: date | None = None
) -> list[tuple[date, float]]:
    """Acute:chronic workload ratio (7-day vs 28-day mean daily TRIMP).

    Emitted only once the chronic window holds an established training base; the
    sparse ramp-up from rest divides by a near-zero chronic load and produces
    meaningless 3-4x spikes, so those days are omitted rather than clamped.
    """
    filled = fill_daily(daily, through)
    loads = [load for _, load in filled]
    series: list[tuple[date, float]] = []
    for i, (day, _load) in enumerate(filled):
        if i + 1 < _ACWR_CHRONIC_DAYS:
            continue
        window = loads[i - _ACWR_CHRONIC_DAYS + 1 : i + 1]
        if sum(1 for load in window if load > 0) < _ACWR_MIN_ACTIVE_DAYS:
            continue
        acute = sum(loads[i - _ACWR_ACUTE_DAYS + 1 : i + 1]) / _ACWR_ACUTE_DAYS
        chronic = sum(window) / _ACWR_CHRONIC_DAYS
        if chronic > 0:
            series.append((day, round(acute / chronic, 2)))
    return series


# --- Efficiency factor ------------------------------------------------------


def _whole_run_ef(run: Run) -> float | None:
    if run.avg_hr and run.moving_s and run.distance_m and run.avg_hr > 0:
        return run.distance_m / (run.moving_s / 60) / run.avg_hr
    return None


def efficiency_factor(runs: Sequence[Run]) -> list[tuple[date, float]]:
    """Speed-per-heartbeat (m/min per bpm x100) per run; rising = fitter."""
    points: list[tuple[date, float]] = []
    for run in runs:
        ef = _whole_run_ef(run)
        if ef is not None:
            points.append((run.start.date(), round(ef, 3)))
    return points


# A lap is steady running when its pace is within 8% of the run's median lap
# pace, so a faster progression finish (e.g. at marathon pace), a warm-up or a
# walking cool-down falls outside the run's steady stretch.
_STEADY_PACE_RATIO = 1.08
# Shorter laps are transitions whose pace is noise (as for progress's rep
# detection): they neither join nor break a steady stretch.
_MIN_STEADY_LAP_M = 200.0


@dataclass(frozen=True)
class _PacedLap:
    position: int
    distance_m: float
    pace_s_per_km: float

    @property
    def seconds(self) -> float:
        # From pace rather than the lap's elapsed time, so pauses are left out.
        return self.distance_m * self.pace_s_per_km / 1000


def _paced_laps(laps: tuple[LapSplit, ...]) -> list[_PacedLap]:
    low, high = metrics.PLAUSIBLE_PACE_S_PER_KM
    return [
        _PacedLap(i, lap.distance_m, lap.pace_s_per_km)
        for i, lap in enumerate(laps)
        if lap.distance_m is not None
        and lap.distance_m >= _MIN_STEADY_LAP_M
        and lap.pace_s_per_km is not None
        and low <= lap.pace_s_per_km <= high
    ]


def _seconds(laps: Sequence[_PacedLap]) -> float:
    return sum(lap.seconds for lap in laps)


def _median_pace(laps: Sequence[_PacedLap]) -> float:
    # Weighted by time, so a long steady lap outweighs a short fast finish.
    ordered = sorted(laps, key=lambda lap: lap.pace_s_per_km)
    half = _seconds(ordered) / 2
    elapsed = itertools.accumulate(lap.seconds for lap in ordered)
    return next(
        lap.pace_s_per_km
        for lap, upto in zip(ordered, elapsed, strict=True)
        if upto >= half
    )


def steady_stretch(laps: tuple[LapSplit, ...]) -> range | None:
    """Positions of the laps holding a run's steady running; None if structured."""
    # plan.progress imports this module, so importing it at the top would cycle.
    from runlog.plan import progress

    paced = _paced_laps(laps)
    if not paced or progress.interval_summary(laps) is not None:
        return None
    median = _median_pace(paced)
    best: list[_PacedLap] = []
    current: list[_PacedLap] = []
    for lap in paced:
        steady = (
            median / _STEADY_PACE_RATIO
            <= lap.pace_s_per_km
            <= median * _STEADY_PACE_RATIO
        )
        current = [*current, lap] if steady else []
        if _seconds(current) > _seconds(best):
            best = current
    # A stretch holding under half the running (a tempo between a warm-up and a
    # cool-down) does not make the run steady.
    if 2 * _seconds(best) < _seconds(paced):
        return None
    return range(best[0].position, best[-1].position + 1)


def _metres_per_beat(laps: Sequence[LapSplit]) -> float | None:
    measured = [
        (lap.distance_m or 0.0, lap.avg_hr * lap.seconds / 60)
        for lap in laps
        if lap.avg_hr and lap.seconds
    ]
    beats = sum(lap_beats for _metres, lap_beats in measured)
    return sum(metres for metres, _beats in measured) / beats if beats else None


def measured_whole(laps: tuple[LapSplit, ...]) -> bool:
    """Whether a run has no lap structure, so its averages describe all of it."""
    # Laps without a plausible distance carry no pace, so like a run recorded
    # without laps they show no structure to measure apart.
    return len(laps) < 2 or not _paced_laps(laps)


def steady_ef(run: Run, laps: tuple[LapSplit, ...]) -> float | None:
    """Efficiency factor over the steady laps, or the whole run without paced laps."""
    whole = _whole_run_ef(run)
    if whole is None:
        return None
    if measured_whole(laps):
        return round(whole, 3)
    stretch = steady_stretch(laps)
    if stretch is None:
        return None
    paced = {lap.position for lap in _paced_laps(laps)}
    steady = _metres_per_beat([laps[i] for i in stretch if i in paced])
    overall = _metres_per_beat(laps)
    if steady is None or overall is None:
        return None
    # Lap times can include stops that the run's moving time leaves out, so the
    # laps only scale the run's own efficiency by how its steady laps compare.
    return round(whole * steady / overall, 3)


def steady_efficiency_factor(
    conn: sqlite3.Connection, runs: Sequence[Run]
) -> list[tuple[date, float]]:
    """Per-run efficiency factor over steady running; structured sessions skipped."""
    points: list[tuple[date, float]] = []
    for run in runs:
        ef = steady_ef(run, _run_laps(conn, run.activity_id))
        if ef is not None:
            points.append((run.start.date(), ef))
    return points


def _run_laps(
    conn: sqlite3.Connection, activity_id: ActivityId
) -> tuple[LapSplit, ...]:
    # plan.progress imports this module, so importing it at the top would cycle.
    from runlog.plan import progress

    # The laps of the recording that carries the stream, so their times line up.
    source = int(queries.stream_bearing_id(conn, activity_id))
    return tuple(
        progress.LapSplit(
            index=int(row["lap_index"]),
            seconds=row["elapsed_s"],
            distance_m=row["distance_m"],
            pace_s_per_km=row["avg_pace_s_per_km"],
            avg_hr=row["avg_hr"],
        )
        for row in conn.execute(
            """
            SELECT lap_index, elapsed_s, distance_m, avg_pace_s_per_km, avg_hr
            FROM laps WHERE activity_id = ? ORDER BY lap_index
            """,
            (source,),
        )
    )


# --- Stream-based analytics -------------------------------------------------


def _stream(
    conn: sqlite3.Connection, activity_id: ActivityId
) -> list[tuple[int, float, float | None, float | None]]:
    """(offset_s, distance_m, hr, velocity_mps) for a run, ordered by position."""
    source = int(queries.stream_bearing_id(conn, activity_id))
    return [
        (int(row["offset_s"]), float(row["distance_m"]), row["hr"], row["velocity_mps"])
        for row in conn.execute(
            """
            SELECT offset_s, distance_m, hr, velocity_mps FROM stream_points
            WHERE activity_id = ? AND distance_m IS NOT NULL
            ORDER BY seq
            """,
            (source,),
        )
    ]


# A per-point step faster than this (m/s, ~2:05/km) is a GPS jump, not running:
# no recreational distance run sustains it for even a second.
_MAX_STEP_SPEED_MPS = 8.0
# Jumps may supply at most this share of an effort. Over 5 km that is 25 m, inside
# a watch's normal error, so one position fix near the finish does not cost a whole
# race. Over 1 km it is 5 m, less than any jump, so none can fake a short record.
_MAX_JUMP_SHARE = 0.005
# A distance run on its own can end a little short: 10 km on a belt may log 9,994 m.
# With at most this share missing it still counts, at the pace it was run.
_MAX_SHORT_SHARE = 0.005
# Anything slower than this share of an effort's speed is the walk into or out of it.
_WALKING_SHARE = 0.5


def _jumped_distance(points: Sequence[tuple[int, float]]) -> list[float]:
    """Metres gained in GPS jumps, cumulative up to each point."""
    jumped = [0.0]
    for (t0, d0), (t1, d1) in itertools.pairwise(points):
        is_jump = t1 > t0 and (d1 - d0) / (t1 - t0) > _MAX_STEP_SPEED_MPS
        jumped.append(jumped[-1] + (d1 - d0 if is_jump else 0.0))
    return jumped


def _fastest_stretch(
    points: Sequence[tuple[int, float]], target_m: float
) -> tuple[int, int] | None:
    """First and last index of the fastest stretch that covers ``target_m``.

    ``points`` are (offset_s, cumulative_distance_m) ordered by time. Every step
    outside a GPS jump is a plausible running speed, so no fixed pace floor is
    applied (a real 200 m sprint is faster than any whole-run floor).
    """
    jumped = _jumped_distance(points)
    best: tuple[int, int] | None = None
    best_s = math.inf
    start = 0
    for end, (offset, covered) in enumerate(points):
        while covered - points[start][1] >= target_m:
            elapsed = offset - points[start][0]
            trusted = jumped[end] - jumped[start] <= _MAX_JUMP_SHARE * target_m
            if trusted and 0 < elapsed < best_s:
                best, best_s = (start, end), elapsed
            start += 1
    return best


def effort_stretch(
    points: Sequence[tuple[int, float]], distance_m: float
) -> tuple[int, int] | None:
    """Where a run's fastest effort over a distance starts and ends.

    One recorded a few metres short still counts, without the walk around it.
    """
    shortest_m = (1 - _MAX_SHORT_SHARE) * distance_m
    stretch = _fastest_stretch(points, distance_m)
    if stretch is None:
        return _fastest_stretch(points, shortest_m)
    return _without_walk(points, stretch, shortest_m)


def _without_walk(
    points: Sequence[tuple[int, float]], stretch: tuple[int, int], shortest_m: float
) -> tuple[int, int]:
    """The stretch without the walk at either end, as long as enough is left."""
    start, end = stretch
    (start_s, start_m), (end_s, end_m) = points[start], points[end]
    walking_mps = _WALKING_SHARE * (end_m - start_m) / (end_s - start_s)

    def is_walked(step: int) -> bool:
        (from_s, from_m), (to_s, to_m) = points[step], points[step + 1]
        return to_m - from_m <= walking_mps * (to_s - from_s)

    while is_walked(start) and points[end][1] - points[start + 1][1] >= shortest_m:
        start += 1
    while is_walked(end - 1) and points[end - 1][1] - points[start][1] >= shortest_m:
        end -= 1
    return start, end


def _seconds_for(
    distance_m: float, points: Sequence[tuple[int, float]], stretch: tuple[int, int]
) -> float:
    """What the distance itself took, as a stretch rarely ends right at it."""
    (start_s, start_m), (end_s, end_m) = (points[at] for at in stretch)
    return (end_s - start_s) * distance_m / (end_m - start_m)


def best_effort_seconds(
    points: Sequence[tuple[int, float]], target_m: float
) -> float | None:
    """Fastest time to cover ``target_m`` anywhere in a run."""
    stretch = effort_stretch(points, target_m)
    return _seconds_for(target_m, points, stretch) if stretch else None


@dataclass(frozen=True)
class EffortRecord:
    """Fastest *continuous* effort at a distance (from GPS streams)."""

    label: str
    distance_m: float
    seconds: float
    when: date
    avg_hr: float | None = None  # inside the effort, not over the whole run

    @property
    def pace_s_per_km(self) -> float:
        return self.seconds / (self.distance_m / 1000)


def best_effort_records(
    conn: sqlite3.Connection,
    runs: Sequence[Run],
    distances: Sequence[tuple[str, float]] = _EFFORT_DISTANCES,
) -> list[EffortRecord]:
    """All-time fastest continuous effort at each distance, with its date.

    Unlike a whole-run average bucketed by total distance (which conflates run
    length with effort), this pulls the fastest continuous segment at each
    distance out of the per-point streams — so a hard 1k inside a long run
    still counts, and shorter distances are correctly faster.
    """
    best: dict[str, EffortRecord] = {}
    for run in sorted(runs, key=lambda r: r.start):
        stream = _stream(conn, run.activity_id)
        points = [(o, d) for o, d, _hr, _v in stream]
        for label, target in distances:
            stretch = effort_stretch(points, target)
            if stretch is None:
                continue
            seconds = _seconds_for(target, points, stretch)
            if label in best and seconds >= best[label].seconds:
                continue
            start, end = stretch
            beats = [
                bpm
                for _o, _d, hr, _v in stream[start : end + 1]
                if (bpm := quality.plausible_hr(hr)) is not None
            ]
            best[label] = EffortRecord(
                label,
                target,
                seconds,
                run.start.date(),
                avg_hr=statistics.fmean(beats) if beats else None,
            )
    return [best[label] for label, _target in distances if label in best]


@dataclass(frozen=True)
class BestEffortProgression:
    label: str
    distance_m: float
    # (date, all-time-best seconds as of that date)
    progression: list[tuple[date, float]]


def best_effort_progressions(
    conn: sqlite3.Connection, runs: Sequence[Run]
) -> list[BestEffortProgression]:
    """All-time-best 1k/5k/10k over time, from per-point distance/time streams."""
    results: list[BestEffortProgression] = []
    for label, target in _EFFORT_DISTANCES:
        best_so_far: float | None = None
        curve: list[tuple[date, float]] = []
        for run in sorted(runs, key=lambda r: r.start):
            stream = [(o, d) for o, d, _hr, _v in _stream(conn, run.activity_id)]
            effort = best_effort_seconds(stream, target)
            if effort is None:
                continue
            if best_so_far is None or effort < best_so_far:
                best_so_far = effort
            curve.append((run.start.date(), best_so_far))
        if curve:
            results.append(
                BestEffortProgression(label=label, distance_m=target, progression=curve)
            )
    return results


def run_effort_series(
    conn: sqlite3.Connection,
    runs: Sequence[Run],
    target_m: float,
    since: date | None = None,
) -> list[tuple[date, float]]:
    """Per-run best effort at ``target_m`` (one point per qualifying run).

    Unlike :func:`best_effort_progressions`, this is NOT the monotone all-time
    staircase: it reports each run's own fastest ``target_m``, so a slower run
    yields a larger value. That makes the series usable for regression (a
    fitness *trend*, not a censored record).
    """
    points: list[tuple[date, float]] = []
    for run in sorted(runs, key=lambda r: r.start):
        day = run.start.date()
        if since is not None and day < since:
            continue
        stream = [(o, d) for o, d, _hr, _v in _stream(conn, run.activity_id)]
        effort = best_effort_seconds(stream, target_m)
        if effort is not None:
            points.append((day, effort))
    return points


def _steady_window(
    laps: tuple[LapSplit, ...], min_distance_m: float
) -> tuple[float, float] | None:
    if measured_whole(laps):
        return 0.0, math.inf
    stretch = steady_stretch(laps)
    if stretch is None:
        return None
    steady_m = sum(
        lap.distance_m for lap in _paced_laps(laps) if lap.position in stretch
    )
    if steady_m < min_distance_m:
        return None
    # Elapsed lap times, not running times, line up with the stream's offsets.
    start = sum(lap.seconds or 0 for lap in laps[: stretch.start])
    steady_s = sum(lap.seconds or 0 for lap in laps[stretch.start : stretch.stop])
    return start, start + steady_s


def run_decoupling(
    stream: Sequence[StreamSample],
    laps: tuple[LapSplit, ...],
    min_distance_m: float,
) -> float | None:
    """Decoupling % over a run's steady stretch of at least ``min_distance_m``."""
    window = _steady_window(laps, min_distance_m)
    if window is None:
        return None
    start, end = window
    usable = [
        (s.hr, s.velocity_mps)
        for s in stream
        if start <= s.offset_s < end and s.hr and s.velocity_mps
    ]
    if len(usable) < 4:
        return None
    mid = len(usable) // 2
    ef_first = _mean_ef(usable[:mid])
    if not ef_first:
        return None
    return round((ef_first - _mean_ef(usable[mid:])) / ef_first * 100, 1)


def aerobic_decoupling(
    conn: sqlite3.Connection,
    runs: Sequence[Run],
    min_distance_km: float = 8.0,
    top_n: int = 20,
) -> list[tuple[date, float]]:
    """Cardiac drift %: how much speed-per-HR fades over a run's steady stretch.

    Positive means efficiency dropped in the stretch's second half (HR drifted up
    for the same pace) — the classic aerobic-decoupling signal on longer runs.
    Interval sessions and runs without ``min_distance_km`` of steady running are
    skipped, and a faster finish (e.g. at marathon pace) is left out: a planned
    pace change is not drift.
    """
    candidates = sorted(
        (r for r in runs if r.distance_km and r.distance_km >= min_distance_km),
        key=lambda r: r.start,
    )[-top_n:]
    series: list[tuple[date, float]] = []
    for run in candidates:
        drift = run_decoupling(
            streams.full_stream(conn, run.activity_id),
            _run_laps(conn, run.activity_id),
            min_distance_km * 1000,
        )
        if drift is not None:
            series.append((run.start.date(), drift))
    return series


def _mean_ef(samples: Sequence[tuple[float, float]]) -> float:
    """Mean speed-per-HR (velocity / HR) over (hr, velocity) samples."""
    ratios = [v / hr for hr, v in samples if hr > 0]
    return sum(ratios) / len(ratios) if ratios else 0.0
