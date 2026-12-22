"""Race-time modelling: individualized fatigue exponent, VDOT, and an ensemble.

Three complementary models predict a race time from the athlete's own best
efforts: Riegel's power law ``T2 = T1 * (D2/D1)^k`` (the generic k = 1.06 is fit
to world records and flatters amateurs, so k is also fit to the athlete's own
efforts), the Daniels-Gilbert VDOT model, and the critical-speed model. The
ensemble reports their median and spread as a prediction interval. Only efforts
run near the athlete's limit count (:func:`near_limit`): the fastest 10 km inside
easy training says nothing about a 10 km race.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
from scipy import optimize

from runlog.analyze import analytics

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from datetime import date

    from runlog.analyze.analytics import EffortRecord
    from runlog.analyze.cs import CsModel
    from runlog.analyze.metrics import Run

# Riegel's exponent fit to world records; the athlete's own value usually differs.
_GENERIC_EXPONENT = 1.06
# Human distance-runner VDOT never leaves this band; a value outside it is a
# degenerate effort/model, not fitness, so it is dropped rather than shown.
_PLAUSIBLE_VDOT = (20.0, 90.0)
# Running paces (s/km) that bracket every plausible VDOT at every race distance.
_PACE_BRACKET = (100.0, 1200.0)
# The VDOT curve was drawn for races of about 3.5 minutes and up; a sprint scores
# far too high on it.
_MIN_VDOT_SECONDS = 210.0
# Share of the best effort's VDOT another effort must reach to count as a limit.
# Below it, the time says how a run was run rather than what the athlete can do.
_NEAR_LIMIT = 0.95
# How far around a run to look for something better. Looking back only one training
# block lets fitness improve without disqualifying the tests it improved on.
_TEST_LOOKBACK = timedelta(days=120)
_TEST_LOOKAHEAD = timedelta(days=28)
# Over less than a doubling of distance, a couple of percent between two efforts
# swings the fitted exponent across its whole realistic range.
_MIN_EXPONENT_SPAN = 2.0


def _daniels_gilbert(distance_m: float, seconds: float) -> float:
    minutes = seconds / 60
    velocity = distance_m / minutes  # m/min
    vo2 = -4.60 + 0.182258 * velocity + 0.000104 * velocity**2
    pct_max = (
        0.8
        + 0.1894393 * math.exp(-0.012778 * minutes)
        + 0.2989558 * math.exp(-0.1932605 * minutes)
    )
    return vo2 / pct_max


def vdot(distance_m: float, seconds: float) -> float | None:
    """Daniels-Gilbert VDOT (VO2max-equivalent) from a race distance and time."""
    if distance_m <= 0 or seconds <= 0:
        return None
    value = _daniels_gilbert(distance_m, seconds)
    low, high = _PLAUSIBLE_VDOT
    return value if low <= value <= high else None


def equivalent_seconds(vdot_value: float, distance_m: float) -> float:
    """Race time over ``distance_m`` that is worth ``vdot_value``."""
    fast, slow = (pace * distance_m / 1000 for pace in _PACE_BRACKET)
    return float(
        optimize.brentq(
            lambda s: _daniels_gilbert(distance_m, s) - vdot_value, fast, slow
        )
    )


def near_limit(efforts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The efforts that show what the athlete can do, shortest first.

    An effort qualifies when it is worth about as much as the best one and no
    longer effort is worth more. That drops a 10 km from an easy run as well as
    the 3 km split of an evenly paced 5 km, neither of which was run to its limit.
    """
    scored = [
        (distance_m, seconds, value)
        for distance_m, seconds in sorted(efforts, reverse=True)
        if seconds >= _MIN_VDOT_SECONDS
        and (value := vdot(distance_m, seconds)) is not None
    ]
    best = max((value for _d, _s, value in scored), default=0.0)
    limits: list[tuple[float, float]] = []
    best_longer = 0.0
    for distance_m, seconds, value in scored:
        if value >= _NEAR_LIMIT * best and value > best_longer:
            limits.append((distance_m, seconds))
        best_longer = max(best_longer, value)
    return limits[::-1]


def fatigue_exponent(efforts: Sequence[tuple[float, float]]) -> float | None:
    """Riegel endurance exponent k: the slope of log(time) vs log(distance).

    None when the efforts lie too close in distance to tell endurance from form.
    """
    points = [(d, t) for d, t in efforts if d > 0 and t > 0]
    distances = [d for d, _ in points]
    if not distances or max(distances) < _MIN_EXPONENT_SPAN * min(distances):
        return None
    log_d = np.log([d for d, _ in points])
    log_t = np.log([t for _, t in points])
    return float(np.polyfit(log_d, log_t, 1)[0])


@dataclass(frozen=True)
class RacePrediction:
    distance_m: float
    seconds: float  # ensemble median
    low_s: float
    high_s: float
    methods: dict[str, float]
    anchor: tuple[float, float]  # (distance_m, seconds) of the effort scaled from


def _riegel(ref_d: float, ref_t: float, target_d: float, exponent: float) -> float:
    return float(ref_t * (target_d / ref_d) ** exponent)


def predict(
    efforts: Sequence[tuple[float, float]],
    distance_m: float,
    cs_model: CsModel | None = None,
) -> RacePrediction | None:
    """Ensemble race-time prediction (median of the models, min/max as interval)."""
    limits = near_limit(efforts)
    if not limits:
        return None
    # Anchor on the effort nearest the target in log-distance (least extrapolation).
    ref_d, ref_t = min(limits, key=lambda p: abs(math.log(p[0]) - math.log(distance_m)))
    methods: dict[str, float] = {
        "vdot": equivalent_seconds(_daniels_gilbert(ref_d, ref_t), distance_m),
        "riegel_generic": _riegel(ref_d, ref_t, distance_m, _GENERIC_EXPONENT),
    }
    exponent = fatigue_exponent(limits)
    if exponent is not None:
        methods["riegel_individual"] = _riegel(ref_d, ref_t, distance_m, exponent)
    if cs_model is not None and cs_model.covers(distance_m):
        cs_time = cs_model.predict_seconds(distance_m)
        if cs_time is not None:
            methods["critical_speed"] = cs_time
    values = sorted(methods.values())
    return RacePrediction(
        distance_m=distance_m,
        seconds=statistics.median(values),
        low_s=values[0],
        high_s=values[-1],
        methods=methods,
        anchor=(ref_d, ref_t),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class RaceTest:
    """A run that showed what the athlete could do at the time."""

    effort: EffortRecord  # the run's best effort, by what it was worth
    vdot: float


def select_tests(bests: Sequence[RaceTest]) -> list[RaceTest]:
    """The runs that nothing in the block before or the weeks after clearly beat."""
    return [
        run
        for run in bests
        if run.vdot
        >= _NEAR_LIMIT
        * max(
            other.vdot
            for other in bests
            if -_TEST_LOOKBACK <= other.effort.when - run.effort.when <= _TEST_LOOKAHEAD
        )
    ]


def race_tests(conn: sqlite3.Connection, runs: Sequence[Run]) -> list[RaceTest]:
    """Races and time trials, recognised by what each run's best effort was worth."""
    bests: list[RaceTest] = []
    for run in sorted(runs, key=lambda r: r.start):
        scored = [
            RaceTest(effort=effort, vdot=value)
            for effort in analytics.best_effort_records(conn, [run])
            if effort.seconds >= _MIN_VDOT_SECONDS
            and (value := vdot(effort.distance_m, effort.seconds)) is not None
        ]
        if scored:
            bests.append(max(scored, key=lambda test: test.vdot))
    return select_tests(bests)


def vdot_series(
    cs_series: Sequence[tuple[date, CsModel]],
) -> list[tuple[date, float]]:
    """VDOT over time, from each window's critical-speed model's predicted 5 km."""
    series: list[tuple[date, float]] = []
    for day, model in cs_series:
        predicted_5k = model.predict_seconds(5000)
        if predicted_5k is None:
            continue
        value = vdot(5000, predicted_5k)
        if value is not None:
            series.append((day, round(value, 1)))
    return series
