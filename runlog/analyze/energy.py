"""Energy expenditure: resting (BMR), active, and total daily (TDEE).

Base expenditure is not measured by Apple Health today, so BMR is estimated
with the Mifflin-St Jeor equation from the stored ``body_mass`` series plus the
athlete's demographics; a measured ``basal_energy`` reading is preferred when
present. Apple's ``active_energy`` already excludes resting energy, so the daily
total is additive: ``TDEE = BMR + active``.

Pure and read-only. Mirrors :mod:`runlog.analyze.lifestyle` (daily series,
trailing means, training/rest contrast) and reuses its helpers.
"""

from __future__ import annotations

import bisect
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from runlog.analyze import lifestyle, metrics, stats

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from datetime import date

    from runlog.analyze.metrics import Run
    from runlog.config import Athlete, Sex


@dataclass(frozen=True)
class EnergyDay:
    """One day's expenditure breakdown, in kcal."""

    day: date
    bmr: float
    active: float
    tdee: float
    weight_kg: float | None


@dataclass(frozen=True)
class EnergySummary:
    bmr: float  # representative basal rate (median of complete days)
    active_30d: float | None
    tdee_30d: float | None
    weight_latest: float | None
    active_trend: stats.TrendTest | None
    tdee_trend: stats.TrendTest | None
    weight_trend: stats.TrendTest | None
    tdee_contrast: lifestyle.DayContrast | None  # training days vs rest days
    method: str  # "mifflin" | "measured-basal"


# Adult basal metabolic rate (kcal/day) never leaves this band; a representative
# value outside it signals bad weight or a sensor unit error, not metabolism.
_PLAUSIBLE_BMR = (800.0, 3500.0)

# A run's gross energy cost (kcal per kg per km) sits near 1.0. A value outside
# this band is a provider estimating calories without heart rate -- a flat,
# inflated cost that is a device artefact, not the athlete's running economy.
_PLAUSIBLE_COST_PER_KG = (0.6, 1.2)


def mifflin_bmr(sex: Sex, weight_kg: float, height_cm: float, age_years: int) -> float:
    """Resting metabolic rate (kcal/day) via Mifflin-St Jeor."""
    base = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age_years
    return base + (5.0 if sex == "male" else -161.0)


def weight_on(body_mass_daily: Sequence[tuple[date, float]], day: date) -> float | None:
    """Most recent body mass on or before ``day`` (carry-forward), else None.

    ``body_mass_daily`` must be ascending by date (as produced by
    :func:`runlog.analyze.metrics.daily_means`).
    """
    days = [d for d, _ in body_mass_daily]
    idx = bisect.bisect_right(days, day)
    return body_mass_daily[idx - 1][1] if idx > 0 else None


def energy_series(
    conn: sqlite3.Connection, athlete: Athlete | None, since: date | None = None
) -> list[EnergyDay]:
    """Per-day BMR/active/TDEE breakdown, one entry per day with active energy.

    Days without an estimable BMR (no measured basal and no known body mass) are
    skipped. Returns ``[]`` when no athlete demographics are configured.
    """
    if athlete is None:
        return []
    active = metrics.daily_means(metrics.metric_series(conn, "active_energy", since))
    if not active:
        return []
    # Weight changes slowly; carry forward the latest reading regardless of the
    # window start, so a stale-but-known weight still grounds the estimate.
    body = metrics.daily_means(metrics.metric_series(conn, "body_mass"))
    basal = dict(
        metrics.daily_means(metrics.metric_series(conn, "basal_energy", since))
    )
    days: list[EnergyDay] = []
    for day, active_kcal in active:
        weight = weight_on(body, day)
        measured = basal.get(day)
        if measured is not None:
            bmr = measured
        elif weight is not None:
            bmr = mifflin_bmr(
                athlete.sex, weight, athlete.height_cm, athlete.age_on(day)
            )
        else:
            continue
        low, high = _PLAUSIBLE_BMR
        if not low <= bmr <= high:
            # Keep impossible BMR/TDEE off the charts, not just out of the KPI.
            continue
        days.append(
            EnergyDay(
                day=day,
                bmr=round(bmr, 1),
                active=round(active_kcal, 1),
                tdee=round(bmr + active_kcal, 1),
                weight_kg=round(weight, 1) if weight is not None else None,
            )
        )
    return _complete_days(days)


def _complete_days(days: list[EnergyDay]) -> list[EnergyDay]:
    """Drop part-day readings whose basal energy is implausibly low.

    Apple accrues basal energy only while the watch is worn, so a short-wear day
    reports a fraction of the near-constant true BMR; left in, that day drags
    every energy figure down. Judged against the median basal, which part-day
    lows cannot move while they stay the minority.
    """
    if len(days) < 3:
        return days
    floor = 0.6 * statistics.median([d.bmr for d in days])
    return [d for d in days if d.bmr >= floor] or days


def dominant_calorie_source(runs: Sequence[Run]) -> str | None:
    """Source contributing the most calorie-bearing runs, or None.

    Each provider estimates calories with its own model (Strava reads ~24%
    higher per km than Apple on the same athlete), so a series mixing sources
    shows steps where the device changed, not where the athlete did. Pinning the
    energy-cost analysis to one source keeps the comparison like-for-like.
    """
    counts = Counter(
        run.source for run in runs if run.calories is not None and run.distance_m
    )
    return counts.most_common(1)[0][0] if counts else None


def energy_cost_series(
    runs: Sequence[Run],
    body_mass_daily: Sequence[tuple[date, float]] = (),
    source: str | None = None,
) -> list[tuple[date, float]]:
    """Per-run energy cost (kcal per km), optionally limited to one source.

    When a body mass is known for the run's day, drop costs outside a plausible
    running-economy band so a provider's pre-HR, inflated calorie estimate does
    not read as the athlete improving. Runs with no known weight are kept as-is.
    """
    low, high = _PLAUSIBLE_COST_PER_KG
    series: list[tuple[date, float]] = []
    for run in runs:
        if run.calories is None or not run.distance_m:
            continue
        if source is not None and run.source != source:
            continue
        day = run.start.date()
        cost = run.calories / (run.distance_m / 1000)
        weight = weight_on(body_mass_daily, day) if body_mass_daily else None
        if weight is not None and not low <= cost / weight <= high:
            continue
        series.append((day, round(cost, 1)))
    return series


def build_energy(
    conn: sqlite3.Connection,
    athlete: Athlete | None,
    training_days: frozenset[date],
    since: date | None = None,
    today: date | None = None,
) -> EnergySummary | None:
    """Assemble the expenditure summary, or None when it can't be estimated."""
    days = energy_series(conn, athlete, since=since)
    if not days:
        return None
    bmr = statistics.median([d.bmr for d in days])
    low, high = _PLAUSIBLE_BMR
    if not low <= bmr <= high:
        # A systematically wrong basal series (bad weight, a sensor unit error)
        # would make TDEE wrong too; omit energy rather than render the impossible.
        return None
    active_daily = [(d.day, d.active) for d in days]
    tdee_daily = [(d.day, d.tdee) for d in days]
    weight_daily = [(d.day, d.weight_kg) for d in days if d.weight_kg is not None]
    basal_present = bool(metrics.metric_series(conn, "basal_energy", since))
    return EnergySummary(
        bmr=bmr,
        active_30d=lifestyle.trailing_mean(active_daily, today=today),
        tdee_30d=lifestyle.trailing_mean(tdee_daily, today=today),
        weight_latest=weight_daily[-1][1] if weight_daily else None,
        active_trend=stats.trend_test(active_daily),
        tdee_trend=stats.trend_test(tdee_daily),
        weight_trend=stats.trend_test(weight_daily) if weight_daily else None,
        tdee_contrast=lifestyle.training_rest_contrast(tdee_daily, training_days),
        method="measured-basal" if basal_present else "mifflin",
    )
