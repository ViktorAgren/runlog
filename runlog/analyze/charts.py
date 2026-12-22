"""Matplotlib chart rendering for the analysis report.

Each function consumes the plain dataclasses produced by :mod:`runlog.analyze`
and writes one publication-quality PNG, returning its path. The shared look and
annotation primitives live in :mod:`runlog.analyze.style`; this module only
composes them per chart. matplotlib is loosely typed, so the plotting calls use
``Any`` axes — all real computation lives upstream in the metric modules.
"""

from __future__ import annotations

import math
import statistics
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MultipleLocator,
    NullLocator,
)

from runlog.analyze import stats, style
from runlog.analyze.analytics import linear_trend
from runlog.analyze.style import (
    ACCENT,
    BAD,
    FORM,
    GOOD,
    INK,
    MUTED,
    PRIMARY,
    SUBTLE,
    WARN,
    ZONE_COLORS,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import date, datetime
    from pathlib import Path

    from runlog.analyze.activities_view import ActivityRow
    from runlog.analyze.analytics import (
        BestEffortProgression,
        EffortRecord,
        PmcPoint,
        Trend,
    )
    from runlog.analyze.anomaly import AnomalyReport
    from runlog.analyze.cs import CsModel
    from runlog.analyze.energy import EnergyDay
    from runlog.analyze.lifestyle import WeekdayProfile
    from runlog.analyze.metrics import (
        Heatmap,
        HrPoint,
        HrZone,
        PacePoint,
        RacePrediction,
        WeeklyLoad,
        WeeklySportHours,
        WeeklyVolume,
    )
    from runlog.analyze.physiology import IntensityDistribution
    from runlog.analyze.readiness import ReadinessDay
    from runlog.analyze.records import RecordEvent
    from runlog.analyze.response import MarkerResponse
    from runlog.analyze.stats import TrendTest
    from runlog.coach.projection import Projection
    from runlog.coach.road import Road
    from runlog.coach.same_speed import SameSpeed

# Y-axis rows (bottom to top) for the anomaly timeline, with display labels.
_ANOMALY_ROWS = (
    ("efficiency_factor", "Efficiency"),
    ("hr_recovery_1min", "HR recovery"),
    ("sleep_hours", "Sleep"),
    ("spo2", "SpO2"),
    ("hrv_sdnn", "HRV"),
    ("resting_hr", "Resting HR"),
)

_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTHS = ("J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D")
_ROLLING_WINDOW = 5
# Break rolling-median lines across stretches with no runs, instead of drawing
# a flat segment that implies data where there is none.
_MAX_LINE_GAP_DAYS = 30


def _format_pace(seconds: float, _pos: Any = None) -> str:
    """Render a pace in seconds/km as ``M:SS``."""
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}:{secs:02d}"


def _format_clock(seconds: float) -> str:
    """Render a duration as ``H:MM:SS`` (or ``M:SS`` under an hour)."""
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _pace_axis(ax: Any) -> None:
    """Format a pace axis as M:SS and invert it so faster is up."""
    ax.yaxis.set_major_formatter(FuncFormatter(_format_pace))
    ax.invert_yaxis()


def _rolling_median(values: Sequence[float]) -> list[float]:
    return [
        statistics.median(values[max(0, i - _ROLLING_WINDOW + 1) : i + 1])
        for i in range(len(values))
    ]


def _gap_broken(
    days: Sequence[Any], values: Sequence[float], max_gap_days: int = _MAX_LINE_GAP_DAYS
) -> tuple[list[Any], list[float]]:
    """(x, y) with a NaN inserted wherever consecutive points span a long gap.

    matplotlib breaks a line at NaN, so a rolling median or weekly line drawn
    over irregular dates stops bridging months without data with a flat,
    misleading segment. All real points are kept.
    """
    xs: list[Any] = []
    ys: list[float] = []
    for i, (day, value) in enumerate(zip(days, values, strict=True)):
        gap = day - days[i - 1] if i else None
        if gap is not None and getattr(gap, "days", 0) > max_gap_days:
            xs.append(day)
            ys.append(math.nan)
        xs.append(day)
        ys.append(value)
    return xs, ys


def _rolling_mean(values: Sequence[float], window: int) -> list[float]:
    return [
        statistics.fmean(values[max(0, i - window + 1) : i + 1])
        for i in range(len(values))
    ]


def _count_note(n: int, unit: str = "runs") -> str:
    return f"n = {n} {unit}"


# --- Volume & consistency ---------------------------------------------------


def weekly_volume_chart(weekly: Sequence[WeeklyVolume], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Weekly volume",
        "Weekly kilometres with a 4-week rolling mean",
        "Week",
        "Distance (km)",
    )
    weeks = [w.week_start for w in weekly]
    ax.bar(weeks, [w.distance_km for w in weekly], width=6, color=PRIMARY, alpha=0.55)
    if weekly:
        ax.plot(
            weeks,
            [w.rolling_km for w in weekly],
            color=ACCENT,
            linewidth=2.2,
            label="4-week rolling mean",
        )
        latest = weekly[-1]
        style.latest_callout(
            ax, latest.week_start, latest.distance_km, f"{latest.distance_km:.0f} km"
        )
        ax.legend()
        style.footnote(fig, _count_note(sum(w.run_count for w in weekly)))
    style.date_axis(ax)
    return style.save(fig, out_dir, "weekly_volume.svg")


def monthly_by_year_chart(by_year: dict[int, list[float]], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Monthly distance by year",
        "Kilometres per calendar month, grouped by year",
        "Month",
        "Distance (km)",
    )
    years = sorted(by_year)
    width = 0.8 / max(len(years), 1)
    for i, year in enumerate(years):
        offset = (i - (len(years) - 1) / 2) * width
        ax.bar(
            [m + offset for m in range(1, 13)],
            by_year[year],
            width=width,
            label=str(year),
        )
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(_MONTHS)
    if years:
        ax.legend(title="Year")
    return style.save(fig, out_dir, "monthly_by_year.svg")


def distance_histogram(distances: Sequence[float], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Run distance distribution",
        "How far a typical run goes",
        "Distance (km)",
        "Runs",
    )
    if distances:
        ax.hist(list(distances), bins=20, color=PRIMARY, alpha=0.75)
        median = statistics.median(distances)
        ax.axvline(median, color=ACCENT, lw=2, label=f"median {median:.1f} km")
        ax.legend()
        style.footnote(fig, _count_note(len(distances)))
    return style.save(fig, out_dir, "distance_histogram.svg")


def training_heatmap_chart(heatmap: Heatmap, out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Training heatmap", "Distance by weekday over the weeks", "Week", "Weekday"
    )
    if heatmap.week_starts:
        mesh = ax.pcolormesh(heatmap.matrix, cmap="YlGnBu", rasterized=True)
        fig.colorbar(mesh, ax=ax, label="Distance (km)")
    ax.set_yticks([i + 0.5 for i in range(7)])
    ax.set_yticklabels(_WEEKDAYS)
    ax.invert_yaxis()
    ax.grid(visible=False)
    return style.save(fig, out_dir, "training_heatmap.svg")


def runs_per_week_chart(weekly: Sequence[WeeklyVolume], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Runs per week", "Session count per week (consistency)", "Week", "Runs"
    )
    ax.bar(
        [w.week_start for w in weekly],
        [w.run_count for w in weekly],
        width=6,
        color=PRIMARY,
        alpha=0.75,
    )
    style.date_axis(ax)
    return style.save(fig, out_dir, "runs_per_week.svg")


def cumulative_ytd_chart(
    by_year: dict[int, list[tuple[int, float]]], out_dir: Path
) -> Path:
    fig, ax = style.figure(
        "Cumulative distance (year to date)",
        "Kilometres accumulated through each year",
        "Day of year",
        "Distance (km)",
    )
    for year in sorted(by_year):
        curve = by_year[year]
        (line,) = ax.plot(
            [day for day, _ in curve],
            [km for _, km in curve],
            linewidth=2,
            label=str(year),
        )
        if curve:
            style.latest_callout(
                ax, curve[-1][0], curve[-1][1], f"{curve[-1][1]:.0f}", line.get_color()
            )
    if by_year:
        ax.legend(title="Year")
    return style.save(fig, out_dir, "cumulative_distance.svg")


# --- Pace -------------------------------------------------------------------


def _pace_scatter(
    ax: Any, days: Sequence[Any], paces: Sequence[float], label: str = "Runs"
) -> None:
    ax.scatter(days, paces, s=16, color=MUTED, alpha=0.6, label=label, rasterized=True)
    ax.plot(
        *_gap_broken(days, _rolling_median(paces)),
        color=PRIMARY,
        linewidth=2.2,
        label="Rolling median",
    )


def pace_over_time_chart(points: Sequence[PacePoint], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Pace over time",
        "Average pace per run with a rolling median (lower is faster)",
        "Date",
        "Pace (min/km)",
    )
    ordered = sorted(points, key=lambda p: p.start)
    if ordered:
        starts = [p.start for p in ordered]
        paces = [p.pace_s_per_km for p in ordered]
        _pace_scatter(ax, starts, paces)
        ax.legend()
        style.footnote(fig, _count_note(len(ordered)))
    _pace_axis(ax)
    style.date_axis(ax)
    return style.save(fig, out_dir, "pace_over_time.svg")


def grade_adjusted_pace_chart(points: Sequence[PacePoint], out_dir: Path) -> Path:
    """Grade-adjusted pace over time (flattens hilly runs for a fair trend)."""
    fig, ax = style.figure(
        "Grade-adjusted pace over time",
        "Pace normalized for elevation (Strava GAP) — a fairer fitness signal",
        "Date",
        "Pace (min/km)",
    )
    ordered = sorted(points, key=lambda p: p.start)
    if ordered:
        _pace_scatter(
            ax, [p.start for p in ordered], [p.pace_s_per_km for p in ordered]
        )
        ax.legend()
    _pace_axis(ax)
    style.date_axis(ax)
    return style.save(fig, out_dir, "grade_adjusted_pace.svg")


def best_effort_pace_chart(efforts: Sequence[EffortRecord], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Fastest pace by distance",
        "Fastest continuous effort at each distance, from the GPS streams",
        "Distance",
        "Pace (min/km)",
    )
    values = [e.pace_s_per_km for e in efforts]
    bars = ax.bar([e.label for e in efforts], values, color=PRIMARY, alpha=0.8)
    for effort, bar in zip(efforts, bars, strict=False):
        centre = bar.get_x() + bar.get_width() / 2
        ax.annotate(
            _format_pace(effort.pace_s_per_km),
            xy=(centre, effort.pace_s_per_km),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=SUBTLE,
        )
        # Exact date the effort was set, inside the bar near its base (x in
        # data, y in axes fraction so it sits just above the x-axis).
        ax.text(
            centre,
            0.03,
            effort.when.isoformat(),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="white",
        )
    # Format as M:SS but do NOT invert: on an inverted axis the bars hang from
    # the top and the fastest distance reads as the longest bar.
    ax.yaxis.set_major_formatter(FuncFormatter(_format_pace))
    if values:
        ax.set_ylim(min(values) * 0.85, max(values) * 1.08)
    return style.save(fig, out_dir, "best_effort_pace.svg")


def _note(ax: Any, day: date, value: float, text: str, offset: tuple[int, int]) -> None:
    """A quiet label beside a mark, ``offset`` points right of and above it."""
    ax.annotate(
        text,
        xy=(day, value),
        xytext=offset,
        textcoords="offset points",
        ha="left" if offset[0] else "center",
        va="center",
        fontsize=11,
        color=SUBTLE,
    )


def road_chart(road: Road, out_dir: Path) -> Path:
    """Every test as a time over the goal distance, and the line to the goal."""
    line = road.line
    fig, ax = style.figure(ylabel=f"Worth over {line.distance_m / 1000:g} km")
    start = line.start.effort.when
    length = (line.race_day - start).days
    days = [start + timedelta(days=n) for n in (*range(0, length, 7), length)]
    ax.plot(
        days,
        [line.seconds(day, line.distance_m) for day in days],
        color=SUBTLE,
        lw=1.5,
        ls=(0, (6, 4)),
        zorder=2,
    )
    for past in road.past:
        worth, when = line.worth_s(past.test), past.test.effort.when
        ax.scatter([when], [worth], s=90, color=PRIMARY, edgecolor="white", lw=2)
        offset = (0, -14)
        if past.needed_s is not None:
            # On the side of the test that the line, rising to the right, is not on.
            ahead = past.test.effort.seconds <= past.needed_s
            offset = (0, 14) if ahead else (10, -8)
        _note(ax, when, worth, past.test.effort.label, offset)
    ax.scatter([line.race_day], [line.target_s], s=80, marker="D", color=INK, zorder=4)
    goal = f"goal {_format_pace(line.target_s)}"
    _note(ax, line.race_day, line.target_s, goal, (0, 16))
    if road.ahead:
        day = road.ahead[0].day
        goal_is_next = day == line.race_day
        if not goal_is_next:
            needed = line.seconds(day, line.distance_m)
            ax.scatter([day], [needed], s=50, color=SUBTLE, zorder=4)
            _note(ax, day, needed, f"needed {_format_pace(needed)}", (10, -8))
        # The goal race's own forecast, so a shorter test still reads on this axis.
        predicted = road.ahead[-1].forecast
        if predicted is not None:
            ax.errorbar(
                [day],
                [predicted.predicted_s],
                yerr=[
                    [predicted.predicted_s - predicted.low_s],
                    [predicted.high_s - predicted.predicted_s],
                ],
                fmt="o",
                ms=9,
                mfc="white",
                mec=PRIMARY,
                mew=2,
                ecolor=PRIMARY,
                zorder=4,
            )
            text = f"predicted {_format_pace(predicted.predicted_s)}"
            offset = (0, -16) if goal_is_next else (12, 0)
            _note(ax, day, predicted.predicted_s, text, offset)
    ax.margins(y=0.12)
    _pace_axis(ax)
    ax.yaxis.set_major_locator(MultipleLocator(120))
    style.date_axis(ax)
    return style.save(fig, out_dir, "road_to_goal.svg")


def plan_ahead_chart(projection: Projection, out_dir: Path) -> Path:
    """Fitness and form at the end of each week, run and planned, to race morning."""
    fig, axes = style.stacked(2)
    now, race = projection.past[-1], projection.race_morning
    sundays = [
        p
        for p in projection.past
        if p.day.weekday() == 6 and (now.day - p.day).days <= 84
    ]
    planned = [p for p in projection.ahead if p.day.weekday() == 6]
    # The race label goes on the side the line doesn't come from.
    panels: tuple[tuple[str, Callable[[PmcPoint], float], str, int], ...] = (
        ("Fitness (CTL)", lambda point: point.fitness, ".0f", -16),
        ("Form (TSB)", lambda point: point.next_form, "+.0f", 16),
    )
    for ax, (title, value, digits, side) in zip(axes, panels, strict=True):
        ax.set_title(title, loc="left", fontsize=12)
        for points, dashes in (
            ([*sundays, now], "solid"),
            ([now, *planned, race], (0, (4, 3))),
        ):
            ax.plot(
                [p.day for p in points],
                [value(p) for p in points],
                color=PRIMARY,
                lw=2,
                ls=dashes,
            )
        ax.scatter([now.day], [value(now)], s=64, color=PRIMARY, zorder=4)
        ax.scatter([race.day], [value(race)], s=70, marker="D", color=INK, zorder=4)
        ax.margins(y=0.3)
        _note(ax, now.day, value(now), f"now {value(now):{digits}}", (0, 16))
        _note(ax, race.day, value(race), f"race {value(race):{digits}}", (0, side))
    style.date_axis(axes[-1])
    return style.save(fig, out_dir, "plan_ahead.svg")


def same_speed_chart(groups: Sequence[SameSpeed], out_dir: Path) -> Path:
    """Heart rate at each belt speed, one panel per speed on the same scale."""
    fig, axes = style.stacked(len(groups), "Heart rate (bpm)")
    beats = [[reading.hr for reading in group.readings] for group in groups]
    span = max(max(hrs) - min(hrs) for hrs in beats) + 6
    for ax, group, hrs in zip(axes, groups, beats, strict=True):
        days = [reading.day for reading in group.readings]
        middle = (max(hrs) + min(hrs)) / 2
        ax.set_ylim(middle - span / 2, middle + span / 2)
        ax.scatter(days, hrs, s=64, color=PRIMARY, edgecolor="white", lw=2, zorder=4)
        fit = linear_trend(list(zip(days, hrs, strict=True)))
        if fit is not None and group.direction != "no clear change":
            ax.plot(days, [y for _day, y in fit.fitted], color=ACCENT, lw=2, zorder=3)
        where = "reps" if group.point == "reps" else "steady running"
        ax.set_title(f"{group.kmh:.1f} km/h, {where}", loc="left", fontsize=12)
        ax.set_title(group.direction, loc="right", fontsize=11, color=SUBTLE)
        _note(ax, days[-1], hrs[-1], f"{hrs[-1]:.0f}", (10, 0))
    style.date_axis(axes[-1])
    return style.save(fig, out_dir, "same_speed.svg")


def race_prediction_chart(predictions: Sequence[RacePrediction], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Predicted race times",
        "Ensemble projections (Riegel, fitted fatigue exponent, critical speed)",
        "Race",
        "Time (minutes)",
    )
    if predictions:
        bars = ax.bar(
            [p.label for p in predictions],
            [p.seconds / 60 for p in predictions],
            color=PRIMARY,
            alpha=0.8,
        )
        for prediction, bar in zip(predictions, bars, strict=False):
            ax.annotate(
                _format_clock(prediction.seconds),
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=SUBTLE,
            )
    return style.save(fig, out_dir, "race_predictions.svg")


# --- Heart rate & effort ----------------------------------------------------


def hr_over_time_chart(points: Sequence[HrPoint], out_dir: Path) -> Path:
    """Per-run average HR as a scatter with a rolling median.

    A scatter (not connected lines): consecutive runs mix easy and hard
    sessions, so lines between them read as noise, and lines across sparse
    months imply data that is not there.
    """
    fig, ax = style.figure(
        "Heart rate over time",
        "Average HR per run (dots) with a rolling median",
        "Date",
        "Heart rate (bpm)",
    )
    ordered = sorted(points, key=lambda p: p.start)
    if ordered:
        starts = [p.start for p in ordered]
        averages = [p.avg_hr for p in ordered]
        ax.scatter(
            starts,
            averages,
            s=14,
            color=MUTED,
            alpha=0.45,
            label="Per run",
            rasterized=True,
        )
        ax.plot(
            *_gap_broken(starts, _rolling_median(averages)),
            color=PRIMARY,
            lw=2.2,
            label="Rolling median",
        )
        ax.legend()
    style.date_axis(ax)
    return style.save(fig, out_dir, "hr_over_time.svg")


def hr_histogram(
    samples: Sequence[float], out_dir: Path, zones: Sequence[HrZone] = ()
) -> Path:
    fig, ax = style.figure(
        "Heart-rate distribution",
        "Time spent at each heart rate, with zone thresholds",
        "Heart rate (bpm)",
        "Samples (≈ seconds)",
    )
    if samples:
        ax.hist(list(samples), bins=30, color=PRIMARY, alpha=0.65)
    top = ax.get_ylim()[1]
    for zone in zones:
        ax.axvline(zone.low_bpm, color=SUBTLE, linestyle="--", linewidth=0.8)
        ax.text(zone.low_bpm, top, f" {zone.label}", color=SUBTLE, va="top", fontsize=8)
    return style.save(fig, out_dir, "hr_histogram.svg")


def hr_zones_chart(zones: Sequence[HrZone], hr_max: float, out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Time in heart-rate zones",
        f"Minutes per zone by heart-rate reserve (Karvonen); HRmax ≈ {hr_max:.0f} bpm",
        "Zone",
        "Time (minutes)",
    )
    bars = ax.bar(
        [f"{z.label}\n{z.bpm_range}" for z in zones],
        [z.minutes for z in zones],
        color=list(ZONE_COLORS[: len(zones)]),
    )
    style.bar_value_labels(ax, bars, "{:.0f}")
    return style.save(fig, out_dir, "hr_zones.svg")


def training_load_chart(load: Sequence[WeeklyLoad], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Weekly training load",
        "HR-weighted load (minutes × intensity) per week",
        "Week",
        "Load (a.u.)",
    )
    if load:
        weeks = [w.week_start for w in load]
        ax.plot(
            *_gap_broken(weeks, [w.load for w in load]),
            color=PRIMARY,
            linewidth=2.2,
            marker="o",
            markersize=3,
        )
    style.date_axis(ax)
    return style.save(fig, out_dir, "training_load.svg")


# --- Cadence, elevation, dynamics -------------------------------------------


def cadence_chart(points: Sequence[tuple[datetime, float]], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Cadence over time",
        "Average step rate per run with a rolling mean",
        "Date",
        "Cadence (steps/min)",
    )
    ordered = sorted(points, key=lambda p: p[0])
    if ordered:
        days = [d for d, _ in ordered]
        values = [v for _, v in ordered]
        ax.scatter(
            days, values, s=14, color=MUTED, alpha=0.5, label="Runs", rasterized=True
        )
        ax.plot(
            *_gap_broken(days, _rolling_mean(values, 10)),
            color=PRIMARY,
            linewidth=2.2,
            label="Rolling mean",
        )
        ax.legend()
    style.date_axis(ax)
    return style.save(fig, out_dir, "cadence.svg")


def elevation_by_month_chart(by_year: dict[int, list[float]], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Elevation gain by month",
        "Metres climbed per calendar month",
        "Month",
        "Elevation gain (m)",
    )
    years = sorted(by_year)
    width = 0.8 / max(len(years), 1)
    for i, year in enumerate(years):
        offset = (i - (len(years) - 1) / 2) * width
        ax.bar(
            [m + offset for m in range(1, 13)],
            by_year[year],
            width=width,
            label=str(year),
        )
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(_MONTHS)
    if years:
        ax.legend(title="Year")
    return style.save(fig, out_dir, "elevation_by_month.svg")


def marker_chart(
    daily: Sequence[tuple[date, float]],
    title: str,
    ylabel: str,
    filename: str,
    out_dir: Path,
    ramp_trim_days: int = stats.RAMP_TRIM_DAYS,
) -> Path:
    """Faint daily values with an OLS trend line, ±1σ ribbon, and a current call-out.

    The trend is fit over the series minus its leading onboarding ramp, so the
    warm-up start is not read as a lasting slope; the scatter still shows every day.
    """
    fig, ax = style.figure(title, "Daily values with a linear trend", "Date", ylabel)
    if daily:
        days = [d for d, _ in daily]
        values = [v for _, v in daily]
        ax.scatter(
            days, values, s=14, color=MUTED, alpha=0.4, label="Daily", rasterized=True
        )
        style.trend_annotation(ax, stats.drop_leading_days(list(daily), ramp_trim_days))
        style.latest_callout(ax, days[-1], values[-1], style.sig_value(values[-1]))
        ax.legend(loc="lower left")
    style.date_axis(ax)
    return style.save(fig, out_dir, filename)


def energy_breakdown_chart(days: Sequence[EnergyDay], out_dir: Path) -> Path:
    """Daily expenditure split into resting (BMR) and active energy."""
    fig, ax = style.figure(
        "Daily energy expenditure",
        "Resting (BMR) plus active energy = total daily expenditure",
        "Date",
        "kcal",
    )
    if days:
        xs = [d.day for d in days]
        bmr = [d.bmr for d in days]
        tdee = [d.tdee for d in days]
        ax.fill_between(xs, 0, bmr, color=PRIMARY, alpha=0.5, label="Resting (BMR)")
        ax.fill_between(xs, bmr, tdee, color=ACCENT, alpha=0.5, label="Active")
        ax.plot(xs, tdee, color=SUBTLE, lw=1.1, label="Total (TDEE)")
        style.latest_callout(ax, xs[-1], tdee[-1], style.sig_value(tdee[-1]))
        ax.legend(loc="upper left")
    style.date_axis(ax)
    return style.save(fig, out_dir, "energy_breakdown.svg")


def sport_hours_chart(weekly: Sequence[WeeklySportHours], out_dir: Path) -> Path:
    """Weekly training hours stacked by sport (the all-sport view)."""
    fig, ax = style.figure(
        "Weekly training hours by sport",
        "All recorded workouts — running, strength, walking, cycling, rowing",
        "Week",
        "Hours",
    )
    totals: dict[str, float] = {}
    for week in weekly:
        for label, hours in week.hours_by_sport.items():
            totals[label] = totals.get(label, 0.0) + hours
    labels = sorted(totals, key=lambda lbl: totals[lbl], reverse=True)
    weeks = [w.week_start for w in weekly]
    bottoms = [0.0] * len(weekly)
    for i, label in enumerate(labels):
        heights = [w.hours_by_sport.get(label, 0.0) for w in weekly]
        ax.bar(
            weeks,
            heights,
            width=6,
            bottom=bottoms,
            color=style.PALETTE[i % len(style.PALETTE)],
            label=label,
        )
        bottoms = [b + h for b, h in zip(bottoms, heights, strict=True)]
    if labels:
        ax.legend(title="Sport")
    style.date_axis(ax)
    return style.save(fig, out_dir, "sport_hours.svg")


# --- High-level analytics ---------------------------------------------------


def pmc_chart(points: Sequence[PmcPoint], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Fitness · Fatigue · Form",
        "Performance-management chart: Fitness (CTL), Fatigue (ATL), Form (TSB)",
        "Date",
        "Training load (CTL / ATL)",
    )
    if points:
        days = [p.day for p in points]
        ax.plot(
            days,
            [p.fitness for p in points],
            color=PRIMARY,
            lw=2.2,
            label="Fitness (CTL)",
        )
        ax.plot(
            days,
            [p.fatigue for p in points],
            color=ACCENT,
            lw=0.9,
            alpha=0.6,
            label="Fatigue (ATL)",
        )
        forms = [p.form for p in points]
        ax2 = ax.twinx()
        ax2.grid(visible=False)
        ax2.fill_between(
            days, forms, 0, where=[f >= 0 for f in forms], color=GOOD, alpha=0.18
        )
        ax2.fill_between(
            days, forms, 0, where=[f < 0 for f in forms], color=BAD, alpha=0.14
        )
        ax2.plot(days, forms, color=FORM, lw=0.9, alpha=0.7, label="Form (TSB)")
        ax2.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax2.set_ylabel("Form (TSB)")
        style.latest_callout(
            ax, days[-1], points[-1].fitness, f"CTL {points[-1].fitness:.0f}"
        )
        style.latest_callout(
            ax2, days[-1], points[-1].form, f"TSB {points[-1].form:+.0f}", color=FORM
        )
        handles = ax.get_legend_handles_labels()
        extra = ax2.get_legend_handles_labels()
        ax.legend(handles[0] + extra[0], handles[1] + extra[1], loc="upper left")
    style.date_axis(ax)
    return style.save(fig, out_dir, "pmc_fitness_form.svg")


def acwr_chart(series: Sequence[tuple[date, float]], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Acute:chronic workload ratio",
        "Recent vs. chronic load — stay in the safe band",
        "Date",
        "ACWR",
    )
    style.reference_band(ax, 0.8, 1.3, "Sweet spot (0.8–1.3)", GOOD)
    ax.axhline(1.5, color=BAD, linestyle="--", lw=1.0, label="Injury risk (>1.5)")
    if series:
        ax.plot([d for d, _ in series], [v for _, v in series], color=PRIMARY, lw=1.8)
        style.latest_callout(ax, series[-1][0], series[-1][1], f"{series[-1][1]:.2f}")
    ax.legend()
    style.date_axis(ax)
    return style.save(fig, out_dir, "acwr.svg")


def efficiency_trend_chart(
    points: Sequence[tuple[date, float]],
    trend: Trend | None,
    out_dir: Path,
    test: TrendTest | None = None,
) -> Path:
    fig, ax = style.figure(
        "Aerobic efficiency factor",
        "Speed per heartbeat over time — rising means improving aerobic fitness",
        "Date",
        "EF (m/min per bpm)",
    )
    if points:
        ax.scatter(
            [d for d, _ in points], [v for _, v in points], s=16, color=MUTED, alpha=0.5
        )
    if trend is not None:
        ax.plot(
            [d for d, _ in trend.fitted],
            [v for _, v in trend.fitted],
            color=ACCENT,
            lw=2.2,
        )
        if test is not None:
            low, high = test.ci_30d
            label = (
                f"trend {test.per_30_days:+.3f}/month  [{low:+.3f}, {high:+.3f}]\n"
                f"{stats.format_p(test.p)}  n={test.n}"
            )
        else:
            label = f"trend {trend.per_30_days:+.3f}/month   r={trend.r:.2f}"
        ax.text(
            0.02,
            0.96,
            label,
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color=SUBTLE,
            bbox={
                "boxstyle": "round,pad=0.3",
                "fc": "white",
                "ec": MUTED,
                "alpha": 0.9,
            },
        )
    style.date_axis(ax)
    return style.save(fig, out_dir, "efficiency_factor.svg")


def decoupling_chart(series: Sequence[tuple[date, float]], out_dir: Path) -> Path:
    fig, ax = style.figure(
        "Aerobic decoupling on long runs",
        "Pace-to-HR drift second half vs first — under 5% is well-trained",
        "Date",
        "Decoupling (%)",
    )
    ax.axhline(5, color=WARN, linestyle="--", lw=1.0, label="5% (well-trained)")
    if series:
        colors = [GOOD if v <= 5 else BAD for _, v in series]
        ax.bar([d for d, _ in series], [v for _, v in series], width=4, color=colors)
    ax.legend()
    style.date_axis(ax)
    return style.save(fig, out_dir, "aerobic_decoupling.svg")


def best_effort_progression_chart(
    progressions: Sequence[BestEffortProgression], out_dir: Path
) -> Path:
    fig, ax = style.figure(
        "Best-effort pace progression",
        "All-time best pace at each distance, from the per-second streams",
        "Date",
        "Pace (min/km)",
    )
    for prog in progressions:
        km = prog.distance_m / 1000
        ax.step(
            [d for d, _ in prog.progression],
            [s / km for _, s in prog.progression],
            where="post",
            lw=2,
            label=prog.label,
        )
    if progressions:
        ax.legend(title="Distance")
    _pace_axis(ax)
    style.date_axis(ax)
    return style.save(fig, out_dir, "best_effort_progression.svg")


def intensity_distribution_chart(dist: IntensityDistribution, out_dir: Path) -> Path:
    """Stacked easy/moderate/hard share of training time (polarization view)."""
    ratio = dist.easy_to_hard
    verdict = (
        "polarized" if ratio >= 3 else "pyramidal" if ratio >= 1 else "threshold-heavy"
    )
    fig, ax = style.figure(
        "Training intensity distribution",
        f"Share of time by zone — easy:hard {ratio} ({verdict}); 80/20 is the goal",
        "Share of time (%)",
        "",
    )
    segments = (
        ("Easy (Z1–2)", dist.easy_pct, GOOD),
        ("Moderate (Z3)", dist.moderate_pct, WARN),
        ("Hard (Z4–5)", dist.hard_pct, BAD),
    )
    left = 0.0
    for label, value, color in segments:
        ax.barh(0, value, left=left, color=color, label=f"{label} · {value:.0f}%")
        if value >= 6:
            ax.text(
                left + value / 2,
                0,
                f"{value:.0f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=10,
            )
        left += value
    ax.set_yticks([])
    ax.set_ylim(-0.75, 0.75)
    ax.set_xlim(0, 100)
    ax.grid(visible=False)
    # Legend below the bar (above the title overlapped the heading).
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
    return style.save(fig, out_dir, "intensity_distribution.svg")


def anomaly_timeline_chart(report: AnomalyReport, out_dir: Path) -> Path:
    """One row per metric, a dot per flagged day; red-flag days shaded."""
    fig, ax = style.figure(
        "Anomaly timeline",
        "Readiness & performance flags vs. each metric's rolling baseline",
        "Date",
        "",
    )
    rows = {metric: i for i, (metric, _) in enumerate(_ANOMALY_ROWS)}
    ax.set_yticks(range(len(_ANOMALY_ROWS)))
    ax.set_yticklabels([label for _, label in _ANOMALY_ROWS])
    ax.set_ylim(-0.5, len(_ANOMALY_ROWS) - 0.5)
    ax.grid(axis="y", visible=False)

    for flag in report.red_flag_days:
        ax.axvline(flag.day, color=BAD, linestyle="--", lw=0.9, alpha=0.5)
    for anomaly in (*report.health, *report.performance):
        row = rows.get(anomaly.metric)
        if row is not None:
            ax.scatter(anomaly.day, row, s=44, color=BAD, alpha=0.75, zorder=3)
    style.date_axis(ax)
    return style.save(fig, out_dir, "anomaly_timeline.svg")


# Record lanes bottom-to-top with display labels.
_RECORD_ROWS = (
    ("biggest_week", "Biggest week"),
    ("longest_run", "Longest run"),
    ("10k", "10k"),
    ("5k", "5k"),
    ("1k", "1k"),
)


def records_chart(events: Sequence[RecordEvent], out_dir: Path) -> Path:
    """Timeline of personal records: all-time filled, yearly hollow."""
    fig, ax = style.figure(
        "Personal records",
        "Every all-time (filled) and yearly (hollow) best over time",
        "Date",
        "",
    )
    rows = {kind: i for i, (kind, _) in enumerate(_RECORD_ROWS)}
    ax.set_yticks(range(len(_RECORD_ROWS)))
    ax.set_yticklabels([label for _, label in _RECORD_ROWS])
    ax.set_ylim(-0.5, len(_RECORD_ROWS) - 0.5)
    ax.grid(axis="y", visible=False)
    for event in events:
        row = rows.get(event.kind)
        if row is None:
            continue
        all_time = event.scope == "all_time"
        ax.scatter(
            event.day,
            row,
            s=54 if all_time else 40,
            color=PRIMARY if all_time else "none",
            edgecolor=PRIMARY,
            linewidth=1.4,
            zorder=3,
        )
    for kind, _ in _RECORD_ROWS:
        latest = [e for e in events if e.kind == kind and e.scope == "all_time"]
        if latest:
            best = latest[-1]
            value = (
                best.label.split(" ", 1)[-1]
                if kind in ("1k", "5k", "10k")
                else f"{best.value:.1f} km"
            )
            ax.annotate(
                value,
                xy=(best.day, rows[kind]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
                color=SUBTLE,
            )
    style.date_axis(ax)
    return style.save(fig, out_dir, "records.svg")


def weekday_profile_chart(profile: WeekdayProfile, out_dir: Path) -> Path:
    """Mean daily steps (bars) and sleep (dots, right axis) by weekday."""
    fig, ax = style.figure(
        "Weekday rhythm",
        "Mean daily steps (bars, left) and sleep (dots, right) by weekday",
        "Weekday",
        "Steps",
    )
    xs = range(7)
    steps = [(i, v) for i, v in zip(xs, profile.steps, strict=True) if v is not None]
    bars = ax.bar(
        [i for i, _ in steps],
        [v for _, v in steps],
        color=PRIMARY,
        alpha=0.7,
        label="Steps",
    )
    style.bar_value_labels(ax, bars)
    ax2 = ax.twinx()
    ax2.grid(visible=False)
    sleep = [
        (i, v) for i, v in zip(xs, profile.sleep_hours, strict=True) if v is not None
    ]
    if sleep:
        ax2.plot(
            [i for i, _ in sleep],
            [v for _, v in sleep],
            color=ACCENT,
            marker="o",
            lw=1.6,
            label="Sleep",
        )
        ax2.set_ylabel("Sleep (h)")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(_WEEKDAYS)
    return style.save(fig, out_dir, "weekday_profile.svg")


# Display labels for the dose-response chart / summary, keyed by metric type.
_RESPONSE_LABELS = {
    "hrv_sdnn": "HRV",
    "resting_hr": "Resting HR",
    "sleep_hours": "Sleep",
    "hr_recovery_1min": "HR recovery",
}


def load_response_chart(responses: Sequence[MarkerResponse], out_dir: Path) -> Path:
    """Mean next-day marker deviation after rest / moderate / hard days."""
    fig, ax = style.figure(
        "Load and next-day recovery",
        "Mean next-day deviation (robust sigma vs own baseline) after rest / "
        "moderate / hard training days",
        "",
        "Next-day deviation (sigma)",
    )
    bucket_colors = {"rest": GOOD, "moderate": WARN, "hard": BAD}
    width = 0.25
    for offset, (label, color) in enumerate(bucket_colors.items()):
        xs, ys = [], []
        for i, resp in enumerate(responses):
            stat = next(b for b in resp.buckets if b.label == label)
            if stat.mean_z is not None:
                xs.append(i + (offset - 1) * width)
                ys.append(stat.mean_z)
        bars = ax.bar(xs, ys, width=width, color=color, label=label.capitalize())
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:+.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3 if height >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if height >= 0 else "top",
                fontsize=8,
                color=SUBTLE,
            )
    ax.axhline(0, color=SUBTLE, lw=1)
    ax.set_xticks(range(len(responses)))
    ax.set_xticklabels([_RESPONSE_LABELS.get(r.metric, r.metric) for r in responses])
    if responses:
        ax.legend(ncol=3, loc="best")
        ns = [r.n_pairs for r in responses]
        style.footnote(
            fig, f"n = {min(ns)}-{max(ns)} paired days; load = all-sport TRIMP"
        )
    return style.save(fig, out_dir, "load_response.svg")


def critical_speed_chart(model: CsModel | None, out_dir: Path) -> Path:
    """Speed-duration curve: best efforts approaching the critical-speed line."""
    fig, ax = style.figure(
        "Critical speed",
        "Best efforts approach the sustainable-speed asymptote (v = CS + D'/t)",
        "Duration (s)",
        "Speed (m/s)",
    )
    if model is not None and model.points:
        durations = [p.seconds for p in model.points]
        ax.scatter(
            durations,
            [p.distance_m / p.seconds for p in model.points],
            s=52,
            color=PRIMARY,
            zorder=5,
            label="Best efforts",
        )
        t_max = max(durations)
        curve_t = [t_max * pct / 100 for pct in range(5, 101)]
        ax.plot(
            curve_t,
            [model.cs_mps + model.d_prime_m / t for t in curve_t],
            color=ACCENT,
            lw=2,
            label="Model",
        )
        ax.axhline(
            model.cs_mps,
            color=GOOD,
            linestyle="--",
            lw=1.2,
            label=f"CS {model.cs_mps:.2f} m/s",
        )
        if model.cs_ci is not None:
            ax.axhspan(*model.cs_ci, color=GOOD, alpha=0.1, lw=0)
        caption = f"CS {model.cs_mps:.2f} m/s   D' {model.d_prime_m:.0f} m"
        if not model.d_prime_trustworthy:
            caption += "  (D' soft: in-run segments)"
        ax.text(
            0.98,
            0.05,
            caption,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color=SUBTLE,
            bbox={
                "boxstyle": "round,pad=0.3",
                "fc": "white",
                "ec": MUTED,
                "alpha": 0.9,
            },
        )
        ax.legend(loc="upper right")
    return style.save(fig, out_dir, "critical_speed.svg")


def pace_hr_density_chart(pairs: Sequence[tuple[float, float]], out_dir: Path) -> Path:
    """2D density (hexbin) of heart rate against speed across every run's stream."""
    fig, ax = style.figure(
        "Heart rate vs speed",
        "Point density over every run's stream — the aerobic cost of pace",
        "Speed (km/h)",
        "Heart rate (bpm)",
    )
    if pairs:
        hexes = ax.hexbin(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            gridsize=42,
            cmap="YlGnBu",
            mincnt=1,
            linewidths=0.2,
            rasterized=True,
        )
        bar = fig.colorbar(hexes, ax=ax, pad=0.01)
        bar.set_label("samples", color=SUBTLE, fontsize=9)
        bar.ax.tick_params(labelsize=8, colors=SUBTLE)
    return style.save(fig, out_dir, "pace_hr_density.svg")


# Structured sessions whose pace should reflect the work reps, not the whole run
# (warm-up, cool-down and recovery jogs would otherwise slow and widen them).
_WORK_PACE_SESSIONS = frozenset({"Intervals", "VO2max", "Threshold", "Tempo"})


def _session_pace(row: ActivityRow) -> float:
    """Work-rep pace for a structured session, else the whole-run pace."""
    if row.session in _WORK_PACE_SESSIONS and row.work_pace_s:
        return row.work_pace_s
    return row.pace_s


def pace_by_session_chart(rows: Sequence[ActivityRow], out_dir: Path) -> Path:
    """Violin distribution of pace per run, by detected session type.

    Structured sessions use their work-rep pace; the rest use whole-run pace.
    """
    by_session: dict[str, list[float]] = {}
    for row in rows:
        pace = _session_pace(row)
        if pace and pace > 0:
            by_session.setdefault(row.session, []).append(pace)
    groups = sorted(
        ((s, paces) for s, paces in by_session.items() if len(paces) >= 3),
        key=lambda item: statistics.median(item[1]),
    )
    fig, ax = style.figure(
        "Pace by session type",
        "Distribution of average pace per run, by detected session",
        ylabel="Pace (min/km)",
    )
    if groups:
        parts = ax.violinplot(
            [paces for _, paces in groups], showmedians=True, widths=0.8
        )
        for body in parts["bodies"]:
            body.set_facecolor(PRIMARY)
            body.set_alpha(0.35)
            body.set_edgecolor(PRIMARY)
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            if key in parts:
                parts[key].set_color(SUBTLE)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([s for s, _ in groups], rotation=20, ha="right", fontsize=9)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _format_pace(v)))
        ax.invert_yaxis()  # faster paces at the top
    return style.save(fig, out_dir, "pace_by_session.svg")


def regression_trend_chart(
    points: Sequence[tuple[date, float]],
    title: str,
    subtitle: str,
    ylabel: str,
    name: str,
    out_dir: Path,
) -> Path:
    """Observed points with an OLS fit and 95% confidence + prediction bands."""
    fig, ax = style.figure(title, subtitle, ylabel=ylabel)
    if points:
        ax.scatter(
            [d for d, _ in points],
            [v for _, v in points],
            s=16,
            color=MUTED,
            alpha=0.6,
            label="Observed",
            rasterized=True,
        )
        style.regression_band(ax, points)
        style.date_axis(ax)
        ax.legend(loc="best")
    return style.save(fig, out_dir, name)


def correlation_heatmap_chart(
    labels: Sequence[str], matrix: Sequence[Sequence[float | None]], out_dir: Path
) -> Path:
    """Pearson correlation matrix of the daily signals, as a diverging heatmap."""
    fig, ax = style.figure(
        "Correlation matrix",
        "Pearson r between daily signals over their common dates",
    )
    if labels:
        data = np.array(
            [[np.nan if v is None else v for v in row] for row in matrix], dtype=float
        )
        image = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.grid(visible=False)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if value is not None:
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if abs(value) > 0.55 else INK,
                    )
        bar = fig.colorbar(image, ax=ax, pad=0.01)
        bar.set_label("r", color=SUBTLE, fontsize=9)
        bar.ax.tick_params(labelsize=8, colors=SUBTLE)
    return style.save(fig, out_dir, "correlation_matrix.svg")


def mean_maximal_curve_chart(
    curve: Sequence[tuple[int, float]], model: CsModel | None, out_dir: Path
) -> Path:
    """Mean-maximal speed over a log-duration grid, with the critical-speed line."""
    fig, ax = style.figure(
        "Mean-maximal speed curve",
        "Fastest average speed held for each duration; the asymptote is Critical Speed",
        "Duration (s, log scale)",
        "Speed (km/h)",
    )
    if curve:
        durations = [float(d) for d, _ in curve]
        ax.plot(
            durations,
            [speed * 3.6 for _, speed in curve],
            color=PRIMARY,
            lw=2,
            marker="o",
            ms=4,
            label="Best efforts",
        )
        ax.set_xscale("log")
        ticks = [120, 300, 600, 1200, 1800]  # 2, 5, 10, 20, 30 min
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t // 60} min" for t in ticks])
        ax.set_xlabel("Duration (log scale)")
        if model is not None:
            span = [
                durations[0] * (durations[-1] / durations[0]) ** (i / 100)
                for i in range(101)
            ]
            ax.plot(
                span,
                [(model.cs_mps + model.d_prime_m / t) * 3.6 for t in span],
                color=ACCENT,
                lw=1.8,
                linestyle="--",
                label="CS model",
            )
            ax.axhline(
                model.cs_mps * 3.6,
                color=GOOD,
                linestyle=":",
                lw=1.2,
                label=f"CS {model.cs_mps * 3.6:.1f} km/h",
            )
        ax.legend(loc="upper right")
    return style.save(fig, out_dir, "mean_maximal_curve.svg")


def lactate_threshold_chart(
    series: Sequence[tuple[date, float, float]], out_dir: Path
) -> Path:
    """Estimated LT1/LT2 threshold pace (km/h) over time from critical speed."""
    fig, ax = style.figure(
        "Lactate thresholds over time",
        "Estimated aerobic (LT1) and lactate (LT2) threshold speed from the "
        "critical-speed model — a rising line is improving threshold pace",
        "Date",
        "Speed (km/h)",
    )
    if series:
        days = [day for day, _, _ in series]
        lt1 = [a for _, a, _ in series]
        lt2 = [b for _, _, b in series]
        ax.plot(days, lt2, color=PRIMARY, lw=2.2, label="LT2 (lactate threshold)")
        ax.plot(days, lt1, color=WARN, lw=1.8, label="LT1 (aerobic threshold)")
        style.latest_callout(ax, days[-1], lt2[-1], f"LT2 {lt2[-1]:.1f} km/h")
        style.latest_callout(
            ax, days[-1], lt1[-1], f"LT1 {lt1[-1]:.1f} km/h", color=WARN
        )
        ax.legend(loc="lower right")
    style.date_axis(ax)
    return style.save(fig, out_dir, "lactate_thresholds.svg")


def readiness_chart(days: Sequence[ReadinessDay], out_dir: Path) -> Path:
    """Daily readiness score over time with the 40-60 normal band."""
    fig, ax = style.figure(
        "Daily readiness",
        "Composite recovery score from resting HR, HRV, sleep, and HR-recovery",
        "Date",
        "Readiness (0–100)",
    )
    style.reference_band(ax, 40, 60, "Normal (40–60)", GOOD)
    if days:
        xs = [d.day for d in days]
        ys = [d.score for d in days]
        ax.plot(xs, ys, color=MUTED, lw=0.7, alpha=0.55, label="Daily")
        ax.plot(xs, _rolling_median(ys), color=PRIMARY, lw=2.0, label="Rolling median")
        style.latest_callout(ax, xs[-1], ys[-1], f"{ys[-1]:.0f}")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left")
    style.date_axis(ax)
    return style.save(fig, out_dir, "readiness.svg")
