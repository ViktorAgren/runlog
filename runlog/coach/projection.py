"""Run the plan's load forward to race day.

Every planned session gets the load per minute that the athlete's own recent sessions
of its kind had, and the model that tracks past training carries on from there. That
shows where the plan leads before it is run: fitness and form on race morning, and any
week that asks for more than the body is used to.

Load is not speed: this can't say what time the race will take.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Literal, get_args

from runlog.analyze import analytics
from runlog.plan import progress
from runlog.plan.profile import CHARACTER_DAYS
from runlog.plan.schedule import monday_of

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterable, Sequence
    from datetime import date

    from runlog.analyze.analytics import PmcPoint
    from runlog.analyze.metrics import Run
    from runlog.plan.schedule import PlanSchedule

Kind = Literal["easy", "long", "reps"]

RATIO_LIMIT = 1.3  # of the last week's load to the last four weeks'
_LONG_MINUTES = 90
_EXTRA = 0.10
_TAPER = timedelta(days=21)  # no load is added this close to the race
_DAY = timedelta(days=1)
_WEEK = timedelta(weeks=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingDay:
    """One day's running, done or planned."""

    day: date
    kind: Kind
    minutes: float
    load: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ProjectedWeek:
    monday: date
    minutes: float
    load: float
    fitness: float  # after its last day
    form: float
    peak_ratio: float | None  # highest load ratio on any of its days
    outlined: bool  # the plan gives its hours, not its sessions

    @property
    def sunday(self) -> date:
        return self.monday + timedelta(days=6)


@dataclass(frozen=True, slots=True, kw_only=True)
class MoreLoad:
    """What a tenth more load over a stretch of the plan would change."""

    after_test: date | None  # the test to wait for first
    first: date
    last: date
    fitness: float  # on race morning
    peak_ratio: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Projection:
    race_day: date
    done: tuple[TrainingDay, ...]
    planned: tuple[TrainingDay, ...]
    past: tuple[PmcPoint, ...]
    ahead: tuple[PmcPoint, ...]  # from the first day without data to the race's eve
    weeks: tuple[ProjectedWeek, ...]
    more: MoreLoad | None  # None once the taper leaves no room for it

    @property
    def race_morning(self) -> PmcPoint:
        return self.ahead[-1]


@dataclass(frozen=True, slots=True, kw_only=True)
class RatioPeak:
    """The highest load ratio on the way to the race."""

    ratio: float
    monday: date  # of the week it falls in


@dataclass(frozen=True, slots=True, kw_only=True)
class Outlook:
    """Where the plan leads with a change made to it."""

    ahead: tuple[PmcPoint, ...]  # the days of the projection it changes
    peak: RatioPeak | None


def _kind(minutes: float, has_reps: bool) -> Kind:
    if has_reps:
        return "reps"
    return "long" if minutes >= _LONG_MINUTES else "easy"


def _load_per_minute(past: Sequence[TrainingDay], through: date) -> dict[Kind, float]:
    """Typical cost of a minute; a kind not run lately takes the overall figure."""
    since = through - timedelta(days=CHARACTER_DAYS)
    recent = [(d.kind, d.load / d.minutes) for d in past if d.day > since]
    if not recent:
        return {}
    overall = statistics.median(rate for _kind, rate in recent)
    return {
        kind: statistics.median([r for k, r in recent if k == kind] or [overall])
        for kind in get_args(Kind)
    }


def _dated_days(
    schedule: PlanSchedule, rates: dict[Kind, float]
) -> list[TrainingDay] | None:
    """The plan's sessions as training days; None when one doesn't say its length."""
    days: list[TrainingDay] = []
    for session in schedule.sessions:
        if session.is_rest or session.is_race:
            continue
        if session.minutes is None:
            return None
        is_test = session.test_distance_m is not None
        kind = _kind(session.minutes, session.rep_set is not None or is_test)
        days.append(
            TrainingDay(
                day=session.day,
                kind=kind,
                minutes=session.minutes,
                load=session.minutes * rates[kind],
            )
        )
    return days


def _outlined_days(
    schedule: PlanSchedule, dated: Sequence[TrainingDay]
) -> list[TrainingDay]:
    """Weeks known only by their hours, in the shape of the longest dated week."""
    weeks: dict[date, list[TrainingDay]] = defaultdict(list)
    for day in dated:
        weeks[monday_of(day.day)].append(day)
    monday, shape = max(weeks.items(), key=lambda week: sum(d.minutes for d in week[1]))
    length = sum(d.minutes for d in shape)
    return [
        replace(
            day,
            day=day.day + (week.monday - monday),
            minutes=day.minutes * week.minutes / length,
            load=day.load * week.minutes / length,
        )
        for week in schedule.outline
        for day in shape
    ]


def _planned_days(
    schedule: PlanSchedule, rates: dict[Kind, float], first: date, race_day: date
) -> list[TrainingDay] | None:
    """Training from ``first`` to the race; None when the plan leaves a week blank."""
    known = {monday_of(s.day) for s in schedule.sessions}
    known |= {week.monday for week in schedule.outline}
    span = (monday_of(race_day) - monday_of(first)).days // 7
    if any(monday_of(first) + n * _WEEK not in known for n in range(span + 1)):
        return None
    dated = _dated_days(schedule, rates)
    if not dated:
        return None
    return [
        day
        for day in (*dated, *_outlined_days(schedule, dated))
        if first <= day.day < race_day
    ]


def _carry_forward(
    days: Iterable[TrainingDay], eve: date
) -> tuple[list[PmcPoint], dict[date, float]]:
    """Fitness and the load ratio on every day up to the race's eve."""
    daily = sorted((day.day, day.load) for day in days)
    return (
        analytics.performance_management(daily, eve),
        dict(analytics.acwr_series(daily, eve)),
    )


def _with_more_load(
    days: Iterable[TrainingDay], extra: float, first: date, last: date
) -> list[TrainingDay]:
    return [
        replace(day, load=day.load * (1 + extra)) if first <= day.day <= last else day
        for day in days
    ]


def _more_load(
    schedule: PlanSchedule,
    done: Sequence[TrainingDay],
    ahead: Sequence[TrainingDay],
    race_day: date,
) -> MoreLoad | None:
    """A tenth more, from the Monday after the next test until the taper."""
    start = ahead[0].day
    tests = [
        s.day
        for s in schedule.sessions
        if s.test_distance_m is not None and start <= s.day < race_day
    ]
    after_test = min(tests, default=None)
    first, last = monday_of(after_test or start) + _WEEK, race_day - _TAPER
    if first > last:
        return None
    heavier = _with_more_load(ahead, _EXTRA, first, last)
    points, by_day = _carry_forward([*done, *heavier], race_day - _DAY)
    ratios = [ratio for day, ratio in by_day.items() if day >= first]
    if not ratios:
        return None
    return MoreLoad(
        after_test=after_test,
        first=first,
        last=last,
        fitness=points[-1].fitness,
        peak_ratio=max(ratios),
    )


def project(
    schedule: PlanSchedule, past: Sequence[TrainingDay], through: date
) -> Projection | None:
    """The plan carried from the last day with data to the race's eve.

    None when the plan has no race ahead, or doesn't say how long its training is.
    """
    race = schedule.race
    done = [day for day in past if day.day <= through]
    rates = _load_per_minute(done, through)
    if race is None or not rates or race.day <= through + _DAY:
        return None
    ahead = _planned_days(schedule, rates, through + _DAY, race.day)
    if not ahead:
        return None
    days, eve = [*done, *ahead], race.day - _DAY
    points, ratios = _carry_forward(days, eve)
    outlined = {week.monday for week in schedule.outline}
    monday, weeks = monday_of(through + _DAY), []
    while monday <= eve:
        inside = [p for p in points if monday <= p.day < monday + _WEEK]
        training = [d for d in days if monday <= d.day < monday + _WEEK]
        weeks.append(
            ProjectedWeek(
                monday=monday,
                minutes=sum(d.minutes for d in training),
                load=sum(d.load for d in training),
                fitness=inside[-1].fitness,
                form=inside[-1].next_form,
                peak_ratio=max(
                    (ratios[p.day] for p in inside if p.day in ratios), default=None
                ),
                outlined=monday in outlined,
            )
        )
        monday += _WEEK
    return Projection(
        race_day=race.day,
        done=tuple(done),
        planned=tuple(ahead),
        past=tuple(p for p in points if p.day <= through),
        ahead=tuple(p for p in points if p.day > through),
        weeks=tuple(weeks),
        more=_more_load(schedule, done, ahead, race.day),
    )


def what_if(projection: Projection, extra: float, lost_week: date | None) -> Outlook:
    """The plan with a share of load added, and no running in the week of a Monday.

    Load is only added, or taken away, where ``projection.more`` has room for it.
    """
    days = projection.planned
    if (more := projection.more) is not None:
        days = tuple(_with_more_load(days, extra, more.first, more.last))
    kept = [day for day in days if monday_of(day.day) != lost_week]
    eve = projection.race_morning.day
    points, ratios = _carry_forward([*projection.done, *kept], eve)
    start = projection.ahead[0].day
    peaks = [
        RatioPeak(ratio=ratio, monday=monday_of(day))
        for day, ratio in ratios.items()
        if day >= monday_of(start)
    ]
    return Outlook(
        ahead=tuple(point for point in points if point.day >= start),
        peak=max(peaks, key=lambda peak: peak.ratio, default=None),
    )


def session_loads(schedule: PlanSchedule, projection: Projection) -> dict[date, float]:
    """What each session of the plan adds, going by recent ones of its kind."""
    rates = _load_per_minute(projection.done, projection.past[-1].day)
    return {day.day: day.load for day in _dated_days(schedule, rates) or ()}


def _fitness_sentence(projection: Projection) -> str:
    now, race = projection.past[-1].fitness, projection.race_morning
    peak = max(projection.weeks, key=lambda week: week.fitness)
    form = f"with form (TSB) {race.next_form:+.0f}"
    if round(peak.fitness) <= round(now):
        return (
            f"Fitness (CTL) eases from {now:.0f} to {race.fitness:.0f} on race "
            f"morning, {form}."
        )
    return (
        f"The plan takes fitness (CTL) from {now:.0f} to {peak.fitness:.0f} by "
        f"{peak.sunday:%-d %b} and leaves {race.fitness:.0f} on race morning, {form}."
    )


def _ratio_sentence(projection: Projection) -> str | None:
    ratios = [(w.peak_ratio, w.monday) for w in projection.weeks if w.peak_ratio]
    if not ratios:
        return None
    ratio, monday = max(ratios, key=lambda week: week[0])
    if ratio > RATIO_LIMIT:
        return (
            f"ACWR reaches {ratio:.2f} in the week of {monday:%-d %b}, over the "
            f"{RATIO_LIMIT} limit: shorten that week."
        )
    return (
        f"ACWR peaks at {ratio:.2f} in the week of {monday:%-d %b}, under the "
        f"{RATIO_LIMIT} limit."
    )


def _more_sentence(more: MoreLoad) -> str:
    if more.peak_ratio > RATIO_LIMIT:
        return (
            f"There is no room for more load: {_EXTRA:.0%} more would take ACWR to "
            f"{more.peak_ratio:.2f}."
        )
    wait = (
        f"after the test on {more.after_test:%-d %b}, and " if more.after_test else ""
    )
    return (
        f"{_EXTRA:.0%} more load from {more.first:%-d %b} to {more.last:%-d %b} would "
        f"leave {more.fitness:.0f}, with ACWR at most {more.peak_ratio:.2f}. Decide "
        f"that {wait}only if nothing hurts."
    )


def describe(projection: Projection) -> list[str]:
    """Where the plan leads, whether any week is too much, and if there is room."""
    more = _more_sentence(projection.more) if projection.more else None
    lines = (_fitness_sentence(projection), _ratio_sentence(projection), more)
    return [line for line in lines if line is not None]


def training_days(
    conn: sqlite3.Connection, runs: Sequence[Run], daily: Sequence[tuple[date, float]]
) -> list[TrainingDay]:
    """What was run on each day that carries load."""
    by_day: dict[date, list[Run]] = defaultdict(list)
    for run in runs:
        by_day[run.start.date()].append(run)
    days: list[TrainingDay] = []
    for day, load in daily:
        minutes = sum(run.moving_s or 0 for run in by_day[day]) / 60
        has_reps = any(
            progress.work_reps(progress.lap_splits(conn, run, []))
            for run in by_day[day]
        )
        days.append(
            TrainingDay(
                day=day, kind=_kind(minutes, has_reps), minutes=minutes, load=load
            )
        )
    return days
