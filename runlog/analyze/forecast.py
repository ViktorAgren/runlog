"""What the athlete's recent running is worth at the goal race, if raced today.

Scales the best efforts of the last 13 weeks to the race distance with the
:func:`runlog.analyze.race.predict` ensemble. It deliberately does not extrapolate
to race day: weekly bests inside training mostly follow which workouts were
scheduled, so a trend through them is not a fitness trend.

Pure and read-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

from runlog.analyze import analytics, race

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from datetime import date

    from runlog.analyze.analytics import EffortRecord
    from runlog.analyze.metrics import Run
    from runlog.domain import RaceGoal

_WINDOW_DAYS = 91  # ~13 weeks: older efforts describe an athlete who has moved on


@dataclass(frozen=True, slots=True, kw_only=True)
class RaceForecast:
    goal: RaceGoal
    predicted_s: float  # median of the models
    low_s: float  # fastest and slowest model
    high_s: float
    basis: EffortRecord  # the effort the prediction is scaled from

    @property
    def spread(self) -> str | None:
        """Fastest to slowest model; None once the distance itself has been run."""
        low, high = format_race_time(self.low_s), format_race_time(self.high_s)
        return None if low == high else f"{low}-{high}"


def format_race_time(seconds: float) -> str:
    """Race time as ``M:SS`` (or ``H:MM:SS`` for an hour or more)."""
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def recent_efforts(
    conn: sqlite3.Connection, runs: Sequence[Run], today: date
) -> list[EffortRecord]:
    """Best efforts recent enough to describe the athlete's current fitness."""
    since = today - timedelta(days=_WINDOW_DAYS)
    return analytics.best_effort_records(
        conn, [run for run in runs if run.start.date() >= since]
    )


def race_forecast(
    conn: sqlite3.Connection, runs: Sequence[Run], goal: RaceGoal, today: date
) -> RaceForecast | None:
    """The goal race run today; None when no recent effort is long enough."""
    efforts = recent_efforts(conn, runs, today)
    prediction = race.predict(
        [(e.distance_m, e.seconds) for e in efforts], goal.distance_m
    )
    if prediction is None:
        return None
    return RaceForecast(
        goal=goal,
        predicted_s=prediction.seconds,
        low_s=prediction.low_s,
        high_s=prediction.high_s,
        basis=next(
            e for e in efforts if (e.distance_m, e.seconds) == prediction.anchor
        ),
    )


def describe(forecast: RaceForecast, today: date) -> str:
    """One line: the race, what it would take today, and the goal."""
    goal, basis = forecast.goal, forecast.basis
    source = (
        f"from {basis.label} {format_race_time(basis.seconds)} "
        f"on {basis.when.day} {basis.when:%b}"
    )
    detail = f"{forecast.spread}, {source}" if forecast.spread else source
    line = (
        f"{goal.distance_m / 1000:.0f} km on {goal.day} "
        f"({(goal.day - today).days} d): "
        f"{format_race_time(forecast.predicted_s)} if raced today ({detail})"
    )
    if goal.target_s is None:
        return line
    return f"{line} · goal {format_race_time(goal.target_s)}"
