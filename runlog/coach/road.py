"""Is the athlete on track for the goal race?

Draws a straight line, in VDOT, from the last test before the plan began to the goal
time on race day, and holds every later test against it. A test's prediction uses only
the runs before it, so hindsight can't improve it. Between tests, heart rate at the
same belt speed shows which way fitness is moving.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

from runlog.analyze import forecast, race, streams
from runlog.analyze.forecast import format_race_time
from runlog.coach import same_speed
from runlog.domain import RaceGoal
from runlog.plan import progress

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from datetime import date

    from runlog.analyze.analytics import EffortRecord
    from runlog.analyze.forecast import RaceForecast
    from runlog.analyze.metrics import Run
    from runlog.analyze.race import RaceTest
    from runlog.coach.same_speed import Reading, SameSpeed
    from runlog.plan.schedule import PlanSchedule

Standing = Literal["NOT TESTED YET", "ON TRACK", "BEHIND"]

# A test this close to the planned day is the planned one, moved.
_MOVED_BY = timedelta(days=4)
# Races of 3 to 10 km are run above this share of maximum heart rate.
RACE_EFFORT = 0.90


@dataclass(frozen=True, slots=True, kw_only=True)
class Line:
    """A straight line from a test to the goal time on race day."""

    start: RaceTest
    race_day: date
    distance_m: float  # of the goal race
    target_s: float
    target_vdot: float

    def vdot(self, day: date) -> float:
        """The race fitness the line asks for on a day along it."""
        first = self.start.effort.when
        share = (day - first).days / (self.race_day - first).days
        return self.start.vdot + share * (self.target_vdot - self.start.vdot)

    def seconds(self, day: date, distance_m: float) -> float:
        """The time the line asks for over a distance on a day along it."""
        return race.equivalent_seconds(self.vdot(day), distance_m)

    def worth_s(self, test: RaceTest) -> float:
        """What a test is worth over the goal race's distance."""
        return race.equivalent_seconds(test.vdot, self.distance_m)


@dataclass(frozen=True, slots=True, kw_only=True)
class PastTest:
    """A race or time trial that was run."""

    test: RaceTest
    needed_s: float | None  # what the line asked for; None before it starts
    forecast: RaceForecast | None  # from the runs before it


@dataclass(frozen=True, slots=True, kw_only=True)
class NextTest:
    """A planned race or time trial."""

    day: date
    distance_m: float
    needed_s: float
    forecast: RaceForecast | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Road:
    line: Line
    past: tuple[PastTest, ...]  # by day, tests from before the line included
    ahead: tuple[NextTest, ...]  # by day, the goal race last
    same_speed: tuple[SameSpeed, ...]

    @property
    def behind_s(self) -> int | None:
        """Whole seconds the last test was off the line; None until one is run."""
        last = self.past[-1]
        if last.needed_s is None:
            return None
        return round(last.test.effort.seconds) - round(last.needed_s)

    @property
    def standing(self) -> Standing:
        if self.behind_s is None:
            return "NOT TESTED YET"
        return "ON TRACK" if self.behind_s <= 0 else "BEHIND"


def _forecast(
    conn: sqlite3.Connection,
    runs: Sequence[Run],
    day: date,
    distance_m: float,
    today: date,
) -> RaceForecast | None:
    earlier = [run for run in runs if run.start.date() < day]
    goal = RaceGoal(day=day, distance_m=distance_m, target_s=None)
    return forecast.race_forecast(conn, earlier, goal, min(today, day))


def _same_speed(
    conn: sqlite3.Connection, runs: Sequence[Run], today: date
) -> tuple[SameSpeed, ...]:
    reps: list[Reading] = []
    steady: list[Reading] = []
    for run in runs:
        if not run.is_indoor:
            continue
        stream = streams.full_stream(conn, run.activity_id)
        day = run.start.date()
        laps = progress.lap_splits(conn, run, stream)
        if (rep := same_speed.rep_reading(day, laps, stream)) is not None:
            reps.append(rep)
        if (even := same_speed.steady_reading(day, stream)) is not None:
            steady.append(even)
    return (
        *same_speed.group_by_speed(reps, "reps", today),
        *same_speed.group_by_speed(steady, "steady", today),
    )


def _line(goal: RaceGoal, before: Sequence[RaceTest]) -> Line | None:
    if goal.target_s is None or not before:
        return None
    target_vdot = race.vdot(goal.distance_m, goal.target_s)
    if target_vdot is None:
        return None
    return Line(
        start=before[-1],
        race_day=goal.day,
        distance_m=goal.distance_m,
        target_s=goal.target_s,
        target_vdot=target_vdot,
    )


def _tests_before(
    conn: sqlite3.Connection, schedule: PlanSchedule, runs: Sequence[Run]
) -> list[RaceTest]:
    """The tests from before the plan, judged by the runs from before it alone.

    A much better one soon after would stop the last of them from counting, and the line
    would move with the result it judges.
    """
    began = schedule.sessions[0].day
    return race.race_tests(conn, [run for run in runs if run.start.date() < began])


def goal_line(
    conn: sqlite3.Connection, schedule: PlanSchedule, runs: Sequence[Run]
) -> Line | None:
    """The line to the plan's goal race, without the rest of the road.

    None unless the race has a goal time and a test from before the plan began.
    """
    goal = schedule.race_goal
    return _line(goal, _tests_before(conn, schedule, runs)) if goal else None


def build_road(
    conn: sqlite3.Connection,
    schedule: PlanSchedule,
    runs: Sequence[Run],
    today: date,
) -> Road | None:
    """The road to the plan's goal race.

    None unless the race has a goal time and a test from before the plan began.
    """
    goal = schedule.race_goal
    if goal is None:
        return None
    before = _tests_before(conn, schedule, runs)
    line = _line(goal, before)
    if line is None:
        return None
    began = schedule.sessions[0].day
    since = [t for t in race.race_tests(conn, runs) if t.effort.when >= began]
    tests = [*before, *since]
    past = tuple(
        PastTest(
            test=test,
            needed_s=(
                line.seconds(effort.when, effort.distance_m)
                if effort.when > line.start.effort.when
                else None
            ),
            forecast=_forecast(conn, runs, effort.when, effort.distance_m, today),
        )
        for test in tests
        for effort in (test.effort,)
    )
    ahead = tuple(
        NextTest(
            day=session.day,
            distance_m=distance_m,
            needed_s=line.seconds(session.day, distance_m),
            forecast=_forecast(conn, runs, session.day, distance_m, today),
        )
        for session in schedule.sessions
        if (distance_m := session.test_distance_m) is not None
        and session.day >= today
        and all(abs(t.effort.when - session.day) > _MOVED_BY for t in tests)
    )
    return Road(
        line=line,
        past=past,
        ahead=ahead,
        same_speed=_same_speed(conn, runs, today),
    )


def _last_test(road: Road) -> str:
    line, last = road.line, road.past[-1]
    behind_s = road.behind_s
    if last.needed_s is None or behind_s is None:
        start = line.start.effort
        return (
            f"The line to {format_race_time(line.target_s)} starts at your "
            f"{start.label} on {start.when:%-d %b}, worth "
            f"{format_race_time(line.worth_s(line.start))} over "
            f"{line.distance_m / 1000:g} km. No test since then."
        )
    effort = last.test.effort
    gap = "right on it"
    if behind_s != 0:
        side = "behind" if behind_s > 0 else "ahead"
        gap = f"{format_race_time(abs(behind_s))} {side}"
    return (
        f"Your {effort.label} on {effort.when:%-d %b} took "
        f"{format_race_time(effort.seconds)} and the line asked for "
        f"{format_race_time(last.needed_s)}: {gap}."
    )


def _next_test(ahead: NextTest) -> str:
    km = ahead.distance_m / 1000
    line = (
        f"Next: {km:g}k on {ahead.day:%a %-d %b}. The line asks for "
        f"{format_race_time(ahead.needed_s)} "
        f"({format_race_time(ahead.needed_s / km)}/km)."
    )
    predicted = ahead.forecast
    if predicted is None:
        return line
    spread = f" ({predicted.spread})" if predicted.spread else ""
    return (
        f"{line} Your runs so far predict "
        f"{format_race_time(predicted.predicted_s)}{spread}."
    )


def _caution(basis: EffortRecord, hr_max: float) -> str | None:
    if basis.avg_hr is None or basis.avg_hr >= RACE_EFFORT * hr_max:
        return None
    return (
        f"That prediction scales your {basis.label} on {basis.when:%-d %b}, run at "
        f"{basis.avg_hr / hr_max:.0%} of your maximum heart rate. A race sits at "
        f"{RACE_EFFORT:.0%} or more, so it likely understates you."
    )


def describe(road: Road, hr_max: float) -> list[str]:
    """Where the last test stands, what the next one takes, and how sure that is."""
    lines = [_last_test(road)]
    if road.ahead:
        lines.append(_next_test(road.ahead[0]))
        predicted = road.ahead[0].forecast
        caution = _caution(predicted.basis, hr_max) if predicted else None
        if caution is not None:
            lines.append(caution)
    return lines
