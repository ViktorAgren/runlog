"""Review the training week: every planned session and the run that did it.

Shows the last finished week and the one under way, so a session moved to another
day is found and one there is still time for is not called missed. Every command takes
the speeds of the next sessions from here, so they all say the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

from runlog.analyze import metrics, race
from runlog.coach import daily, paces, progression, rep_sessions
from runlog.coach import road as roads
from runlog.db import queries
from runlog.plan import adherence, grading
from runlog.plan.schedule import monday_of

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Mapping, Sequence
    from datetime import date

    from runlog.analyze.metrics import Run
    from runlog.coach.progression import NextSpeed
    from runlog.coach.rep_sessions import RepSession
    from runlog.plan.grading import SessionGrade
    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.schedule import PlannedSession, PlanSchedule

Status = Literal["DONE", "MOVED", "MISSED", "OPEN"]

# Interval sessions from this long before the plan are still worth comparing with.
_BEFORE_THE_PLAN = timedelta(weeks=52)


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionReview:
    """A planned session and what came of it."""

    session: PlannedSession
    status: Status
    run: WorkoutDetail | None  # None when missed or still open
    grade: SessionGrade | None  # None also when the laps can't show the session


@dataclass(frozen=True, slots=True, kw_only=True)
class WeekReview:
    """One Monday-to-Sunday week of the plan."""

    monday: date
    sessions: tuple[SessionReview, ...]  # rest days left out
    runs: tuple[WorkoutDetail, ...]
    unplanned: tuple[WorkoutDetail, ...]  # runs that did none of the sessions


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanSoFar:
    """The whole plan next to the runs, and the speeds that follow from them."""

    through: date  # last day the data covers
    weeks: tuple[WeekReview, ...]
    history: tuple[RepSession, ...]  # interval sessions, some from before the plan
    speeds: tuple[NextSpeed, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class WeeklyCard:
    day: date
    plan: str  # file name, to tell which plan the week is held against
    through: date | None  # last day the data covers; None without any data
    weeks: tuple[WeekReview, ...]
    speeds: tuple[NextSpeed, ...]


def _review_session(
    session: PlannedSession, run: WorkoutDetail | None, still_time: bool
) -> SessionReview:
    if run is None:
        return SessionReview(
            session=session,
            status="OPEN" if still_time else "MISSED",
            run=None,
            grade=None,
        )
    return SessionReview(
        session=session,
        status="DONE" if run.day == session.day else "MOVED",
        run=run,
        grade=grading.grade(session, run),
    )


def _review_week(
    monday: date,
    sessions: Sequence[PlannedSession],
    runs: Sequence[WorkoutDetail],
    done: Mapping[date, WorkoutDetail],
    today: date,
) -> WeekReview:
    days = [monday + timedelta(days=n) for n in range(7)]
    planned = [s for s in sessions if s.day in days and not s.is_rest]
    ran = tuple(run for run in runs if run.day in days)
    taken = {run.day for run in ran} | {s.day for s in planned if s.day not in done}
    free_day_left = any(day >= today and day not in taken for day in days)
    return WeekReview(
        monday=monday,
        sessions=tuple(
            _review_session(s, done.get(s.day), free_day_left or s.day >= today)
            for s in planned
        ),
        runs=ran,
        unplanned=tuple(run for run in ran if run not in done.values()),
    )


def review_plan(
    schedule: PlanSchedule, runs: Sequence[WorkoutDetail], today: date
) -> tuple[WeekReview, ...]:
    """Every week the plan has sessions in, with those still ahead open."""
    # A session still ahead is not done by an extra run earlier in the week.
    due = [session for session in schedule.sessions if session.day <= today]
    done = adherence.match_runs(due, runs)
    mondays = sorted({monday_of(s.day) for s in schedule.sessions if not s.is_rest})
    return tuple(
        _review_week(monday, schedule.sessions, runs, done, today) for monday in mondays
    )


def review_weeks(
    schedule: PlanSchedule, runs: Sequence[WorkoutDetail], today: date
) -> tuple[WeekReview, ...]:
    """The last finished week and the one under way, where the plan has sessions."""
    first = monday_of(today - timedelta(days=6))
    return tuple(
        week
        for week in review_plan(schedule, runs, today)
        if first <= week.monday <= today
    )


def data_through(conn: sqlite3.Connection, runs: Sequence[Run]) -> date | None:
    """The last day the imported data covers; None without any data."""
    known = [run.start.date() for run in runs]
    if (health_through := queries.health_data_through(conn)) is not None:
        known.append(health_through)
    return max(known, default=None)


def load_so_far(
    conn: sqlite3.Connection,
    schedule: PlanSchedule,
    runs: Sequence[Run],
    workouts: Sequence[WorkoutDetail],
    today: date,
) -> PlanSoFar | None:
    """How the plan went up to the last day with data; None without days to compare."""
    through = data_through(conn, runs)
    if through is None or not schedule.sessions:
        return None
    weeks = review_plan(schedule, workouts, min(today, through))
    reviews = [review for week in weeks for review in week.sessions]
    planned = {r.run.activity_id: r.session for r in reviews if r.run is not None}
    since = schedule.sessions[0].day - _BEFORE_THE_PLAN
    history = rep_sessions.load(conn, runs, schedule, planned, since)
    proposal = paces.propose(schedule, race.race_tests(conn, runs), workouts, today)
    return PlanSoFar(
        through=through,
        weeks=weeks,
        history=history,
        speeds=progression.next_speeds(reviews, history, proposal, through, today),
    )


def build_weekly(
    conn: sqlite3.Connection,
    schedule: PlanSchedule,
    today: date,
    hr_max: float | None = None,
    hr_rest: float | None = None,
) -> WeeklyCard:
    """The weekly review as of the last day the imported data covers."""
    runs = metrics.canonical_run_activities(conn)
    schedule = progression.with_reach(schedule, roads.goal_line(conn, schedule, runs))
    through = data_through(conn, runs)
    workouts = daily.plan_workouts(conn, schedule, runs, hr_max, hr_rest)
    so_far = load_so_far(conn, schedule, runs, workouts, today)
    return WeeklyCard(
        day=today,
        plan=schedule.path.name,
        through=through,
        weeks=(
            review_weeks(schedule, workouts, min(today, through)) if through else ()
        ),
        speeds=so_far.speeds if so_far else (),
    )
