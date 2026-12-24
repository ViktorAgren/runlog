"""What the plan's page says about one workout: its purpose, its rules and its result.

Pure formatting and a few fixed sentences per kind of workout. The numbers in them come
from the session itself, so new paces change the words too.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, assert_never

from runlog.analyze.forecast import format_race_time
from runlog.coach import progression, rep_sessions
from runlog.coach.rep_sessions import Thread
from runlog.plan.grading import RaceGrade, RepGrade, SteadyGrade

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from runlog.coach.rep_sessions import RepSession
    from runlog.plan.grading import HrVerdict, PaceVerdict, SessionGrade
    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.schedule import PlannedSession, PlanSchedule

Kind = Thread | Literal["Recovery", "Easy", "Long run", "Speed", "Test", "Race"]

# What the zone table calls each kind.
_ZONES: dict[Kind, str] = {
    "Recovery": "recovery",
    "Easy": "easy",
    "Long run": "easy",
    "Threshold": "threshold",
    "VO2": "vo2",
}
_PACE_WORDS: dict[PaceVerdict, str] = {
    "IN BAND": "",
    "WITHIN REACH": "",
    "FASTER": "faster",
    "SLOWER": "slower",
}
_HR_WORDS: dict[HrVerdict, str] = {
    "IN BAND": "",
    "BELOW BAND": "lower",
    "ABOVE BAND": "over",
    "UNDER CAP": "",
    "UNDER CAP ON AVERAGE": "",
    "OVER CAP": "over",
}
# A steady run cut less than a fifth short still did what it was for.
_FULL_RUN = 0.8


@dataclass(frozen=True, slots=True, kw_only=True)
class Compared:
    """One thing the plan asked for, next to what was run."""

    what: str
    planned: str
    ran: str
    off: str | None  # how it missed the plan, "" when it didn't, None when not judged


@dataclass(frozen=True, slots=True, kw_only=True)
class Guide:
    """What a workout is for and how to run it."""

    purpose: str
    how: tuple[str, ...]
    rpe: str | None  # out of ten


@dataclass(frozen=True, slots=True, kw_only=True)
class ThreadStep:
    """One session of a kind that comes back through the plan."""

    day: date
    label: str
    minutes: float  # of the work itself
    faster: float  # of those, minutes in a long run's finish


@dataclass(frozen=True, slots=True, kw_only=True)
class Before:
    """An interval session that was run, in or before the plan."""

    day: date
    kind: Kind
    what: str
    kmh: str
    peak_hr: str


def length(seconds: float) -> str:
    """The length of a rep, as runners say it."""
    if seconds % 60 == 0:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.0f} s" if seconds < 120 else format_race_time(seconds)


def kind_of(session: PlannedSession, schedule: PlanSchedule) -> Kind | None:
    """The kind of workout a session is; None on a rest day."""
    if session.is_rest:
        return None
    if session.is_race:
        return "Race"
    if session.test_distance_m is not None:
        return "Test"
    if (thread := rep_sessions.planned_thread(session, schedule)) is not None:
        return thread
    name = session.kind.lower()
    if name.startswith("recovery"):
        return "Recovery"
    if name.startswith("long"):
        return "Long run"
    return "Easy" if session.is_easy else "Speed"


def _purpose(kind: Kind, goal: str) -> str:
    match kind:
        case "Recovery":
            return "Helps you recover from the last hard day. It shouldn't tire you."
        case "Easy":
            return "Builds your base without costing you the next hard day."
        case "Long run":
            return "Builds endurance, so the last kilometres of a race cost less."
        case "Threshold":
            return (
                "Raises the speed you can hold for about an hour. The higher that is, "
                f"the easier {goal} gets."
            )
        case "VO2":
            return (
                "Raises your ceiling, the fastest you can run on oxygen alone. The "
                f"further {goal} sits below it, the longer you can hold it."
            )
        case "Goal pace":
            return f"Teaches you to hold {goal}, a little longer each time."
        case "Speed":
            return f"Short and fast, so {goal} feels controlled."
        case "Test":
            return "Shows where you stand, and sets your next speeds."
        case "Race":
            return "What all of this is for."
        case _:
            assert_never(kind)


def _easy_rule(session: PlannedSession) -> str:
    if session.hr_high is None:
        return "Slow enough to talk all the way."
    return f"Keep heart rate under {session.hr_high}. If it goes over, slow down."


def _long_run_rules(session: PlannedSession, schedule: PlanSchedule) -> tuple[str, ...]:
    if session.finish is None:
        return (_easy_rule(session),)
    kmh = schedule.belt_kmh("marathon")
    finish = f"Then {length(session.finish.seconds)}"
    return (
        _easy_rule(session),
        f"{finish} at {kmh:.1f} km/h." if kmh else f"{finish} at the faster pace.",
    )


def _next_step(middle: int, kmh: float | None, top_kmh: float | None) -> str:
    """What the session decides about the speed of the one after it."""
    if kmh is None or top_kmh is None:
        return f"The aim is to finish every rep with heart rate at {middle} or lower."
    up = progression.raised(kmh, top_kmh)
    if up is None:
        return f"{kmh:.1f} km/h is as fast as it goes until the next test."
    return (
        f"Finish every rep with heart rate at {middle} or lower, and the next session "
        f"goes to {up:.1f} km/h."
    )


def _interval_rules(
    kind: Kind, session: PlannedSession, schedule: PlanSchedule, top_kmh: float | None
) -> tuple[str, ...]:
    even = "Every rep at the same speed. Even beats fast."
    low, high = session.hr_low, session.hr_high
    if low is None or high is None:
        return (even,)
    reached = "second or third" if kind == "VO2" else "second"
    return (
        f"Heart rate should pass {low} by the {reached} rep. Over {high}, take "
        f"{progression.STEP_KMH} km/h off.",
        even,
        _next_step((low + high) // 2, schedule.belt_kmh(_ZONES[kind]), top_kmh),
    )


def _race_rules(session: PlannedSession) -> tuple[str, ...]:
    pace_s, distance_m = session.pace_low_s, session.test_distance_m
    if pace_s is None or distance_m is None:
        return ()
    half = format_race_time(pace_s * distance_m / 2000)
    return (f"Every kilometre in {format_race_time(pace_s)}, halfway in {half}.",)


def _how(
    kind: Kind, session: PlannedSession, schedule: PlanSchedule, top_kmh: float | None
) -> tuple[str, ...]:
    match kind:
        case "Recovery" | "Easy":
            return (_easy_rule(session),)
        case "Long run":
            return _long_run_rules(session, schedule)
        case "Threshold" | "VO2":
            return _interval_rules(kind, session, schedule, top_kmh)
        case "Goal pace":
            return (
                "Every rep at the same speed, with quick, light steps.",
                "If you can't hold it, stop the set there and jog home.",
            )
        case "Speed":
            return ("Fast but relaxed. Take the whole rest.",)
        case "Test":
            return (
                "Open a little slower than the average you need, then build.",
                "Commit in the last fifth.",
            )
        case "Race":
            return _race_rules(session)
        case _:
            assert_never(kind)


def guide(
    session: PlannedSession, schedule: PlanSchedule, top_kmh: float | None
) -> Guide | None:
    """The words for a session, with its own numbers in them; None on a rest day.

    ``top_kmh`` is as fast as the next session of its kind may be, None after the last.
    """
    kind = kind_of(session, schedule)
    if kind is None:
        return None
    goal_s = schedule.race.pace_low_s if schedule.race else None
    zone = _ZONES.get(kind)
    return Guide(
        purpose=_purpose(
            kind, f"{format_race_time(goal_s)}/km" if goal_s else "race pace"
        ),
        how=_how(kind, session, schedule, top_kmh),
        rpe=schedule.rpe(zone) if zone else None,
    )


def _pace_row(
    session: PlannedSession, pace_s: float, verdict: PaceVerdict | None
) -> Compared:
    slow_is_fine = session.is_hr_capped and verdict == "SLOWER"
    off = _PACE_WORDS[verdict] if verdict else None
    planned = session.pace_text.split(" (")[0]
    return Compared(
        what="Pace",
        planned=f"{planned} or faster" if verdict == "WITHIN REACH" else planned,
        ran=f"{format_race_time(pace_s)}/km",
        off="" if slow_is_fine else off,
    )


def _time_row(session: PlannedSession, run: WorkoutDetail, judged: bool) -> Compared:
    """How long the run was. An interval session's planned length is only a guide."""
    minutes, ran_s = session.minutes, run.moving_s
    off = None
    if judged and minutes is not None and ran_s is not None:
        off = "" if ran_s >= _FULL_RUN * minutes * 60 else "shorter"
    return Compared(
        what="Time",
        planned=f"{minutes:.0f} min" if minutes is not None else "–",
        ran=format_race_time(ran_s) if ran_s is not None else "–",
        off=off,
    )


def _rep_rows(session: PlannedSession, grade: RepGrade) -> list[Compared]:
    rows = []
    reps, low, high = session.rep_set, session.hr_low, session.hr_high
    if reps is not None and grade.planned is not None:
        rows.append(
            Compared(
                what="Reps",
                planned=f"{reps.count} × {length(reps.seconds)}",
                ran=f"{grade.full} of {grade.planned}",
                off="" if grade.full >= grade.planned else "fewer",
            )
        )
    rows.append(_pace_row(session, grade.pace_s_per_km, grade.pace_verdict))
    if grade.peak_hr is not None:
        rows.append(
            Compared(
                what="Highest heart rate",
                planned=f"{low}–{high}" if low is not None else session.hr_text,
                ran=f"{grade.peak_hr:.0f}",
                off=_HR_WORDS[grade.hr_verdict] if grade.hr_verdict else None,
            )
        )
    return rows


def _finish_row(session: PlannedSession, grade: SteadyGrade) -> list[Compared]:
    asked, ran = session.finish, grade.finish
    if asked is None:
        return []
    planned = length(asked.seconds)
    if asked.pace_low_s is not None and asked.pace_high_s is not None:
        fast, slow = map(format_race_time, (asked.pace_low_s, asked.pace_high_s))
        planned = f"{planned} at {fast}–{slow}"
    if ran is None:
        shown, off = "not in the laps", "missing"
    else:
        shown = (
            f"{format_race_time(ran.seconds)} at {format_race_time(ran.pace_s_per_km)}"
        )
        off = _PACE_WORDS[ran.pace_verdict] if ran.pace_verdict else ""
    return [Compared(what="Finish", planned=planned, ran=shown, off=off)]


def _steady_rows(session: PlannedSession, grade: SteadyGrade) -> list[Compared]:
    rows = []
    if grade.pace_s_per_km is not None:
        rows.append(_pace_row(session, grade.pace_s_per_km, grade.pace_verdict))
    if grade.avg_hr is not None and session.hr_high is not None:
        rows.append(
            Compared(
                what="Average heart rate",
                planned=f"under {session.hr_high}",
                ran=f"{grade.avg_hr:.0f}",
                off=_HR_WORDS[grade.hr_verdict] if grade.hr_verdict else None,
            )
        )
    return [*rows, *_finish_row(session, grade)]


def _result_row(grade: RaceGrade, needed_s: float | None) -> Compared:
    off = None
    if needed_s is not None:
        off = "slower" if round(grade.seconds) > round(needed_s) else ""
    return Compared(
        what=f"{grade.distance_m / 1000:g} km",
        planned=format_race_time(needed_s) if needed_s is not None else "–",
        ran=format_race_time(grade.seconds),
        off=off,
    )


def compare(
    session: PlannedSession,
    run: WorkoutDetail,
    grade: SessionGrade | None,
    needed_s: float | None,
) -> tuple[Compared, ...]:
    """The plan next to the run, for everything the run's laps can show."""
    match grade:
        case RaceGrade():
            return (_result_row(grade, needed_s),)
        case RepGrade():
            return *_rep_rows(session, grade), _time_row(session, run, judged=False)
        case SteadyGrade():
            return *_steady_rows(session, grade), _time_row(session, run, judged=True)
        case None:
            return (_time_row(session, run, judged=False),)
        case _:
            assert_never(grade)


def _thread_step(session: PlannedSession, kind: Kind | None) -> ThreadStep | None:
    reps, finish = session.rep_set, session.finish
    match kind:
        case "Threshold" | "VO2" | "Goal pace" if reps is not None:
            return ThreadStep(
                day=session.day,
                label=f"{reps.count} × {length(reps.seconds)}",
                minutes=reps.count * reps.seconds / 60,
                faster=0.0,
            )
        case "Long run" if session.minutes is not None:
            faster = finish.seconds / 60 if finish else 0.0
            label = f"{session.minutes:.0f} min"
            return ThreadStep(
                day=session.day,
                label=f"{label}, last {faster:.0f} faster" if finish else label,
                minutes=session.minutes,
                faster=faster,
            )
        case _:
            return None


def threads(schedule: PlanSchedule) -> dict[Kind, tuple[ThreadStep, ...]]:
    """The kinds of session that come back through the plan, with every one of them."""
    found: dict[Kind, list[ThreadStep]] = {}
    for session in schedule.sessions:
        kind = kind_of(session, schedule)
        step = _thread_step(session, kind)
        if kind is not None and step is not None:
            found.setdefault(kind, []).append(step)
    return {kind: tuple(steps) for kind, steps in found.items() if len(steps) > 1}


def reps_said(ran: RepSession) -> str:
    """How many reps, and how long they were, by time or by distance."""
    if not ran.is_timed:
        metres = round(1000 * ran.rep_s / ran.pace_s, -2)
        size = f"{metres:.0f} m" if metres < 1000 else f"{metres / 1000:g} km"
        return f"{ran.count} × {size}"
    # Laps are stopped by hand, a second or two off the planned length.
    step_s = 10 if ran.rep_s < 120 else 30
    return f"{ran.count} × {length(round(ran.rep_s / step_s) * step_s)}"


def before(history: Sequence[RepSession]) -> tuple[Before, ...]:
    """The interval sessions that were run, newest first."""
    rows = []
    for ran in reversed(history):
        if ran.thread is None:
            continue
        rows.append(
            Before(
                day=ran.day,
                kind=ran.thread,
                what=reps_said(ran),
                kmh=f"{ran.kmh:.1f}",
                peak_hr=f"{ran.peak_hr:.0f}" if ran.peak_hr is not None else "–",
            )
        )
    return tuple(rows)
