"""Lay the plan out as a page: every session, the run that did it, and what-ifs.

Pure formatting: every number comes ready from the plan and the coach modules. The page
itself only draws, and picks the day and the change to show, so it can't disagree with
the rest of the report.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, assert_never

from runlog.analyze.activities_view import activity_page
from runlog.analyze.forecast import format_race_time
from runlog.coach import projection as projections
from runlog.plan import progress
from runlog.plan.grading import RaceGrade, RepGrade, SteadyGrade
from runlog.plan.schedule import monday_of
from runlog.plan.steps import read_blocks

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import date

    from runlog.analyze.analytics import PmcPoint
    from runlog.analyze.streams import StreamSample
    from runlog.coach.projection import MoreLoad, Projection, RatioPeak
    from runlog.coach.road import Line, Road
    from runlog.coach.weekly import SessionReview, Status, WeekReview
    from runlog.domain import ActivityId
    from runlog.plan.grading import HrVerdict, PaceVerdict, SessionGrade
    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.schedule import PlannedSession, PlanSchedule
    from runlog.plan.steps import Block

    Point = tuple[date, float]
    TracePoint = tuple[int, float | None, int | None]  # seconds in, km/h, bpm

_DAY = timedelta(days=1)
_WEEK = timedelta(weeks=1)
_PAST = timedelta(weeks=12)
_CHANGES = tuple(range(-20, 25, 5))  # percent of the planned load
_LONG_MINUTES = 90  # from here on a length reads better in hours

# A trace gets a point this often, or less often to stay near the number of them.
_TRACE_STEP_S = 10
_TRACE_POINTS = 300

_PACE_WORDS: dict[PaceVerdict, str] = {
    "IN BAND": "as planned",
    "FASTER": "faster than planned",
    "SLOWER": "slower than planned",
}
_HR_WORDS: dict[HrVerdict, str] = {
    "IN BAND": "in the planned range",
    "BELOW BAND": "below the planned range",
    "ABOVE BAND": "above the planned range",
    "UNDER CAP": "under the cap",
    "UNDER CAP ON AVERAGE": "under the cap with peaks above it",
    "OVER CAP": "over the cap",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class RepRow:
    time: str
    pace: str
    peak_hr: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RunView:
    """The run that did a session."""

    activity_id: ActivityId
    link: str  # to its own page
    moved_to: date | None  # None when it was run on the planned day
    summary: str
    reps: tuple[RepRow, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionView:
    session: PlannedSession
    title: str
    effort: int  # 0 on a rest day, 5 for the hardest work
    length: str  # in the calendar: minutes, or what a test or race is called
    facts: str
    blocks: tuple[Block, ...]
    status: Status | None  # None on a rest day
    run: RunView | None


@dataclass(frozen=True, slots=True, kw_only=True)
class WeekView:
    monday: date
    phase: str | None  # on the first week of one
    hours: str
    is_outlined: bool  # its sessions aren't written yet
    days: tuple[SessionView | None, ...]  # Monday to Sunday


@dataclass(frozen=True, slots=True, kw_only=True)
class Mark:
    """A test or race on the line's chart."""

    day: date
    seconds: int
    label: str
    is_run: bool
    is_above: bool  # the line: it was run faster than that


@dataclass(frozen=True, slots=True, kw_only=True)
class LineView:
    title: str
    note: str
    points: tuple[Point, ...]
    marks: tuple[Mark, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """Where one change to the plan leads."""

    fitness: str  # on race morning, as is form
    form: str
    ratio: str
    warning: str  # empty while the load ratio stays under the limit
    points: tuple[Point, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class WhatIf:
    span: str  # when load can be changed; empty when it is too late for that
    changes: tuple[int, ...]  # percent
    lost_weeks: tuple[date | None, ...]  # Mondays, None for no week lost
    past: tuple[Point, ...]
    outcomes: tuple[tuple[Outcome, ...], ...]  # by lost week, then by change


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanPage:
    title: str
    race_day: date | None
    through: date  # the last day the data covers
    weeks: tuple[WeekView, ...]
    line: LineView | None
    what_if: WhatIf | None

    @property
    def runs(self) -> tuple[ActivityId, ...]:
        """The activities shown next to a session."""
        return tuple(
            day.run.activity_id
            for week in self.weeks
            for day in week.days
            if day is not None and day.run is not None
        )


def _signed(value: float) -> str:
    return f"{value:+.0f}".replace("-", "−")


def _hours(minutes: float) -> str:
    hours, rest = divmod(round(minutes), 60)
    return f"{hours}:{rest:02d}"


def _verdict(text: str, words: str | None) -> str:
    return f"{text}, {words}." if words else f"{text}."


def _pace_verdict(text: str, pace_s: float, verdict: PaceVerdict | None) -> str:
    words = _PACE_WORDS[verdict] if verdict else None
    return _verdict(f"{text} {format_race_time(pace_s)}/km", words)


def _hr_verdict(text: str, hr: float | None, verdict: HrVerdict | None) -> list[str]:
    if hr is None:
        return []
    words = _HR_WORDS[verdict] if verdict else None
    return [_verdict(f"Heart rate {text} {hr:.0f}", words)]


def _steady_sentences(session: PlannedSession, grade: SteadyGrade) -> list[str]:
    said: list[str] = []
    if grade.pace_s_per_km is not None:
        pace = _pace_verdict("Steady at", grade.pace_s_per_km, grade.pace_verdict)
        if session.is_hr_capped and grade.pace_verdict == "SLOWER":
            pace = f"{pace.removesuffix('.')}, which is fine on an easy day."
        said.append(pace)
    said += _hr_verdict("averaged", grade.avg_hr, grade.hr_verdict)
    if grade.finish is not None:
        length = format_race_time(grade.finish.seconds)
        said.append(
            _pace_verdict(
                f"The finish was {length} at",
                grade.finish.pace_s_per_km,
                grade.finish.pace_verdict,
            )
        )
    elif session.finish is not None:
        said.append("The laps show no faster finish.")
    return said


def _grade_sentences(session: PlannedSession, grade: SessionGrade | None) -> list[str]:
    match grade:
        case RepGrade():
            done = f"{grade.full} of {grade.planned}" if grade.planned else grade.full
            return [
                _pace_verdict(
                    f"{done} reps at", grade.pace_s_per_km, grade.pace_verdict
                ),
                *_hr_verdict("peaked at", grade.peak_hr, grade.hr_verdict),
            ]
        case SteadyGrade():
            return _steady_sentences(session, grade)
        case RaceGrade():
            km = grade.distance_m / 1000
            return [
                f"{km:g} km in {format_race_time(grade.seconds)}, "
                f"{format_race_time(grade.seconds / km)}/km.",
                *_hr_verdict("averaged", grade.avg_hr, None),
            ]
        case None:
            return ["The laps don't show the planned session."]
        case _:
            assert_never(grade)


def _rep_rows(run: WorkoutDetail) -> tuple[RepRow, ...]:
    return tuple(
        RepRow(
            time=format_race_time(lap.seconds) if lap.seconds is not None else "–",
            pace=format_race_time(lap.pace_s_per_km) if lap.pace_s_per_km else "–",
            peak_hr=f"{lap.max_hr:.0f}" if lap.max_hr is not None else "–",
        )
        for lap in progress.work_reps(run.laps)
    )


def _run_view(review: SessionReview) -> RunView | None:
    run = review.run
    if run is None:
        return None
    ran = [
        *([f"{run.distance_km:.1f} km"] if run.distance_km is not None else []),
        *([format_race_time(run.moving_s)] if run.moving_s is not None else []),
    ]
    return RunView(
        activity_id=run.activity_id,
        link=activity_page(run.activity_id),
        moved_to=run.day if review.status == "MOVED" else None,
        summary=" ".join(
            [f"{' in '.join(ran)}.", *_grade_sentences(review.session, review.grade)]
        ),
        reps=_rep_rows(run) if isinstance(review.grade, RepGrade) else (),
    )


def _title(session: PlannedSession) -> str:
    if session.test_distance_m is None:
        return session.kind
    what = "race" if session.is_race else "test"
    return f"{session.test_distance_m / 1000:g} km {what}"


def _effort(session: PlannedSession, blocks: Sequence[Block]) -> int:
    if session.is_rest:
        return 0
    if session.kind.lower().startswith("long"):
        return 3
    steps = [step.effort for block in blocks for step in block.steps]
    return max(steps, default=2 if session.is_easy else 5)


def _length(session: PlannedSession) -> str:
    if session.is_race and session.test_distance_m is not None:
        return f"{session.test_distance_m / 1000:g}k"
    if session.test_distance_m is not None:
        return "test"
    return f"{session.minutes:.0f}" if session.minutes is not None else ""


def _size(session: PlannedSession, blocks: Sequence[Block]) -> str:
    """How long and how far, or as much of it as the plan says."""
    size: list[str] = []
    if session.minutes is not None:
        long = session.minutes >= _LONG_MINUTES
        size.append(
            f"{_hours(session.minutes)} h" if long else f"{session.minutes:.0f} min"
        )
    if blocks:
        km = sum(
            block.times * step.seconds * step.kmh / 3600
            for block in blocks
            for step in block.steps
        )
        size.append(f"about {km:.0f} km on the belt")
    return f"{', '.join(size)}." if size else ""


def _target(session: PlannedSession, needed_s: float, line: Line) -> str:
    goal = format_race_time(line.target_s)
    if session.is_race:
        return f"The goal is {goal}."
    return f"The line to {goal} asks for {format_race_time(needed_s)}."


def _session_view(
    session: PlannedSession,
    review: SessionReview | None,
    schedule: PlanSchedule,
    line: Line | None,
) -> SessionView:
    needed_s, target = None, ""
    if line is not None and session.test_distance_m is not None:
        needed_s = line.seconds(session.day, session.test_distance_m)
        target = _target(session, needed_s, line)
    blocks = read_blocks(session, schedule, needed_s)
    return SessionView(
        session=session,
        title=_title(session),
        effort=_effort(session, blocks),
        length=_length(session),
        facts=" ".join(part for part in (_size(session, blocks), target) if part),
        blocks=blocks,
        status=review.status if review else None,
        run=_run_view(review) if review else None,
    )


def _weeks(
    schedule: PlanSchedule, views: Mapping[date, SessionView]
) -> tuple[WeekView, ...]:
    outlined = {week.monday: week.minutes for week in schedule.outline}
    phases = {phase.monday: phase.name for phase in schedule.phases}
    weeks = []
    for monday in sorted({monday_of(day) for day in views} | outlined.keys()):
        days = tuple(views.get(monday + n * _DAY) for n in range(7))
        written = sum(view.session.minutes or 0.0 for view in days if view)
        weeks.append(
            WeekView(
                monday=monday,
                phase=phases.get(monday),
                hours=_hours(outlined.get(monday, written)),
                is_outlined=monday in outlined,
                days=days,
            )
        )
    return tuple(weeks)


def _line_view(road: Road) -> LineView:
    line, first = road.line, road.line.start.effort.when
    length = (line.race_day - first).days
    km, goal = line.distance_m / 1000, format_race_time(line.target_s)
    marks = []
    for past in road.past:
        effort = past.test.effort
        if effort.when < first:
            continue
        worth = round(line.worth_s(past.test))
        label = format_race_time(worth)
        if effort.distance_m != line.distance_m:
            label = f"{label} from your {effort.label}"
        marks.append(
            Mark(
                day=effort.when,
                seconds=worth,
                label=label,
                is_run=True,
                is_above=past.needed_s is not None and effort.seconds < past.needed_s,
            )
        )
    for ahead in road.ahead:
        needed = round(line.seconds(ahead.day, line.distance_m))
        label = format_race_time(needed)
        if ahead.day != line.race_day:
            label = f"{label} on {ahead.day:%-d %b}"
        marks.append(
            Mark(
                day=ahead.day,
                seconds=needed,
                label=label,
                is_run=False,
                is_above=False,
            )
        )
    weekly = {first + n * _DAY for n in (*range(0, length, 7), length)}
    days = sorted(weekly | {mark.day for mark in marks})
    return LineView(
        title=f"The line to {goal}",
        note=f"Every test as a {km:g} km time. It should land on the line or above it.",
        points=tuple((day, round(line.seconds(day, line.distance_m))) for day in days),
        marks=tuple(marks),
    )


def _week_ends(points: Sequence[PmcPoint]) -> tuple[Point, ...]:
    """Fitness on every Sunday evening, and on the last day."""
    return tuple(
        (point.day, round(point.fitness, 1))
        for point in points
        if point.day.weekday() == 6 or point is points[-1]
    )


def _warning(
    peak: RatioPeak | None, change: int, lost_week: date | None, more: MoreLoad | None
) -> str:
    if peak is None or peak.ratio <= projections.RATIO_LIMIT:
        return ""
    if lost_week is not None and peak.monday > lost_week:
        advice = "Come back more gently after the break."
    elif change > 0 and more is not None and peak.monday >= more.first:
        advice = "Add less at once."
    else:
        advice = "Shorten that week."
    return (
        f"The week of {peak.monday:%-d %b} goes over {projections.RATIO_LIMIT:g}, the "
        f"limit runlog uses. {advice}"
    )


def _outcome(projection: Projection, change: int, lost_week: date | None) -> Outcome:
    outlook = projections.what_if(projection, change / 100, lost_week)
    race_morning, peak = outlook.ahead[-1], outlook.peak
    return Outcome(
        fitness=f"{race_morning.fitness:.0f}",
        form=_signed(race_morning.next_form),
        ratio=f"{peak.ratio:.2f}" if peak else "–",
        warning=_warning(peak, change, lost_week, projection.more),
        points=_week_ends(outlook.ahead),
    )


def _what_if(projection: Projection) -> WhatIf | None:
    now, more = projection.past[-1].day, projection.more
    to_race_week = (monday_of(projection.race_day) - monday_of(now)).days // 7
    lost_weeks = [monday_of(now) + n * _WEEK for n in range(1, to_race_week)]
    if not lost_weeks:
        return None
    changes = _CHANGES if more else (0,)
    options = (None, *lost_weeks)
    return WhatIf(
        span=f"{more.first:%-d %B} to {more.last:%-d %B}" if more else "",
        changes=changes,
        lost_weeks=options,
        past=_week_ends([p for p in projection.past if p.day > now - _PAST]),
        outcomes=tuple(
            tuple(_outcome(projection, change, week) for change in changes)
            for week in options
        ),
    )


def build_page(
    schedule: PlanSchedule,
    reviews: Sequence[WeekReview],
    through: date,
    road: Road | None,
    projection: Projection | None,
) -> PlanPage:
    """The page's content as of the last day the data covers."""
    by_day = {
        review.session.day: review for week in reviews for review in week.sessions
    }
    line = road.line if road else None
    views = {
        session.day: _session_view(session, by_day.get(session.day), schedule, line)
        for session in schedule.sessions
    }
    return PlanPage(
        title=f"Road to {format_race_time(line.target_s)}" if line else "Training plan",
        race_day=schedule.race.day if schedule.race else None,
        through=through,
        weeks=_weeks(schedule, views),
        line=_line_view(road) if road else None,
        what_if=_what_if(projection) if projection else None,
    )


def trace(stream: Sequence[StreamSample]) -> list[TracePoint]:
    """Speed and heart rate along a run, thinned out for drawing."""
    if len(stream) < 2:
        return []
    offsets = [sample.offset_s for sample in stream]
    step = max(_TRACE_STEP_S, math.ceil((offsets[-1] - offsets[0]) / _TRACE_POINTS))
    points: list[TracePoint] = []
    for middle in range(offsets[0], offsets[-1] + 1, step):
        near = stream[
            bisect_left(offsets, middle - step) : bisect_right(offsets, middle + step)
        ]
        beats = [sample.hr for sample in near if sample.hr is not None]
        lasted = near[-1].offset_s - near[0].offset_s if near else 0
        kmh = None
        if lasted:
            kmh = round((near[-1].distance_m - near[0].distance_m) / lasted * 3.6, 1)
        points.append((middle, kmh, round(statistics.fmean(beats)) if beats else None))
    return points
