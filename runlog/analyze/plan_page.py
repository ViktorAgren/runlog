"""Lay the plan out as a page: every session, the run that did it, and what-ifs.

Pure formatting: every number comes ready from the plan and the coach modules. The page
itself only draws, and picks the day and the change to show, so it can't disagree with
the rest of the report.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import TYPE_CHECKING, assert_never

from runlog.analyze import (
    analytics,
    checkpoint_page,
    progress_page,
    track_page,
    work_page,
    workout_card,
)
from runlog.analyze.activities_view import activity_page
from runlog.analyze.forecast import format_race_time
from runlog.coach import progression, training_weeks
from runlog.coach import projection as projections
from runlog.plan import days_off, progress
from runlog.plan.grading import RaceGrade, RepGrade, SteadyGrade
from runlog.plan.revise import zone_of
from runlog.plan.schedule import monday_of
from runlog.plan.steps import read_blocks

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from datetime import date

    from runlog.analyze.analytics import PmcPoint
    from runlog.analyze.checkpoint_page import Ladder
    from runlog.analyze.progress_page import ProgressView
    from runlog.analyze.streams import StreamSample
    from runlog.analyze.track_page import TrackView
    from runlog.analyze.work_page import WorkView
    from runlog.analyze.workout_card import Before, Compared, Guide, Kind, ThreadStep
    from runlog.coach.checkpoints import Checkpoints
    from runlog.coach.pacing import Pacing
    from runlog.coach.progression import NextSpeed
    from runlog.coach.projection import MoreLoad, Projection, RatioPeak
    from runlog.coach.rep_sessions import RepSession
    from runlog.coach.road import Line, Road
    from runlog.coach.then_and_now import ThenAndNow
    from runlog.coach.training_weeks import TrainingWeek
    from runlog.coach.weekly import SessionReview, Status, WeekReview
    from runlog.domain import ActivityId
    from runlog.plan.grading import SessionGrade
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


@dataclass(frozen=True, slots=True, kw_only=True)
class Coaching:
    """What the coach modules work out from the plan and the runs."""

    road: Road | None
    projection: Projection | None
    checkpoints: Checkpoints | None
    speeds: tuple[NextSpeed, ...]
    history: tuple[RepSession, ...]
    pacing: Pacing | None
    then_and_now: ThenAndNow | None
    weeks: tuple[TrainingWeek, ...]  # that were run


@dataclass(frozen=True, slots=True, kw_only=True)
class RepRow:
    time: str
    kmh: str
    pace: str
    avg_hr: str
    peak_hr: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RunView:
    """The run that did a session."""

    activity_id: ActivityId
    link: str  # to its own page
    moved_to: date | None  # None when it was run on the planned day
    summary: str
    kmh: str  # of the part the plan is about, as is hr
    hr: str
    compared: tuple[Compared, ...]
    zones: tuple[int, int, int] | None  # percent of the time easy, moderate and hard
    reps: tuple[RepRow, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionView:
    session: PlannedSession
    title: str
    effort: int  # 0 on a rest day, 5 for the hardest work
    length: str  # in the calendar: minutes, or what a test or race is called
    kind: Kind | None  # None on a rest day, as is guide
    work: str  # in the week's list, as are kmh and hr
    kmh: str
    hr: str
    guide: Guide | None
    speed: str  # what the last session of its kind means for the belt
    facts: str
    blocks: tuple[Block, ...]
    status: Status | None  # None on a rest day
    run: RunView | None
    minutes: float | None
    fast: float  # of those, planned at a fast pace
    load: float | None  # what it adds, going by recent sessions of its kind
    eased: SessionView | None = None  # a long run without its faster finish


@dataclass(frozen=True, slots=True, kw_only=True)
class WeekView:
    monday: date
    number: int
    note: str
    done: int
    planned: int
    phase: str | None  # on the first week of one
    hours: str
    minutes: float  # planned, the same as hours
    is_outlined: bool  # its sessions aren't written yet
    days: tuple[SessionView | None, ...]  # Monday to Sunday
    shape: str  # which of the page's tables fits it around days without running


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
class DaysOff:
    """How each week fits around days without running, and what that does to load.

    A table is read by the first weekday still ahead, then by the days that are out, as
    the sum of 1 for Monday, 2 for Tuesday, 4 for Wednesday and so on. An entry has a
    digit for every day of the week: the weekday its session was planned for, or a dot
    for no run. An "e" at the end means the long run goes without its faster finish.
    """

    tables: Mapping[str, tuple[tuple[str, ...], ...]]
    loads: Mapping[str, float]  # by day, where no session below has it
    limit: float  # of the load ratio
    memory_days: int  # how slowly fitness follows the load
    fitness: float  # on race morning, if all goes as planned
    race_eve: date


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanPage:
    title: str
    race_day: date | None
    through: date  # the last day the data covers
    weeks: tuple[WeekView, ...]
    threads: Mapping[Kind, tuple[ThreadStep, ...]]
    before: tuple[Before, ...]
    ladder: Ladder | None
    track: TrackView | None
    progress: ProgressView | None
    work: WorkView | None
    line: LineView | None
    what_if: WhatIf | None
    days_off: DaysOff | None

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


def _bpm(hr: float | None) -> str:
    return f"{hr:.0f}" if hr is not None else "–"


def _speed(pace_s: float | None) -> str:
    return f"{3600 / pace_s:.1f}" if pace_s else "–"


def _rep_rows(run: WorkoutDetail) -> tuple[RepRow, ...]:
    return tuple(
        RepRow(
            time=format_race_time(lap.seconds) if lap.seconds is not None else "–",
            kmh=_speed(lap.pace_s_per_km),
            pace=format_race_time(lap.pace_s_per_km) if lap.pace_s_per_km else "–",
            avg_hr=_bpm(lap.avg_hr),
            peak_hr=_bpm(lap.max_hr),
        )
        for lap in progress.work_reps(run.laps)
    )


def _ran(run: WorkoutDetail, grade: SessionGrade | None) -> tuple[str, str]:
    """Speed and heart rate of the part of a run its plan is about."""
    match grade:
        case RepGrade():
            return _speed(grade.pace_s_per_km), _bpm(grade.peak_hr)
        case SteadyGrade():
            return _speed(grade.pace_s_per_km), _bpm(grade.avg_hr)
        case RaceGrade():
            pace_s = grade.seconds / (grade.distance_m / 1000)
            return _speed(pace_s), _bpm(grade.avg_hr)
        case None:
            return _speed(run.avg_pace_s_per_km), _bpm(run.avg_hr)
        case _:
            assert_never(grade)


def _zones(run: WorkoutDetail) -> tuple[int, int, int] | None:
    if run.easy_pct is None or run.moderate_pct is None or run.hard_pct is None:
        return None
    moderate, hard = round(run.moderate_pct), round(run.hard_pct)
    return 100 - moderate - hard, moderate, hard


def _how_it_went(review: SessionReview, compared: Sequence[Compared]) -> str:
    if review.grade is None:
        return "The laps don't show the planned session."
    judged = [row for row in compared if row.off is not None]
    missed = sum(row.off != "" for row in judged)
    if missed:
        return f"{missed} of {len(judged)} not as planned."
    return "All as planned." if judged else ""


def _run_view(review: SessionReview, needed_s: float | None) -> RunView | None:
    run = review.run
    if run is None:
        return None
    size = [
        *([f"{run.distance_km:.1f} km"] if run.distance_km is not None else []),
        *([format_race_time(run.moving_s)] if run.moving_s is not None else []),
    ]
    kmh, hr = _ran(run, review.grade)
    compared = workout_card.compare(review.session, run, review.grade, needed_s)
    return RunView(
        activity_id=run.activity_id,
        link=activity_page(run.activity_id),
        moved_to=run.day if review.status == "MOVED" else None,
        summary=f"{' in '.join(size)}. {_how_it_went(review, compared)}".strip(),
        kmh=kmh,
        hr=hr,
        compared=compared,
        zones=_zones(run),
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


def _duration(minutes: float) -> str:
    return f"{_hours(minutes)} h" if minutes >= _LONG_MINUTES else f"{minutes:.0f} min"


def _work(
    session: PlannedSession, blocks: Sequence[Block], needed_s: float | None
) -> str:
    """The session in a few words."""
    if session.test_distance_m is not None and needed_s is not None:
        km = session.test_distance_m / 1000
        return f"{km:g} km in {format_race_time(needed_s)}"
    sets = [
        f"{block.times} × {workout_card.length(block.steps[0].seconds)}"
        for block in blocks
        if block.times > 1
    ]
    if sets:
        return " + ".join(sets)
    if session.minutes is None:
        return ""
    if session.finish is None:
        return _duration(session.minutes)
    finish = workout_card.length(session.finish.seconds)
    return f"{_duration(session.minutes)}, last {finish} faster"


def _work_speed(session: PlannedSession, blocks: Sequence[Block]) -> str:
    """The belt speed of the hard part, or of the whole run on an easy day."""
    if session.is_race:
        return _speed(session.pace_low_s)
    sets = [block for block in blocks if block.times > 1]
    tests = [block for block in blocks if block.steps[0].effort == 5]
    work = next(iter([*sets, *tests, *blocks]), None)
    return f"{work.steps[0].kmh:.1f}" if work else ""


def _planned_hr(session: PlannedSession) -> str:
    if session.hr_low is not None:
        return f"{session.hr_low}–{session.hr_high}"
    if session.hr_high is not None:
        return f"≤{session.hr_high}"
    if session.is_rest:
        return ""
    return "max" if session.test_distance_m is not None else "by feel"


def _size(session: PlannedSession, blocks: Sequence[Block]) -> str:
    """How long and how far, or as much of it as the plan says."""
    size: list[str] = []
    if session.minutes is not None:
        size.append(_duration(session.minutes))
    if blocks:
        km = sum(
            block.times * step.seconds * step.kmh / 3600
            for block in blocks
            for step in block.steps
        )
        size.append(f"about {km:.0f} km")
    return f"{', '.join(size)}." if size else ""


def _target(session: PlannedSession, needed_s: float, line: Line) -> str:
    goal = format_race_time(line.target_s)
    if session.is_race:
        return f"The goal is {goal}."
    return f"The line to {goal} asks for {format_race_time(needed_s)}."


def _set_speed(
    session: PlannedSession, speeds: Sequence[NextSpeed]
) -> NextSpeed | None:
    """The speed the last session in a zone set for this one."""
    zone = zone_of(session.kind)
    return next((s for s in speeds if s.zone == zone and s.day <= session.day), None)


def _at_its_range(
    session: PlannedSession, speeds: Sequence[NextSpeed]
) -> PlannedSession:
    """With the faster pace range a test is worth, before that is in the plan."""
    speed = _set_speed(session, speeds)
    if speed is None or speed.proposed is None:
        return session
    fast_s, slow_s = speed.proposed.fast_s, speed.proposed.slow_s
    return replace(session, pace_low_s=fast_s, pace_high_s=slow_s)


def _own_speed(
    session: PlannedSession, schedule: PlanSchedule, speeds: Sequence[NextSpeed]
) -> float | None:
    """The belt speed of a session the zone table's isn't meant for.

    The last session sets one for those after it. The table goes with the pace range the
    plan ends on, so a session from before a new range has the middle of its own.
    """
    if (speed := _set_speed(session, speeds)) is not None:
        return speed.kmh
    zone = zone_of(session.kind)
    fast_s, slow_s = session.pace_low_s, session.pace_high_s
    if zone is None or fast_s is None or slow_s is None:
        return None
    last = [s for s in schedule.sessions if zone_of(s.kind) == zone][-1]
    if (last.pace_low_s, last.pace_high_s) == (fast_s, slow_s):
        return None
    return round(7200 / (fast_s + slow_s), 1)


def _as_run_on(
    session: PlannedSession, schedule: PlanSchedule, speeds: Sequence[NextSpeed]
) -> PlanSchedule:
    """The plan with the belt speed that is right for one session."""
    kmh, zone = _own_speed(session, schedule, speeds), zone_of(session.kind)
    if kmh is None:
        return schedule
    return replace(
        schedule,
        belt_speeds=tuple(
            replace(belt, kmh=kmh) if zone_of(belt.zone) == zone else belt
            for belt in schedule.belt_speeds
        ),
    )


def _speed_advice(
    session: PlannedSession, run: WorkoutDetail | None, speeds: Sequence[NextSpeed]
) -> str:
    """Shown on the session a speed is for, and on the one it comes from."""
    for speed in speeds:
        if session.day == speed.day:
            return progression.describe(speed)
        if run and run.day == speed.ran_on and zone_of(session.kind) == speed.zone:
            return f"{speed.day:%a %-d %b}: {progression.describe(speed)}"
    return ""


def _top_after(
    session: PlannedSession, schedule: PlanSchedule, speeds: Sequence[NextSpeed]
) -> float | None:
    """As fast as the next session in the same zone may be; None after the last one."""
    zone = zone_of(session.kind)
    if zone is None:
        return None
    later = (s for s in schedule.sessions if s.day > session.day)
    after = next((s for s in later if zone_of(s.kind) == zone), None)
    if after is None:
        return None
    band = progression.band_of(_at_its_range(after, speeds))
    return progression.top_kmh(after, band) if band else None


def _eased(
    session: PlannedSession, schedule: PlanSchedule, coaching: Coaching
) -> SessionView | None:
    if session.finish is None:
        return None
    return _session_view(session.without_finish(), None, schedule, coaching)


def _session_view(
    session: PlannedSession,
    review: SessionReview | None,
    schedule: PlanSchedule,
    coaching: Coaching,
) -> SessionView:
    line = coaching.road.line if coaching.road else None
    needed_s, target = None, ""
    if line is not None and session.test_distance_m is not None:
        needed_s = line.seconds(session.day, session.test_distance_m)
        target = _target(session, needed_s, line)
    plan = _as_run_on(session, schedule, coaching.speeds)
    blocks = read_blocks(session, plan, needed_s)
    return SessionView(
        session=session,
        title=_title(session),
        effort=_effort(session, blocks),
        length=_length(session),
        kind=workout_card.kind_of(session, plan),
        work=_work(session, blocks, needed_s),
        kmh=_work_speed(session, blocks),
        hr=_planned_hr(session),
        guide=workout_card.guide(
            session, plan, _top_after(session, schedule, coaching.speeds)
        ),
        speed=_speed_advice(session, review.run if review else None, coaching.speeds),
        facts=" ".join(part for part in (_size(session, blocks), target) if part),
        blocks=blocks,
        status=review.status if review else None,
        run=_run_view(review, needed_s) if review else None,
        minutes=session.minutes,
        fast=training_weeks.planned_fast_minutes(blocks),
        load=None,
        eased=_eased(session, schedule, coaching),
    )


def _roles(days: Iterable[SessionView | None]) -> tuple[days_off.Role | None, ...]:
    return tuple(days_off.role_of(day.session) if day else None for day in days)


def _runs_done(days: Sequence[SessionView | None]) -> dict[int, int]:
    """The sessions a week's runs did, and the weekday each was run on.

    A day shows one run. A second one that day goes to the free day closest to its own.
    """
    ran = sorted(
        (abs(on - planned), planned, on)
        for planned, day in enumerate(days)
        if day is not None and day.run is not None
        for on in [(day.run.moved_to or day.session.day).weekday()]
    )
    done: dict[int, int] = {}
    for _, planned, on in ran:
        nearby = sorted(days_off.WEEK, key=lambda n: abs(n - planned))
        done[planned] = next(n for n in (on, *nearby) if n not in done.values())
    return dict(sorted(done.items()))


def _shape(days: Sequence[SessionView | None]) -> str:
    """Weeks alike in this fit around a day without running in the same way."""
    roles = ",".join(role or "-" for role in _roles(days))
    done = "".join(f";{session}>{day}" for session, day in _runs_done(days).items())
    return roles + done


def _code(arranged: days_off.Arrangement) -> str:
    digits = "".join("." if day is None else str(day) for day in arranged.days)
    return digits + ("e" if arranged.is_long_run_easy else "")


def _table(days: Sequence[SessionView | None]) -> tuple[tuple[str, ...], ...]:
    roles, done = _roles(days), _runs_done(days)
    sets = [[n for n in days_off.WEEK if mask >> n & 1] for mask in range(1 << 7)]
    return tuple(
        tuple(_code(days_off.arrange(roles, out, first, done)) for out in sets)
        for first in days_off.WEEK
    )


def _days_off(
    weeks: Sequence[WeekView], projection: Projection, through: date
) -> DaysOff:
    ahead = {
        week.shape: week.days
        for week in weeks
        if week.monday + _WEEK > through and any(week.days)
    }
    written = {view.session.day for week in weeks for view in week.days if view}
    others = [
        *(day for day in projection.done if day.day > through - 4 * _WEEK),
        *(day for day in projection.planned if day.day not in written),
    ]
    return DaysOff(
        tables={shape: _table(days) for shape, days in ahead.items()},
        loads={f"{day.day}": day.load for day in others},
        limit=projections.RATIO_LIMIT,
        memory_days=analytics.CTL_DAYS,
        fitness=projection.race_morning.fitness,
        race_eve=projection.race_morning.day,
    )


def _weeks(
    schedule: PlanSchedule, views: Mapping[date, SessionView]
) -> tuple[WeekView, ...]:
    outlined = {week.monday: week.minutes for week in schedule.outline}
    phases = {phase.monday: phase.name for phase in schedule.phases}
    notes = {note.monday: note.text for note in schedule.notes}
    weeks: list[WeekView] = []
    for monday in sorted({monday_of(day) for day in views} | outlined.keys()):
        days = tuple(views.get(monday + n * _DAY) for n in range(7))
        written = sum(view.session.minutes or 0.0 for view in days if view)
        minutes = outlined.get(monday, written)
        training = [view for view in days if view and not view.session.is_rest]
        weeks.append(
            WeekView(
                monday=monday,
                number=len(weeks) + 1,
                note=notes.get(monday, ""),
                done=sum(view.run is not None for view in training),
                planned=len(training),
                phase=phases.get(monday),
                hours=_hours(minutes),
                minutes=minutes,
                is_outlined=monday in outlined,
                days=days,
                shape=_shape(days),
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
    coaching: Coaching,
) -> PlanPage:
    """The page's content as of the last day the data covers."""
    by_day = {
        review.session.day: review for week in reviews for review in week.sessions
    }
    road, projection = coaching.road, coaching.projection
    line, points = road.line if road else None, coaching.checkpoints
    compared = coaching.then_and_now
    views = {
        session.day: _session_view(session, by_day.get(session.day), schedule, coaching)
        for session in schedule.sessions
    }
    if projection is not None:
        loads = projections.session_loads(schedule, projection)
        views = {
            day: replace(view, load=loads.get(day, 0.0)) for day, view in views.items()
        }
    weeks = _weeks(schedule, views)
    return PlanPage(
        title=f"Road to {format_race_time(line.target_s)}" if line else "Training plan",
        race_day=schedule.race.day if schedule.race else None,
        through=through,
        weeks=weeks,
        threads=workout_card.threads(schedule),
        before=workout_card.before(coaching.history),
        ladder=(
            checkpoint_page.build(points, line, by_day, coaching.pacing)
            if points and line
            else None
        ),
        track=(
            track_page.build(schedule, road, coaching.speeds, reviews) if road else None
        ),
        progress=(
            progress_page.build(compared, road, points.every[-1].belts, schedule)
            if compared and road and points
            else None
        ),
        work=(
            work_page.build(coaching.weeks, road, compared)
            if compared and road
            else None
        ),
        line=_line_view(road) if road else None,
        what_if=_what_if(projection) if projection else None,
        days_off=_days_off(weeks, projection, through) if projection else None,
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
