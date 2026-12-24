"""Whether training speeds keep up with the line to the goal, for the plan's page.

Pure formatting. The page works out the speeds of the sessions ahead itself, because
they change with how many of them go well and with the days off that are picked there.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, get_args

from runlog.coach import paces, progression
from runlog.plan.grading import RepGrade
from runlog.plan.revise import Zone, zone_of

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from runlog.coach.progression import NextSpeed
    from runlog.coach.road import Line, Road
    from runlog.coach.weekly import WeekReview
    from runlog.plan.schedule import PlanSchedule

_WEEK = timedelta(weeks=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionAhead:
    day: date
    asked_kmh: float  # by the line, that day
    top_kmh: float  # as fast as it may get by then


@dataclass(frozen=True, slots=True, kw_only=True)
class ZoneTrack:
    zone: Zone
    room_hr: int  # with heart rate this low through every rep, the next one is faster
    cut_short: tuple[date, ...]  # when a planned session was run without every rep
    next_kmh: float
    line: tuple[tuple[date, float], ...]  # once a week, and on race day
    ahead: tuple[SessionAhead, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackView:
    zones: tuple[ZoneTrack, ...]
    step_kmh: float
    until: date  # the test the sessions ahead lead up to


def _every_week(line: Line) -> list[date]:
    first = line.start.effort.when
    weeks = (line.race_day - first).days // 7
    return sorted({*(first + n * _WEEK for n in range(weeks + 1)), line.race_day})


def _ahead(
    schedule: PlanSchedule, line: Line, speed: NextSpeed, until: date
) -> tuple[SessionAhead, ...]:
    return tuple(
        SessionAhead(
            day=session.day,
            asked_kmh=round(paces.belt_kmh(line.vdot(session.day), speed.zone), 1),
            top_kmh=progression.top_kmh(session, speed.proposed or band),
        )
        for session in schedule.sessions
        if zone_of(session.kind) == speed.zone
        and speed.day <= session.day < until
        and (band := progression.band_of(session)) is not None
    )


def _cut_short(weeks: Sequence[WeekReview], zone: Zone) -> tuple[date, ...]:
    return tuple(
        review.run.day
        for week in weeks
        for review in week.sessions
        if zone_of(review.session.kind) == zone
        and review.run is not None
        and isinstance(review.grade, RepGrade)
        and review.grade.is_cut_short
    )


def build(
    schedule: PlanSchedule,
    road: Road,
    speeds: Sequence[NextSpeed],
    weeks: Sequence[WeekReview],
) -> TrackView | None:
    """None once there is no test or no session with a speed left."""
    if not road.ahead or not speeds:
        return None
    # The goal race takes over once every test before it has been run.
    until, line = road.ahead[-2:][0].day, road.line
    return TrackView(
        zones=tuple(
            ZoneTrack(
                zone=zone,
                room_hr=speed.hr_middle,
                cut_short=_cut_short(weeks, zone),
                next_kmh=speed.kmh,
                line=tuple(
                    (day, paces.belt_kmh(line.vdot(day), zone))
                    for day in _every_week(line)
                ),
                ahead=_ahead(schedule, line, speed, until),
            )
            for zone in get_args(Zone)
            for speed in speeds
            if speed.zone == zone
        ),
        step_kmh=progression.STEP_KMH,
        until=until,
    )
