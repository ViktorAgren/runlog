"""The belt speed for the next threshold and VO2 session, from how the last one went.

A test sets a zone's pace range. Between tests the speed goes up a step when every rep
was finished with heart rate in the lower half of its own range. It may leave the pace
range that way, as far as what the line to the goal asks for at the next test, and then
comes back a step when heart rate goes over its range. Otherwise it stays. Nothing here
lowers a range: that takes a test, two sessions that missed and the athlete's yes (see
``paces``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, assert_never, get_args

from runlog.coach import paces
from runlog.plan.grading import RepGrade
from runlog.plan.revise import Band, Zone, zone_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from datetime import date

    from runlog.coach.paces import Proposal
    from runlog.coach.rep_sessions import RepSession
    from runlog.coach.road import Line
    from runlog.coach.weekly import SessionReview
    from runlog.domain import ActivityId
    from runlog.plan.schedule import PlannedSession, PlanSchedule

Reason = Literal[
    "ROOM",
    "AT THE TOP",
    "ON TARGET",
    "HEART RATE HIGH",
    "NOT FINISHED",
    "RAN SLOWER",
    "NO HEART RATE",
    "NEW RANGE",
]

STEP_KMH = 0.2


@dataclass(frozen=True, slots=True, kw_only=True)
class NextSpeed:
    """What to set the belt to for the next session in a zone."""

    zone: Zone
    day: date
    kmh: float
    is_past_range: bool  # faster than its pace range, as the line to the goal asks
    reason: Reason
    proposed: Band | None  # the faster range it is from, until that is in the plan
    ran_on: date  # the last session in the zone, which the rest is about
    ran_kmh: float
    peak_hr: float | None
    hr_middle: int  # of the range it was planned at
    hr_high: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Last:
    """The last session in a zone, with what the plan asked of it."""

    ran: RepSession
    grade: RepGrade
    band: Band
    hr_middle: int
    hr_high: int


def _reach_kmh(
    session: PlannedSession, tests: Sequence[date], line: Line
) -> float | None:
    zone = zone_of(session.kind)
    test = next((day for day in tests if day >= session.day), None)
    if zone is None or test is None:
        return None
    return round(paces.belt_kmh(line.vdot(test), zone), 1)


def with_reach(schedule: PlanSchedule, line: Line | None) -> PlanSchedule:
    """The plan with how fast its threshold and VO2 sessions may get.

    A pace range is from the last test, while the line to the goal asks for more every
    week. So the speed may go as far as what the line asks for at the next test.
    """
    if line is None:
        return schedule
    tests = [s.day for s in schedule.sessions if s.test_distance_m is not None]
    return replace(
        schedule,
        sessions=tuple(
            replace(session, reach_kmh=_reach_kmh(session, tests, line))
            for session in schedule.sessions
        ),
    )


def fastest_kmh(fast_s: float) -> float:
    """The fastest belt speed whose pace, to the second, is not faster than this."""
    return math.floor(round(36_000 / (fast_s - 0.5), 6)) / 10


def top_kmh(session: PlannedSession, band: Band) -> float:
    """As fast as a session gets before the next test, in its pace range or past it."""
    return max(fastest_kmh(band.fast_s), session.reach_kmh or 0.0)


def raised(kmh: float, top: float) -> float | None:
    """One step up, or what is left of one; None at the top."""
    return round(min(kmh + STEP_KMH, top), 1) if kmh < top else None


def _eased(kmh: float, band: Band) -> float:
    """One step down, but never further than back into the pace range."""
    in_range = fastest_kmh(band.fast_s)
    return kmh if kmh <= in_range else max(round(kmh - STEP_KMH, 1), in_range)


def band_of(session: PlannedSession) -> Band | None:
    fast_s, slow_s = session.pace_low_s, session.pace_high_s
    if fast_s is None or slow_s is None:
        return None
    return Band(fast_s=round(fast_s), slow_s=round(slow_s))


def _last(
    zone: Zone,
    history: Sequence[RepSession],
    reviews: Mapping[ActivityId, SessionReview],
) -> _Last | None:
    for ran in reversed(history):
        review = reviews.get(ran.activity_id)
        # Other reps than the day asked for say nothing about its range.
        if ran.thread != zone or not review or zone_of(review.session.kind) != zone:
            continue
        band, grade = band_of(review.session), review.grade
        low, high = review.session.hr_low, review.session.hr_high
        if band and isinstance(grade, RepGrade) and low is not None and high:
            return _Last(
                ran=ran,
                grade=grade,
                band=band,
                hr_middle=(low + high) // 2,
                hr_high=high,
            )
    return None


def _after_session(
    last: _Last, ran_kmh: float, band: Band, top: float
) -> tuple[Reason, float]:
    """The speed when the pace range is the one the last session was run in."""
    grade, peak_hr = last.grade, last.ran.peak_hr
    is_high = peak_hr is not None and round(peak_hr) > last.hr_high
    held = min(_eased(ran_kmh, band) if is_high else ran_kmh, top)
    if grade.pace_verdict == "SLOWER":
        return "RAN SLOWER", float(band.belt)
    if grade.is_cut_short:
        return "NOT FINISHED", held
    if peak_hr is None:
        return "NO HEART RATE", ran_kmh
    if is_high:
        return "HEART RATE HIGH", held
    if round(peak_hr) > last.hr_middle:
        return "ON TARGET", ran_kmh
    up = raised(ran_kmh, top)
    return ("AT THE TOP", ran_kmh) if up is None else ("ROOM", up)


def _decide(
    last: _Last, ran_kmh: float, band: Band, top: float
) -> tuple[Reason, float]:
    """The speed for a pace range, which may have moved since the last session."""
    reason, kmh = _after_session(last, ran_kmh, band, top)
    belt, slower_s = float(band.belt), band.middle_s - last.band.middle_s
    if slower_s > 0 or (slower_s < 0 and kmh <= belt):
        return "NEW RANGE", belt
    return reason, kmh


def next_speeds(
    reviews: Iterable[SessionReview],
    history: Sequence[RepSession],
    proposal: Proposal | None,
    through: date,
    today: date,
) -> tuple[NextSpeed, ...]:
    """One for each zone that was trained and still has a session to come.

    A session newer than the data may have been run, so the next one is taken from
    today on. A faster range a test proposes counts at once, a slower one only when it
    is in the plan.
    """
    every = list(reviews)
    done = {r.run.activity_id: r for r in every if r.run is not None}
    to_come = [
        r.session
        for r in every
        if r.status == "OPEN" and not through < r.session.day < today
    ]
    proposed = {
        z.zone: z.proposed
        for z in (proposal.zones if proposal else ())
        if z.move == "FASTER"
    }
    found: list[NextSpeed] = []
    for zone in get_args(Zone):
        session = next((s for s in to_come if zone_of(s.kind) == zone), None)
        last = _last(zone, history, done)
        planned = band_of(session) if session else None
        if session is None or last is None or planned is None:
            continue
        ran_kmh = round(3600 / last.grade.pace_s_per_km, 1)
        band = proposed.get(zone, planned)
        top = top_kmh(session, band)
        reason, kmh = _decide(last, ran_kmh, band, top)
        found.append(
            NextSpeed(
                zone=zone,
                day=session.day,
                kmh=kmh,
                is_past_range=fastest_kmh(band.fast_s) < kmh <= top,
                reason=reason,
                proposed=proposed.get(zone),
                ran_on=last.ran.day,
                ran_kmh=ran_kmh,
                peak_hr=last.ran.peak_hr,
                hr_middle=last.hr_middle,
                hr_high=last.hr_high,
            )
        )
    return tuple(found)


def _why(speed: NextSpeed) -> str:
    ran_on = f"{speed.ran_on:%-d %b}"
    match speed.reason:
        case "ROOM":
            return (
                f"Every rep on {ran_on} was finished with heart rate at "
                f"{speed.hr_middle} or lower, so there's room."
            )
        case "AT THE TOP":
            return (
                f"Heart rate on {ran_on} left room, but this is as fast as it goes "
                "until the next test."
            )
        case "ON TARGET":
            return f"Heart rate reached {speed.peak_hr:.0f} on {ran_on}, on target."
        case "HEART RATE HIGH":
            return f"Heart rate went over {speed.hr_high} on {ran_on}."
        case "NOT FINISHED":
            return f"Not every rep on {ran_on} was run in full, so do that first."
        case "RAN SLOWER":
            return (
                f"You ran slower than planned on {ran_on}, so this is the middle of "
                "your pace range."
            )
        case "NO HEART RATE":
            return f"There is no usable heart rate from {ran_on} to go by."
        case "NEW RANGE":
            return "Your pace range has changed, and this is its middle."
        case _:
            assert_never(speed.reason)


def describe(speed: NextSpeed) -> str:
    """The speed, how it compares with the last session, and why."""
    change = "the same as last time"
    if speed.kmh != speed.ran_kmh:
        way = "up" if speed.kmh > speed.ran_kmh else "down"
        change = f"{way} from {speed.ran_kmh:.1f}"
    told = f"{speed.kmh:.1f} km/h, {change}. {_why(speed)}"
    if speed.is_past_range:
        still = "still " if speed.kmh < speed.ran_kmh else ""
        told += (
            f" That's {still}faster than your pace range, so that you keep up with the "
            "line to your goal."
        )
    if speed.proposed is None:
        return told
    return (
        f"{told} Since your last test your pace range is "
        f"{'–'.join(speed.proposed.paces)}/km. Put that in the plan with: "
        "runlog paces --apply"
    )
