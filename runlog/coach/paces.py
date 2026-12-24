"""New training paces after a race or time trial, for the athlete to approve.

Only threshold and VO2 are led by pace. A test gives each a band from its VDOT, but
the last sessions decide whether to take it: a faster band waits while a recent session
didn't go to plan, and a slower one needs two of them. A band held in training is not
too fast, whatever a single test says.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from runlog.analyze.forecast import format_race_time
from runlog.plan import adherence, grading, targets
from runlog.plan.grading import RepGrade
from runlog.plan.revise import Band, BandChange, Zone, zone_of

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import date

    from runlog.analyze.race import RaceTest
    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.schedule import PlannedSession, PlanSchedule

Move = Literal["FASTER", "SLOWER", "STAYS"]

_TABLE_NAMES: dict[Zone, str] = {"Threshold": "Threshold", "VO2": "Interval"}
# A tenth of a km/h, the smallest step on a belt, is about two seconds per km here.
_BELT_STEP_S = 2.0
_RECENT = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class Attempt:
    """A session in a zone, as it was run."""

    day: date
    grade: RepGrade

    @property
    def shortfall(self) -> str | None:
        """How the session missed what was planned; None when it went to plan."""
        planned, full = self.grade.planned, self.grade.full
        if planned is not None and full < planned:
            return f"{full} of {planned} full reps"
        if self.grade.pace_verdict == "SLOWER":
            return "slower than the band"
        if self.grade.hr_verdict == "ABOVE BAND":
            return "heart rate above the band"
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class ZonePaces:
    zone: Zone
    now: Band
    worth: Band  # what the test alone says
    move: Move
    recent: tuple[Attempt, ...]  # the last two sessions, by day
    first_day: date  # next session in the zone

    @property
    def proposed(self) -> Band:
        return self.now if self.move == "STAYS" else self.worth


@dataclass(frozen=True, slots=True, kw_only=True)
class Proposal:
    test: RaceTest
    peak_hr: float | None  # on the day of the test
    zones: tuple[ZonePaces, ...]


def zone_paces(vdot: float, zone: Zone) -> tuple[float, float]:
    """The fast and slow end, in seconds per km, that go with a race fitness."""
    return targets.training_paces(vdot)[_TABLE_NAMES[zone]]


def belt_kmh(vdot: float, zone: Zone) -> float:
    """The belt speed for the middle of that range."""
    return 3600 / statistics.fmean(zone_paces(vdot, zone))


def _worth(vdot: float, zone: Zone) -> Band:
    fast_s, slow_s = zone_paces(vdot, zone)
    return Band(fast_s=round(fast_s), slow_s=round(slow_s))


def _move(now: Band, worth: Band, recent: Sequence[Attempt]) -> Move:
    gain_s = now.middle_s - worth.middle_s
    missed = [attempt for attempt in recent if attempt.shortfall]
    if gain_s >= _BELT_STEP_S and not missed:
        return "FASTER"
    if gain_s <= -_BELT_STEP_S and len(missed) == _RECENT:
        return "SLOWER"
    return "STAYS"


def _attempts(
    zone: Zone,
    sessions: Sequence[PlannedSession],
    done: Mapping[date, WorkoutDetail],
) -> tuple[Attempt, ...]:
    graded = (
        (done[s.day].day, grading.grade(s, done[s.day]))
        for s in sessions
        if zone_of(s.kind) == zone and s.day in done
    )
    attempts = [Attempt(day=d, grade=g) for d, g in graded if isinstance(g, RepGrade)]
    # One that went wrong at a faster speed than the band says nothing about the band.
    telling = [
        attempt
        for attempt in attempts
        if attempt.shortfall is None
        or attempt.grade.pace_verdict not in ("WITHIN REACH", "FASTER")
    ]
    return tuple(sorted(telling, key=lambda attempt: attempt.day)[-_RECENT:])


def _zone_paces(
    zone: Zone,
    vdot: float,
    recent: tuple[Attempt, ...],
    ahead: Sequence[PlannedSession],
) -> ZonePaces | None:
    """One zone's band after the test; None when no session in it lies ahead."""
    for session in ahead:
        fast_s, slow_s = session.pace_low_s, session.pace_high_s
        if zone_of(session.kind) != zone or fast_s is None or slow_s is None:
            continue
        now, worth = Band(fast_s=round(fast_s), slow_s=round(slow_s)), _worth(
            vdot, zone
        )
        return ZonePaces(
            zone=zone,
            now=now,
            worth=worth,
            move=_move(now, worth, recent),
            recent=recent,
            first_day=session.day,
        )
    return None


def propose(
    schedule: PlanSchedule,
    tests: Sequence[RaceTest],
    workouts: Sequence[WorkoutDetail],
    today: date,
) -> Proposal | None:
    """What the last test since the plan began means for the sessions still ahead.

    None until there is such a test.
    """
    inside = [t for t in tests if schedule.sessions[0].day <= t.effort.when <= today]
    if not inside:
        return None
    test = inside[-1]
    due = [session for session in schedule.sessions if session.day <= today]
    done = adherence.match_runs(due, workouts)
    ahead = [s for s in schedule.sessions if s.day >= today and s.day not in done]
    zones = (
        _zone_paces(zone, test.vdot, _attempts(zone, due, done), ahead)
        for zone in get_args(Zone)
    )
    peaks = [w.max_hr for w in workouts if w.day == test.effort.when and w.max_hr]
    return Proposal(
        test=test,
        peak_hr=max(peaks, default=None),
        zones=tuple(zone for zone in zones if zone is not None),
    )


def changes(proposal: Proposal) -> list[BandChange]:
    """The bands that would move, ready to be put into the plan."""
    return [
        BandChange(zone=z.zone, old=z.now, new=z.proposed, first_day=z.first_day)
        for z in proposal.zones
        if z.move != "STAYS"
    ]


def waiting(schedule: PlanSchedule, today: date) -> str:
    """Why there is no proposal yet, and which test will bring one."""
    text = (
        "No race or time trial since the plan began on "
        f"{schedule.sessions[0].day:%-d %b}, so your paces stay."
    )
    for session in schedule.sessions:
        if session.test_distance_m is not None and session.day >= today:
            km = session.test_distance_m / 1000
            return f"{text} Next: {km:g}k on {session.day:%a %-d %b}."
    return text


def title(proposal: Proposal) -> str:
    effort = proposal.test.effort
    return f"Your paces after the {effort.label} on {effort.when:%-d %b}"


def reason(proposal: Proposal) -> str:
    """The test a plan's revision note refers to, with its result."""
    effort = proposal.test.effort
    return (
        f"the {effort.label} on {effort.when:%-d %b} "
        f"({format_race_time(effort.seconds)})"
    )


def how_to_apply(proposal: Proposal) -> str | None:
    """The command that puts the new bands in the plan; None when none move."""
    days = [change.first_day for change in changes(proposal)]
    if not days:
        return None
    return f"Put them in the plan from {min(days):%a %-d %b} with: runlog paces --apply"


def _listed(attempts: Sequence[Attempt]) -> str:
    """What was run in each session, to show what the proposal rests on."""
    return "; ".join(
        f"{a.day:%-d %b} at {format_race_time(a.grade.pace_s_per_km)}/km"
        + (f", peak HR {a.grade.peak_hr:.0f}" if a.grade.peak_hr else "")
        for a in attempts
    )


def _missed(attempts: Sequence[Attempt]) -> str:
    return ", ".join(f"{a.day:%-d %b} ({a.shortfall})" for a in attempts if a.shortfall)


def _why_it_stays(z: ZonePaces, label: str) -> str:
    worth = f"{'–'.join(z.worth.paces)}/km"
    gain_s = z.now.middle_s - z.worth.middle_s
    if abs(gain_s) < _BELT_STEP_S:
        return f"Your {label} is worth {worth}, which confirms it."
    if gain_s > 0:
        return (
            f"Your {label} is worth {worth}, but a recent session didn't go to plan: "
            f"{_missed(z.recent)}. Move up after one that does."
        )
    held = [attempt for attempt in z.recent if not attempt.shortfall]
    if held:
        return (
            f"Your {label} alone is worth {worth}, but you held this band in "
            f"training: {_listed(held)}. What you hold decides."
        )
    return (
        f"Your {label} alone is worth {worth}, but it takes two sessions that didn't "
        "go to plan to lower a band."
    )


def _zone_sentence(z: ZonePaces, label: str) -> str:
    now = "–".join(z.now.paces)
    if z.move == "STAYS":
        return f"{z.zone}: {now}/km stays. {_why_it_stays(z, label)}"
    new = z.proposed
    text = (
        f"{z.zone}: {now} → {'–'.join(new.paces)}/km ({'–'.join(new.speeds)} km/h, "
        f"belt {new.belt}). Your {label} is worth that"
    )
    if z.move == "SLOWER":
        return (
            f"{text}, and your last two sessions didn't go to plan: "
            f"{_missed(z.recent)}."
        )
    if z.recent:
        sessions = "session" if len(z.recent) == 1 else "sessions"
        return f"{text}, and your last {sessions} went to plan: {_listed(z.recent)}."
    return f"{text}."


def _heart_sentence(peak_hr: float, hr_max: float) -> str:
    if peak_hr <= hr_max:
        return (
            f"Heart-rate bands stay: they are built on a maximum of {hr_max:.0f}, and "
            f"this test peaked at {peak_hr:.0f}."
        )
    return (
        f"This test peaked at {peak_hr:.0f}, above the maximum of {hr_max:.0f} your "
        "heart-rate bands are built on. Unless that was a sensor spike, set hr_max = "
        f"{peak_hr:.0f} in athlete.toml; the plan's bands then sit about "
        f"{peak_hr - hr_max:.0f} bpm too low."
    )


def describe(proposal: Proposal, hr_max: float | None) -> list[str]:
    """What moves, what stays, and what each decision rests on."""
    label = proposal.test.effort.label
    lines = [_zone_sentence(zone, label) for zone in proposal.zones]
    if proposal.peak_hr is not None and hr_max is not None:
        lines.append(_heart_sentence(proposal.peak_hr, hr_max))
    return lines
