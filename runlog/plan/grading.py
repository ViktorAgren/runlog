"""Grade a run against the session the plan asked for.

Judges the part of a run the plan's bands are about: the work reps of an interval
session, or the steady part and the faster finish of an easy or long run. The
whole-run average is never held against a band when laps show more, because a
warm-up and the jogs between reps pull it far from the work. Laps under 200 m and
laps without a distance (strides, 30 s reps, an untracked belt) are left out.

Pure: takes the parsed plan and the loaded run, touches neither database nor clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from runlog.analyze import analytics
from runlog.plan import progress

if TYPE_CHECKING:
    from collections.abc import Sequence

    from runlog.plan.progress import LapSplit, WorkoutDetail
    from runlog.plan.schedule import PlannedSession

# Within reach is faster than the band, but no faster than training may get to before
# the next test.
PaceVerdict = Literal["IN BAND", "WITHIN REACH", "FASTER", "SLOWER"]
HrVerdict = Literal[
    "IN BAND",
    "BELOW BAND",
    "ABOVE BAND",
    "UNDER CAP",
    "UNDER CAP ON AVERAGE",
    "OVER CAP",
]

# A rep stopped more than a tenth early was not the rep the plan asked for.
_FULL_REP = 0.9
# Room around a single target pace, which no belt or watch hits exactly.
_TARGET_TOLERANCE = 0.02


@dataclass(frozen=True, slots=True, kw_only=True)
class RepGrade:
    """The work reps of an interval session."""

    planned: int | None  # None when the plan spells out no rep set
    full: int  # reps run for their planned length
    paces: tuple[float, ...]  # s/km of every rep, in order
    pace_s_per_km: float
    pace_verdict: PaceVerdict | None
    peak_hr: float | None  # highest heart rate inside any rep
    hr_verdict: HrVerdict | None

    @property
    def is_cut_short(self) -> bool:
        return self.planned is not None and self.full < self.planned


@dataclass(frozen=True, slots=True, kw_only=True)
class FinishGrade:
    """The faster closing stretch of a long run."""

    seconds: float
    pace_s_per_km: float
    pace_verdict: PaceVerdict | None
    avg_hr: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SteadyGrade:
    """The steady running of an easy or long run."""

    pace_s_per_km: float | None
    pace_verdict: PaceVerdict | None
    avg_hr: float | None
    peak_hr: float | None
    hr_verdict: HrVerdict | None
    finish: FinishGrade | None


@dataclass(frozen=True, slots=True, kw_only=True)
class RaceGrade:
    """A race or time trial, which only its time can judge."""

    distance_m: float
    seconds: float
    avg_hr: float | None


SessionGrade = RepGrade | SteadyGrade | RaceGrade


def pace_verdict(
    pace_s: float | None, low_s: float | None, high_s: float | None
) -> PaceVerdict | None:
    """Pace against a planned band, compared at the second it is displayed at."""
    if pace_s is None or low_s is None or high_s is None:
        return None
    if low_s == high_s:
        low_s, high_s = (
            low_s * (1 - _TARGET_TOLERANCE),
            high_s * (1 + _TARGET_TOLERANCE),
        )
    shown = round(pace_s)
    if shown < low_s:
        return "FASTER"
    return "SLOWER" if shown > high_s else "IN BAND"


def hr_verdict(
    typical: float | None, peak: float | None, low: int | None, high: int | None
) -> HrVerdict | None:
    """Heart rate against a planned band, or against a cap when ``low`` is None."""
    if typical is None or high is None:
        return None
    shown = round(typical)
    if low is None:
        if shown > high:
            return "OVER CAP"
        within = peak is not None and round(peak) <= high
        return "UNDER CAP" if within else "UNDER CAP ON AVERAGE"
    if shown > high:
        return "ABOVE BAND"
    return "BELOW BAND" if shown < low else "IN BAND"


@dataclass(frozen=True, slots=True, kw_only=True)
class _Stretch:
    seconds: float
    pace_s_per_km: float
    avg_hr: float | None
    peak_hr: float | None


def _measure(laps: Sequence[LapSplit]) -> _Stretch | None:
    """Laps taken together as one stretch of running."""
    paced = [
        (lap.distance_m, lap.pace_s_per_km, lap)
        for lap in laps
        if lap.pace_s_per_km is not None
        and lap.distance_m is not None
        and lap.distance_m >= progress.MIN_REP_M
    ]
    if not paced:
        return None
    metres = sum(distance for distance, _pace, _lap in paced)
    # From pace rather than elapsed time, so pauses are left out.
    seconds = sum(distance * pace / 1000 for distance, pace, _lap in paced)
    measured = [
        (distance * pace, lap.avg_hr)
        for distance, pace, lap in paced
        if lap.avg_hr is not None
    ]
    weight = sum(share for share, _hr in measured)
    peaks = [lap.max_hr for _distance, _pace, lap in paced if lap.max_hr is not None]
    return _Stretch(
        seconds=seconds,
        pace_s_per_km=seconds / metres * 1000,
        avg_hr=sum(share * hr for share, hr in measured) / weight if weight else None,
        peak_hr=max(peaks, default=None),
    )


def _rep_pace_verdict(session: PlannedSession, pace_s: float) -> PaceVerdict | None:
    verdict = pace_verdict(pace_s, session.pace_low_s, session.pace_high_s)
    reach_kmh, ran_kmh = session.reach_kmh, round(3600 / pace_s, 1)
    if verdict == "FASTER" and reach_kmh is not None and ran_kmh <= reach_kmh:
        return "WITHIN REACH"
    return verdict


def _grade_reps(session: PlannedSession, reps: Sequence[LapSplit]) -> RepGrade | None:
    work = _measure(reps)
    if work is None:
        return None
    rep_set = session.rep_set
    shortest = rep_set.seconds * _FULL_REP if rep_set else 0.0
    return RepGrade(
        planned=rep_set.count if rep_set else None,
        full=sum(1 for lap in reps if (lap.seconds or 0) >= shortest),
        paces=tuple(lap.pace_s_per_km for lap in reps if lap.pace_s_per_km is not None),
        pace_s_per_km=work.pace_s_per_km,
        pace_verdict=_rep_pace_verdict(session, work.pace_s_per_km),
        peak_hr=work.peak_hr,
        # A rep band says where heart rate should build to, so the peak is held to it.
        hr_verdict=hr_verdict(
            work.peak_hr, work.peak_hr, session.hr_low, session.hr_high
        ),
    )


def _grade_finish(
    session: PlannedSession, laps: Sequence[LapSplit], steady_pace_s: float
) -> FinishGrade | None:
    planned = session.finish
    finish = _measure(
        [lap for lap in laps if lap.pace_s_per_km and lap.pace_s_per_km < steady_pace_s]
    )
    if planned is None or finish is None:
        return None
    return FinishGrade(
        seconds=finish.seconds,
        pace_s_per_km=finish.pace_s_per_km,
        pace_verdict=pace_verdict(
            finish.pace_s_per_km, planned.pace_low_s, planned.pace_high_s
        ),
        avg_hr=finish.avg_hr,
    )


def _grade_steady(session: PlannedSession, detail: WorkoutDetail) -> SteadyGrade | None:
    laps = detail.laps
    pace_s, avg_hr, peak_hr = detail.avg_pace_s_per_km, detail.avg_hr, detail.max_hr
    finish = None
    if not analytics.measured_whole(laps):
        stretch = analytics.steady_stretch(laps)
        steady = _measure(laps[stretch.start : stretch.stop]) if stretch else None
        if stretch is None or steady is None:
            return None
        pace_s, avg_hr, peak_hr = steady.pace_s_per_km, steady.avg_hr, steady.peak_hr
        finish = _grade_finish(session, laps[stretch.stop :], pace_s)
    return SteadyGrade(
        pace_s_per_km=pace_s,
        pace_verdict=pace_verdict(pace_s, session.pace_low_s, session.pace_high_s),
        avg_hr=avg_hr,
        peak_hr=peak_hr,
        hr_verdict=hr_verdict(avg_hr, peak_hr, session.hr_low, session.hr_high),
        finish=finish,
    )


def _grade_race(distance_m: float, detail: WorkoutDetail) -> RaceGrade | None:
    effort = next((e for e in detail.efforts if e.distance_m == distance_m), None)
    if effort is None:
        return None
    return RaceGrade(
        distance_m=distance_m, seconds=effort.seconds, avg_hr=effort.avg_hr
    )


def grade(session: PlannedSession, detail: WorkoutDetail) -> SessionGrade | None:
    """How a run measured up; None when it doesn't show what was planned."""
    if session.test_distance_m is not None:
        return _grade_race(session.test_distance_m, detail)
    reps = progress.work_reps(detail.laps)
    if reps:
        return _grade_reps(session, reps)
    if session.rep_set is not None:
        return None
    return _grade_steady(session, detail)
