"""Unit tests for grading a run against its planned session."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from runlog.analyze.analytics import EffortRecord
from runlog.domain import ActivityId
from runlog.plan import grading
from runlog.plan.grading import FinishGrade, RaceGrade, RepGrade, SteadyGrade
from runlog.plan.progress import LapSplit, WorkoutDetail
from runlog.plan.schedule import PlannedSession

_DAY = date(2026, 7, 16)
_THRESHOLD = "WU 15 min + 3×[6 min T · 90 s jog] + CD 10 min · ~50 min"


def _session(
    description: str,
    pace: tuple[float | None, float | None],
    hr: tuple[int | None, int | None],
) -> PlannedSession:
    return PlannedSession(
        day=_DAY,
        weekday="Thu",
        kind="Session",
        pace_low_s=pace[0],
        pace_high_s=pace[1],
        hr_low=hr[0],
        hr_high=hr[1],
        pace_text="",
        hr_text="",
        description=description,
        is_rest=False,
        is_race=False,
    )


def _detail(
    laps: tuple[LapSplit, ...] = (),
    pace: float | None = 340.0,
    avg_hr: float | None = 145.0,
    max_hr: float | None = 178.0,
) -> WorkoutDetail:
    return WorkoutDetail(
        activity_id=ActivityId(1),
        day=_DAY,
        weekday="Thu",
        kind="Run",
        distance_km=10.0,
        moving_s=3400,
        avg_pace_s_per_km=pace,
        avg_hr=avg_hr,
        max_hr=max_hr,
        easy_pct=None,
        moderate_pct=None,
        hard_pct=None,
        gap_pace_s_per_km=None,
        negative_split_pct=None,
        elevation_gain_m=None,
        laps=laps,
    )


def _lap(
    seconds: int,
    metres: float,
    hr: float | None = None,
    peak: float | None = None,
) -> LapSplit:
    return LapSplit(
        index=0,
        seconds=seconds,
        distance_m=metres,
        pace_s_per_km=seconds / metres * 1000 if metres else None,
        avg_hr=hr,
        max_hr=peak,
    )


_WARM_UP = _lap(900, 2500.0, 130.0, 140.0)
_JOG = _lap(90, 200.0, 150.0, 172.0)
_COOL_DOWN = _lap(600, 1300.0, 135.0, 150.0)


def test_grade_judges_the_reps_and_not_the_whole_run() -> None:
    # 5:00/km reps inside a run that averages 5:40/km.
    laps = (
        _WARM_UP,
        _lap(360, 1200.0, 160.0, 169.0),
        _JOG,
        _lap(360, 1200.0, 164.0, 173.0),
        _JOG,
        _lap(180, 600.0, 165.0, 172.0),  # cut short
        _JOG,
        _lap(300, 0.0, 150.0, 165.0),  # untracked 30 s reps
        _COOL_DOWN,
    )
    result = grading.grade(
        _session(_THRESHOLD, (295.0, 305.0), (168, 178)), _detail(laps)
    )
    assert result == RepGrade(
        planned=3,
        full=2,
        paces=(300.0, 300.0, 300.0),
        pace_s_per_km=300.0,
        pace_verdict="IN BAND",
        peak_hr=173.0,
        hr_verdict="IN BAND",
    )


def test_grade_counts_every_rep_when_the_plan_gives_no_set() -> None:
    laps = (_WARM_UP, _lap(240, 1000.0), _JOG, _lap(240, 1000.0), _COOL_DOWN)
    result = grading.grade(
        _session("60 min easy", (330.0, 370.0), (None, 150)), _detail(laps)
    )
    assert result == RepGrade(
        planned=None,
        full=2,
        paces=(240.0, 240.0),
        pace_s_per_km=240.0,
        pace_verdict="FASTER",
        peak_hr=None,
        hr_verdict=None,
    )


@pytest.mark.parametrize(
    ("kmh", "expected"),
    [
        pytest.param(12.0, "IN BAND", id="in its range"),
        pytest.param(12.8, "WITHIN REACH", id="past the range"),
        pytest.param(13.04, "WITHIN REACH", id="at the reach, as a belt shows it"),
        pytest.param(13.06, "FASTER", id="past the reach too"),
        pytest.param(11.0, "SLOWER", id="under the range"),
    ],
)
def test_grade_lets_reps_go_as_fast_as_the_session_may_get(
    kmh: float, expected: grading.PaceVerdict
) -> None:
    session = _session(_THRESHOLD, (295.0, 305.0), (165, 175))
    rep = _lap(360, 100 * kmh)
    graded = grading.grade(
        replace(session, reach_kmh=13.0), _detail((_WARM_UP, rep, _JOG, rep))
    )
    assert isinstance(graded, RepGrade)
    assert graded.pace_verdict == expected


def test_grade_none_when_the_laps_hold_no_planned_reps() -> None:
    session = _session(_THRESHOLD, (295.0, 305.0), (168, 178))
    assert grading.grade(session, _detail()) is None


@pytest.mark.parametrize(
    ("efforts", "expected"),
    [
        (
            (
                EffortRecord("5k", 5000.0, 1290.0, _DAY, avg_hr=176.0),
                EffortRecord("10k", 10000.0, 2600.0, _DAY, avg_hr=178.0),
            ),
            RaceGrade(distance_m=10000.0, seconds=2600.0, avg_hr=178.0),
        ),
        ((EffortRecord("5k", 5000.0, 1290.0, _DAY, avg_hr=176.0),), None),  # cut short
    ],
)
def test_grade_judges_a_time_trial_by_its_time(
    efforts: tuple[EffortRecord, ...], expected: RaceGrade | None
) -> None:
    session = replace(
        _session("WU 12 min → TT → CD 12 min", (None, None), (None, None)),
        kind="10k CHECKPOINT (TM)",
    )
    laps = (_lap(720, 2000.0), _lap(2600, 10000.0), _lap(720, 1800.0))
    assert grading.grade(session, replace(_detail(laps), efforts=efforts)) == expected


def test_grade_none_when_nothing_steady_was_run() -> None:
    # A time trial between a warm-up and a cool-down is neither steady nor reps.
    laps = (_WARM_UP, _lap(1250, 5000.0, 172.0, 180.0), _COOL_DOWN)
    session = _session("60 min", (330.0, 370.0), (None, 150))
    assert grading.grade(session, _detail(laps)) is None


def test_grade_separates_a_long_runs_finish_from_its_steady_part() -> None:
    laps = (
        _lap(3600, 10000.0, 140.0, 148.0),
        _lap(1800, 5000.0, 146.0, 152.0),
        _lap(900, 3000.0, 163.0, 167.0),
        _lap(300, 700.0, 140.0, 160.0),  # walk-off
    )
    session = _session(
        "1:45; last 15 min @ Marathon 4:55–5:10/km", (330.0, 370.0), (None, 150)
    )
    assert grading.grade(session, _detail(laps)) == SteadyGrade(
        pace_s_per_km=360.0,
        pace_verdict="IN BAND",
        avg_hr=142.0,
        peak_hr=152.0,
        hr_verdict="UNDER CAP ON AVERAGE",
        finish=FinishGrade(
            seconds=900.0, pace_s_per_km=300.0, pace_verdict="IN BAND", avg_hr=163.0
        ),
    )


def test_grade_uses_the_run_averages_without_laps() -> None:
    session = _session("60 min", (330.0, 370.0), (None, 150))
    detail = _detail(pace=370.4, avg_hr=140.0, max_hr=149.0)
    assert grading.grade(session, detail) == SteadyGrade(
        pace_s_per_km=370.4,
        pace_verdict="IN BAND",  # 6:10.4 reads as 6:10, the slow bound
        avg_hr=140.0,
        peak_hr=149.0,
        hr_verdict="UNDER CAP",
        finish=None,
    )


@pytest.mark.parametrize(
    ("pace", "band", "expected"),
    [
        (294.4, (295.0, 305.0), "FASTER"),
        (294.6, (295.0, 305.0), "IN BAND"),
        (305.6, (295.0, 305.0), "SLOWER"),
        (244.0, (240.0, 240.0), "IN BAND"),  # one target allows 2% either way
        (235.0, (240.0, 240.0), "FASTER"),
        (246.0, (240.0, 240.0), "SLOWER"),
        (300.0, (None, None), None),
        (None, (295.0, 305.0), None),
    ],
)
def test_pace_verdict(
    pace: float | None,
    band: tuple[float | None, float | None],
    expected: grading.PaceVerdict | None,
) -> None:
    assert grading.pace_verdict(pace, *band) == expected


@pytest.mark.parametrize(
    ("typical", "peak", "band", "expected"),
    [
        (171.0, 171.0, (168, 178), "IN BAND"),
        (166.0, 166.0, (168, 178), "BELOW BAND"),
        (180.0, 180.0, (168, 178), "ABOVE BAND"),
        (144.0, 150.4, (None, 150), "UNDER CAP"),
        (144.0, 162.0, (None, 150), "UNDER CAP ON AVERAGE"),
        (151.0, 162.0, (None, 150), "OVER CAP"),
        (144.0, None, (None, 150), "UNDER CAP ON AVERAGE"),
        (None, None, (None, 150), None),
        (171.0, 171.0, (None, None), None),
    ],
)
def test_hr_verdict(
    typical: float | None,
    peak: float | None,
    band: tuple[int | None, int | None],
    expected: grading.HrVerdict | None,
) -> None:
    assert grading.hr_verdict(typical, peak, *band) == expected
