"""Unit tests for laying the plan out as a page of its own."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from runlog.analyze import plan_page
from runlog.analyze.plan_page import (
    LineView,
    Mark,
    PlanPage,
    RepRow,
    RunView,
    SessionView,
    WeekView,
)
from runlog.analyze.streams import StreamSample
from runlog.analyze.test_road_page import build_road
from runlog.coach import weekly
from runlog.coach.projection import Projection, TrainingDay
from runlog.coach.road import Road
from runlog.coach.test_projection import LONGER_PLAN, projected
from runlog.coach.weekly import SessionReview, WeekReview
from runlog.domain import ActivityId
from runlog.plan.grading import (
    FinishGrade,
    RaceGrade,
    RepGrade,
    SessionGrade,
    SteadyGrade,
)
from runlog.plan.progress import WorkoutDetail
from runlog.plan.schedule import PlanSchedule, parse_schedule
from runlog.plan.steps import Block, Step
from runlog.plan.test_grading import _detail, _lap

_PLAN = """# Plan 2026-07-13
| Recovery | 6:20–7:00/km | 8.6–9.5 km/h · **set 9.0** | ≤130 |
| Easy | 5:30–6:10/km | 9.7–10.9 km/h · **set 10.0** | ≤150 |
| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · **set 12.6** | 165–175 |
| 1 · Build | 1 | Jul 13 – Jul 19 | hard | ~3:00 |
| 2 · Taper | 2–3 | Jul 20 – Aug 2 | easy | ~2:30 |
| Jul 13 | Mon | Recovery | 6:20–7:00/km | ≤130 | 35 min |
| Jul 14 | Tue | Threshold | 4:40–4:50/km | 165–175 | \
WU 15 min + 3×[8 min T · 90 s jog] + CD 10 min · ~55 min |
| Jul 17 | Fri | Rest | — | — | Full rest |
| Jul 19 | Sun | Long | 5:30–6:10/km | ≤150 | \
1:50; last 15 min @ Marathon 5:05–5:20/km |
| Jul 28 | Tue | 5k TIME TRIAL | by feel | max | \
WU 12 min → 5 km → CD 10 min · ~45 min |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""


def _schedule() -> PlanSchedule:
    return parse_schedule(_PLAN, Path("p.md"), date(2026, 7, 13))


def _page(
    *runs: WorkoutDetail,
    road: Road | None = None,
    projection: Projection | None = None,
) -> PlanPage:
    schedule = _schedule()
    reviews = weekly.review_plan(schedule, runs, date(2026, 7, 19))
    return plan_page.build_page(schedule, reviews, date(2026, 7, 19), road, projection)


def _view(page: PlanPage, day: date) -> SessionView:
    return next(
        view
        for week in page.weeks
        for view in week.days
        if view is not None and view.session.day == day
    )


def _calendar(week: WeekView) -> tuple[object, ...]:
    days = [(view.length, view.effort) if view else None for view in week.days]
    return week.monday, week.phase, week.hours, week.is_outlined, days


def test_build_page_lays_the_weeks_out_as_a_calendar() -> None:
    page = _page()
    assert (page.title, page.race_day, page.through) == (
        "Training plan",
        date(2026, 8, 2),
        date(2026, 7, 19),
    )
    assert [_calendar(week) for week in page.weeks] == [
        (
            *(date(2026, 7, 13), "Build", "3:20", False),
            [("35", 1), ("55", 4), None, None, ("", 0), None, ("110", 3)],
        ),
        (date(2026, 7, 20), "Taper", "2:30", True, [None] * 7),
        (
            *(date(2026, 7, 27), None, "0:45", False),
            [None, ("test", 5), None, None, None, None, ("10k", 5)],
        ),
    ]


def test_build_page_puts_the_run_next_to_the_session_it_did() -> None:
    jog = _lap(90, 200.0, 150.0, 160.0)
    rep = _lap(480, 1684.0, 165.0, 171.0)
    laps = (_lap(900, 2500.0), *[rep, jog] * 3, _lap(600, 1500.0))
    run = replace(
        _detail(laps),
        activity_id=ActivityId(7),
        day=date(2026, 7, 15),
        moving_s=3300,
        distance_km=9.65,
    )
    page = _page(run)
    assert _view(page, date(2026, 7, 14)) == SessionView(
        session=_schedule().sessions[1],
        title="Threshold",
        effort=4,
        length="55",
        facts="55 min, about 10 km on the belt.",
        blocks=(
            Block(
                times=1, steps=(Step(name="Warm-up", effort=1, seconds=900, kmh=10),)
            ),
            Block(
                times=3,
                steps=(
                    Step(name="Threshold", effort=4, seconds=480, kmh=12.6),
                    Step(name="Jog", effort=1, seconds=90, kmh=8),
                ),
            ),
            Block(
                times=1, steps=(Step(name="Cool-down", effort=1, seconds=600, kmh=9),)
            ),
        ),
        status="MOVED",
        run=RunView(
            activity_id=ActivityId(7),
            link="activities/7.html",
            moved_to=date(2026, 7, 15),
            summary="9.7 km in 55:00. 3 of 3 reps at 4:45/km, as planned. Heart rate "
            "peaked at 171, in the planned range.",
            reps=(RepRow(time="8:00", pace="4:45", peak_hr="171"),) * 3,
        ),
    )
    assert page.runs == (ActivityId(7),)


@pytest.mark.parametrize(
    ("day", "grade", "expected"),
    [
        pytest.param(
            14,
            RepGrade(
                planned=3,
                full=2,
                paces=(285.0, 290.0, 299.0),
                pace_s_per_km=291.0,
                pace_verdict="SLOWER",
                peak_hr=178.0,
                hr_verdict="ABOVE BAND",
            ),
            "2 of 3 reps at 4:51/km, slower than planned. Heart rate peaked at 178, "
            "above the planned range.",
            id="reps",
        ),
        pytest.param(
            14,
            RepGrade(
                planned=None,
                full=4,
                paces=(285.0,) * 4,
                pace_s_per_km=285.0,
                pace_verdict=None,
                peak_hr=None,
                hr_verdict=None,
            ),
            "4 reps at 4:45/km.",
            id="reps without a band or heart rate",
        ),
        pytest.param(
            13,
            SteadyGrade(
                pace_s_per_km=432.0,
                pace_verdict="SLOWER",
                avg_hr=124.0,
                peak_hr=129.0,
                hr_verdict="UNDER CAP",
                finish=None,
            ),
            "Steady at 7:12/km, slower than planned, which is fine on an easy day. "
            "Heart rate averaged 124, under the cap.",
            id="slow easy run",
        ),
        pytest.param(
            19,
            SteadyGrade(
                pace_s_per_km=350.0,
                pace_verdict="IN BAND",
                avg_hr=146.0,
                peak_hr=155.0,
                hr_verdict="UNDER CAP ON AVERAGE",
                finish=FinishGrade(
                    seconds=900.0,
                    pace_s_per_km=300.0,
                    pace_verdict="FASTER",
                    avg_hr=160.0,
                ),
            ),
            "Steady at 5:50/km, as planned. Heart rate averaged 146, under the cap "
            "with peaks above it. The finish was 15:00 at 5:00/km, faster than "
            "planned.",
            id="long run with its finish",
        ),
        pytest.param(
            19,
            SteadyGrade(
                pace_s_per_km=None,
                pace_verdict=None,
                avg_hr=None,
                peak_hr=None,
                hr_verdict=None,
                finish=None,
            ),
            "The laps show no faster finish.",
            id="long run without its finish",
        ),
        pytest.param(
            28,
            RaceGrade(distance_m=5000.0, seconds=1190.0, avg_hr=174.0),
            "5 km in 19:50, 3:58/km. Heart rate averaged 174.",
            id="time trial",
        ),
        pytest.param(
            14, None, "The laps don't show the planned session.", id="not graded"
        ),
    ],
)
def test_build_page_says_how_the_run_went(
    day: int, grade: SessionGrade | None, expected: str
) -> None:
    schedule = _schedule()
    session = schedule.session_on(date(2026, 7, day))
    assert session is not None
    done = SessionReview(session=session, status="DONE", run=_detail(), grade=grade)
    week = WeekReview(monday=date(2026, 7, 13), sessions=(done,), runs=(), unplanned=())
    page = plan_page.build_page(schedule, [week], date(2026, 7, 31), None, None)
    run = _view(page, session.day).run
    assert run is not None
    assert run.summary == f"10.0 km in 56:40. {expected}"


def test_build_page_holds_a_test_and_the_race_against_the_line() -> None:
    page = _page(road=build_road())
    trial, race = _view(page, date(2026, 7, 28)), _view(page, date(2026, 8, 2))
    (step,) = trial.blocks[1].steps
    assert (trial.title, trial.facts) == (
        "5 km test",
        "45 min, about 9 km on the belt. The line to 41:00 asks for 19:51.",
    )
    assert (step.name, round(step.seconds), step.kmh) == ("5 km test", 1191, 15.2)
    assert (race.title, race.facts, race.blocks) == (
        "10 km race",
        "The goal is 41:00.",
        (),
    )


def test_build_page_draws_the_line_with_the_tests_on_it() -> None:
    page = _page(road=build_road())
    assert (page.title, page.line) == (
        "Road to 41:00",
        LineView(
            title="The line to 41:00",
            note="Every test as a 10 km time. It should land on the line or above it.",
            points=(
                (date(2026, 6, 1), 2592),
                (date(2026, 6, 8), 2576),
                (date(2026, 6, 15), 2561),
                (date(2026, 6, 22), 2545),
                (date(2026, 6, 29), 2530),
                (date(2026, 7, 2), 2524),
                (date(2026, 7, 6), 2515),
                (date(2026, 7, 13), 2501),
                (date(2026, 7, 20), 2486),
                (date(2026, 7, 27), 2472),
                (date(2026, 8, 2), 2460),
            ),
            marks=(
                Mark(
                    day=date(2026, 6, 1),
                    seconds=2592,
                    label="43:12 from your 5k",
                    is_run=True,
                    is_above=False,
                ),
                Mark(
                    day=date(2026, 7, 2),
                    seconds=2551,
                    label="42:31",
                    is_run=True,
                    is_above=False,
                ),
                Mark(
                    day=date(2026, 8, 2),
                    seconds=2460,
                    label="41:00",
                    is_run=False,
                    is_above=False,
                ),
            ),
        ),
    )


def test_build_page_works_out_every_change_to_the_plan() -> None:
    what_if = _page(projection=projected(LONGER_PLAN)).what_if
    assert what_if is not None
    assert (what_if.span, what_if.changes, what_if.lost_weeks) == (
        "22 June to 12 July",
        (-20, -15, -10, -5, 0, 5, 10, 15, 20),
        (None, *(date(2026, 6, 8) + timedelta(weeks=n) for n in range(7))),
    )
    assert what_if.past == tuple(
        (date(2026, 4, 19) + timedelta(weeks=n), value)
        for n, value in enumerate((7.9, 14.5, 20.1, 24.8, 28.8, 32.2, 35.1, 37.5))
    )
    asked = {
        "as planned": what_if.outcomes[0][4],
        "10% more": what_if.outcomes[0][6],
        "week of 22 June lost": what_if.outcomes[3][4],
        "10% more, week of 6 July lost": what_if.outcomes[5][6],
    }
    assert {
        name: (*(o.fitness, o.form, o.ratio, o.warning), [y for _day, y in o.points])
        for name, o in asked.items()
    } == {
        "as planned": (
            *("42", "+17", "1.10", ""),
            [39.5, 42.4, 43.7, 44.8, 45.7, 46.4, 47.1, 41.6],
        ),
        "10% more": (
            *("43", "+18", "1.14", ""),
            [39.5, 42.4, 44.5, 46.2, 47.7, 48.1, 48.5, 42.9],
        ),
        "week of 22 June lost": (
            *("38", "+14", "1.16", ""),
            [39.5, 42.4, 35.8, 38.1, 40.1, 41.7, 43.1, 38.2],
        ),
        "10% more, week of 6 July lost": (
            *("38", "+14", "1.14", ""),
            [39.5, 42.4, 44.5, 46.2, 39.0, 40.8, 42.4, 37.5],
        ),
    }


def _six_runs_a_week(first: date, loads: Sequence[float]) -> tuple[TrainingDay, ...]:
    return tuple(
        TrainingDay(
            day=first + timedelta(weeks=n, days=offset),
            kind="easy",
            minutes=40.0,
            load=load,
        )
        for n, load in enumerate(loads)
        for offset in range(6)
    )


@pytest.mark.parametrize(
    ("loads", "change", "lost", "ratio", "warning"),
    [
        pytest.param(
            (50, 50, 62, 62, 62, 62, 50, 50),
            *(0, 0, "1.17", ""),
            id="under the limit",
        ),
        pytest.param(
            (50, 50, 62, 62, 62, 62, 50, 50),
            *(20, 0, "1.33"),
            "The week of 22 Jun goes over 1.3, the limit runlog uses. Add less at "
            "once.",
            id="too much added",
        ),
        pytest.param(
            (50,) * 8,
            *(0, 4, "1.33"),
            "The week of 6 Jul goes over 1.3, the limit runlog uses. Come back more "
            "gently after the break.",
            id="back at full load after a lost week",
        ),
        pytest.param(
            (80, *(50,) * 7),
            *(20, 0, "1.39"),
            "The week of 8 Jun goes over 1.3, the limit runlog uses. Shorten that "
            "week.",
            id="the plan's own week",
        ),
    ],
)
def test_build_page_says_what_takes_the_load_ratio_over_the_limit(
    loads: tuple[float, ...], change: int, lost: int, ratio: str, warning: str
) -> None:
    projection = replace(
        projected(LONGER_PLAN),
        done=_six_runs_a_week(date(2026, 4, 13), (50,) * 8),
        planned=_six_runs_a_week(date(2026, 6, 8), loads),
    )
    what_if = _page(projection=projection).what_if
    assert what_if is not None
    outcome = what_if.outcomes[lost][what_if.changes.index(change)]
    assert (outcome.ratio, outcome.warning) == (ratio, warning)


def test_build_page_offers_only_a_lost_week_when_it_is_too_late_to_add_load() -> None:
    projection = replace(projected(LONGER_PLAN), more=None)
    what_if = _page(projection=projection).what_if
    assert what_if is not None
    assert (what_if.span, what_if.changes, len(what_if.outcomes)) == ("", (0,), 8)


def test_build_page_asks_no_what_if_in_race_week() -> None:
    race_week = replace(projected(LONGER_PLAN), race_day=date(2026, 6, 13), more=None)
    assert _page(projection=race_week).what_if is None


def _samples(
    offsets: Sequence[int], mps: float, hr: float | None
) -> list[StreamSample]:
    return [
        StreamSample(
            offset_s=t,
            distance_m=t * mps,
            altitude_m=None,
            lat=None,
            lng=None,
            hr=hr,
            velocity_mps=None,
        )
        for t in offsets
    ]


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        pytest.param(
            _samples(range(36), 3.0, 140.4),
            [(0, 10.8, 140), (10, 10.8, 140), (20, 10.8, 140), (30, 10.8, 140)],
            id="every ten seconds",
        ),
        pytest.param(
            _samples([*range(5), *range(40, 46)], 2.5, None),
            [
                *((0, 9.0, None), (10, 9.0, None), (20, None, None)),
                *((30, None, None), (40, 9.0, None)),
            ],
            id="a pause, and no heart rate",
        ),
        pytest.param(_samples([0], 3.0, 140.0), [], id="nothing to draw"),
    ],
)
def test_trace(
    samples: list[StreamSample],
    expected: list[tuple[int, float | None, int | None]],
) -> None:
    assert plan_page.trace(samples) == expected


def test_trace_of_a_long_run_stays_short() -> None:
    points = plan_page.trace(_samples(range(7201), 3.0, 140.0))
    assert (len(points), points[1]) == (301, (24, 10.8, 140))
