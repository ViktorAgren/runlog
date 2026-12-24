"""Unit tests for laying the plan out as a page of its own."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from runlog.analyze import plan_page
from runlog.analyze.plan_page import (
    Coaching,
    DaysOff,
    LineView,
    Mark,
    PlanPage,
    RepRow,
    RunView,
    SessionView,
    WeekView,
    WhatIf,
)
from runlog.analyze.streams import StreamSample
from runlog.analyze.test_road_page import build_road
from runlog.analyze.workout_card import Compared, Guide
from runlog.coach import checkpoints, progression, weekly
from runlog.coach.progression import NextSpeed
from runlog.coach.projection import Projection, TrainingDay
from runlog.coach.rep_sessions import RepSession
from runlog.coach.test_projection import LONGER_PLAN, projected
from runlog.coach.then_and_now import Earlier, Repeat, ThenAndNow
from runlog.coach.training_weeks import TrainingWeek
from runlog.coach.weekly import SessionReview, WeekReview
from runlog.domain import ActivityId
from runlog.plan.grading import (
    RaceGrade,
    RepGrade,
    SessionGrade,
    SteadyGrade,
)
from runlog.plan.progress import WorkoutDetail
from runlog.plan.revise import Band, Zone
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

*One hard day and one long one.*

| Jul 28 | Tue | 5k TIME TRIAL | by feel | max | \
WU 12 min → 5 km → CD 10 min · ~45 min |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""


def _schedule() -> PlanSchedule:
    return parse_schedule(_PLAN, Path("p.md"), date(2026, 7, 13))


_NO_COACHING = Coaching(
    road=None,
    projection=None,
    checkpoints=None,
    speeds=(),
    history=(),
    pacing=None,
    then_and_now=None,
    weeks=(),
)


def _page(
    *runs: WorkoutDetail,
    plan: str = _PLAN,
    coaching: Coaching = _NO_COACHING,
) -> PlanPage:
    schedule = parse_schedule(plan, Path("p.md"), date(2026, 7, 13))
    line = coaching.road.line if coaching.road else None
    schedule = progression.with_reach(schedule, line)
    reviews = weekly.review_plan(schedule, runs, date(2026, 7, 19))
    return plan_page.build_page(schedule, reviews, date(2026, 7, 19), coaching)


def _view(page: PlanPage, day: date) -> SessionView:
    return next(
        view
        for week in page.weeks
        for view in week.days
        if view is not None and view.session.day == day
    )


def _calendar(week: WeekView) -> tuple[object, ...]:
    days = [(view.length, view.effort) if view else None for view in week.days]
    length = week.hours, week.minutes
    return week.monday, week.phase, length, week.is_outlined, days


def test_build_page_lays_the_weeks_out_as_a_calendar() -> None:
    page = _page()
    assert (page.title, page.race_day, page.through) == (
        "Training plan",
        date(2026, 8, 2),
        date(2026, 7, 19),
    )
    assert [_calendar(week) for week in page.weeks] == [
        (
            *(date(2026, 7, 13), "Build", ("3:20", 200.0), False),
            [("35", 1), ("55", 4), None, None, ("", 0), None, ("110", 3)],
        ),
        (date(2026, 7, 20), "Taper", ("2:30", 150.0), True, [None] * 7),
        (
            *(date(2026, 7, 27), None, ("0:45", 45.0), False),
            [None, ("test", 5), None, None, None, None, ("10k", 5)],
        ),
    ]


def test_build_page_numbers_the_weeks_and_counts_what_is_done() -> None:
    run = replace(_detail(), day=date(2026, 7, 13), distance_km=5.0, moving_s=2100)
    assert [(w.number, w.note, w.done, w.planned) for w in _page(run).weeks] == [
        (1, "One hard day and one long one.", 1, 3),
        (2, "", 0, 0),
        (3, "", 0, 2),
    ]


def _threshold_run(day: date, count: int = 3) -> WorkoutDetail:
    rep, jog = _lap(480, 1684.0, 165.0, 171.0), _lap(90, 200.0, 150.0, 160.0)
    laps = (_lap(900, 2500.0), *[rep, jog] * count, _lap(600, 1500.0))
    return replace(_detail(laps), day=day)


def test_build_page_puts_the_run_next_to_the_session_it_did() -> None:
    run = replace(
        _threshold_run(date(2026, 7, 15)),
        activity_id=ActivityId(7),
        moving_s=3300,
        distance_km=9.65,
        easy_pct=57.4,
        moderate_pct=9.3,
        hard_pct=33.3,
    )
    page = _page(run)
    assert _view(page, date(2026, 7, 14)) == SessionView(
        session=_schedule().sessions[1],
        title="Threshold",
        effort=4,
        length="55",
        kind="Threshold",
        work="3 × 8 min",
        kmh="12.6",
        hr="165–175",
        guide=Guide(
            purpose="Raises the speed you can hold for about an hour. The higher that "
            "is, the easier 4:06/km gets.",
            how=(
                "Heart rate should pass 165 by the second rep. Over 175, take 0.2 km/h "
                "off.",
                "Every rep at the same speed. Even beats fast.",
                "The aim is to finish every rep with heart rate at 170 or lower.",
            ),
            rpe=None,
        ),
        speed="",
        facts="55 min, about 10 km.",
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
            summary="9.7 km in 55:00. All as planned.",
            kmh="12.6",
            hr="171",
            compared=(
                Compared(what="Reps", planned="3 × 8 min", ran="3 of 3", off=""),
                Compared(what="Pace", planned="4:40–4:50/km", ran="4:45/km", off=""),
                Compared(
                    what="Highest heart rate", planned="165–175", ran="171", off=""
                ),
                Compared(what="Time", planned="55 min", ran="55:00", off=None),
            ),
            zones=(58, 9, 33),
            reps=(
                RepRow(
                    time="8:00", kmh="12.6", pace="4:45", avg_hr="165", peak_hr="171"
                ),
            )
            * 3,
        ),
        minutes=55.0,
        fast=24.0,
        load=None,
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
            ("10.0 km in 56:40. 3 of 3 not as planned.", "12.4", "178"),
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
            ("10.0 km in 56:40.", "12.6", "–"),
            id="reps with nothing to hold them against",
        ),
        pytest.param(
            13,
            SteadyGrade(
                pace_s_per_km=432.0,
                pace_verdict="SLOWER",
                avg_hr=134.0,
                peak_hr=139.0,
                hr_verdict="OVER CAP",
                finish=None,
            ),
            ("10.0 km in 56:40. 1 of 3 not as planned.", "8.3", "134"),
            id="easy run",
        ),
        pytest.param(
            28,
            RaceGrade(distance_m=5000.0, seconds=1190.0, avg_hr=174.0),
            ("10.0 km in 56:40.", "15.1", "174"),
            id="time trial",
        ),
        pytest.param(
            14,
            None,
            (
                "10.0 km in 56:40. The laps don't show the planned session.",
                "10.6",
                "145",
            ),
            id="not graded",
        ),
    ],
)
def test_build_page_says_how_the_run_went(
    day: int, grade: SessionGrade | None, expected: tuple[str, str, str]
) -> None:
    schedule = _schedule()
    session = schedule.session_on(date(2026, 7, day))
    assert session is not None
    done = SessionReview(session=session, status="DONE", run=_detail(), grade=grade)
    week = WeekReview(monday=date(2026, 7, 13), sessions=(done,), runs=(), unplanned=())
    page = plan_page.build_page(schedule, [week], date(2026, 7, 31), _NO_COACHING)
    run = _view(page, session.day).run
    assert run is not None
    assert (run.summary, run.kmh, run.hr) == expected


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 7, 13), ("35 min", "9.0", "≤130")),
        (date(2026, 7, 14), ("3 × 8 min", "12.6", "165–175")),
        (date(2026, 7, 17), ("", "", "")),
        (date(2026, 7, 19), ("1:50 h, last 15 min faster", "", "≤150")),
        (date(2026, 7, 28), ("5 km in 19:51", "15.2", "max")),
        (date(2026, 8, 2), ("10 km in 41:00", "14.6", "max")),
    ],
)
def test_build_page_sums_every_session_up_for_the_week(
    day: date, expected: tuple[str, str, str]
) -> None:
    view = _view(_page(coaching=replace(_NO_COACHING, road=build_road())), day)
    assert (view.work, view.kmh, view.hr) == expected


_LATER = """
| Jul 21 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jul 23 | Thu | VO2 | 4:10–4:20/km | 175–185 | \
4×[4 min @ 4:15/km (14.1 km/h) · 90 s jog] + 6×20 s fast (16.0 km/h) |
| Jul 30 | Thu | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
"""


def _speed(zone: Zone, day: int, kmh: float) -> NextSpeed:
    return NextSpeed(
        zone=zone,
        day=date(2026, 7, day),
        kmh=kmh,
        is_past_range=False,
        reason="ROOM",
        proposed=None,
        ran_on=date(2026, 7, 14),
        ran_kmh=12.6,
        peak_hr=168.0,
        hr_middle=170,
        hr_high=175,
    )


def test_build_page_uses_a_new_speed_from_its_first_session_on() -> None:
    page = _page(
        _threshold_run(date(2026, 7, 14)),
        plan=_PLAN + _LATER,
        coaching=replace(_NO_COACHING, speeds=(_speed("Threshold", 21, 12.8),)),
    )
    advice = (
        "12.8 km/h, up from 12.6. Every rep on 14 Jul was finished with heart rate at "
        "170 or lower, so there's room."
    )
    views = [_view(page, date(2026, 7, day)) for day in (14, 21, 23, 30)]
    assert [(view.kmh, view.speed) for view in views] == [
        ("12.6", f"Tue 21 Jul: {advice}"),
        ("12.8", advice),
        ("14.1", ""),
        ("12.8", ""),
    ]
    assert [view.guide.how[-1] for view in (views[1], views[3]) if view.guide] == [
        "12.8 km/h is as fast as it goes until the next test.",
        "The aim is to finish every rep with heart rate at 170 or lower.",
    ]


def test_build_page_lets_a_speed_follow_the_line_past_its_range() -> None:
    speeds = (_speed("Threshold", 21, 12.8),)
    coaching = replace(_NO_COACHING, speeds=speeds, road=build_road())
    page = _page(plan=_PLAN + _LATER, coaching=coaching)
    guide = _view(page, date(2026, 7, 21)).guide
    assert guide is not None
    assert guide.how[-1] == (
        "Finish every rep with heart rate at 170 or lower, and the next session goes "
        "to 13.0 km/h."
    )


def test_build_page_shows_whether_speeds_keep_up_with_the_line() -> None:
    coaching = replace(
        _NO_COACHING, speeds=(_speed("Threshold", 21, 12.8),), road=build_road()
    )
    run = _threshold_run(date(2026, 7, 14), count=2)
    page = _page(run, plan=_PLAN + _LATER, coaching=coaching)
    without = _page(run, plan=_PLAN + _LATER, coaching=replace(coaching, road=None))
    assert page.track is not None and without.track is None
    assert [
        (each.zone, each.cut_short, [session.day.day for session in each.ahead])
        for each in page.track.zones
    ] == [("Threshold", (date(2026, 7, 14),), [21, 30])]


def test_build_page_steps_up_in_a_range_that_is_not_in_the_plan_yet() -> None:
    speed = replace(
        _speed("Threshold", 21, 13.1),
        reason="NEW RANGE",
        proposed=Band(fast_s=268, slow_s=281),
    )
    page = _page(plan=_PLAN + _LATER, coaching=replace(_NO_COACHING, speeds=(speed,)))
    view = _view(page, date(2026, 7, 21))
    assert view.guide is not None
    assert (view.session.pace_low_s, view.kmh, view.guide.how[-1]) == (
        280.0,
        "13.1",
        "Finish every rep with heart rate at 170 or lower, and the next session goes "
        "to 13.3 km/h.",
    )


def test_build_page_keeps_the_speed_of_a_session_from_before_a_new_range() -> None:
    faster = _PLAN.replace("set 12.6", "set 13.1") + _LATER.replace(
        "4:40–4:50", "4:28–4:41"
    )
    page = _page(plan=faster)
    assert [_view(page, date(2026, 7, day)).kmh for day in (14, 21, 30)] == [
        "12.6",
        "13.1",
        "13.1",
    ]


def test_build_page_brings_the_history_and_the_checkpoints() -> None:
    schedule = _schedule()
    ran = RepSession(
        day=date(2026, 7, 7),
        activity_id=ActivityId(3),
        thread="Threshold",
        count=3,
        rep_s=480.0,
        pace_s=285.0,
        peak_hr=171.0,
        is_indoor=True,
        is_timed=True,
        beats=(),
    )
    road = build_road()
    points = checkpoints.build(schedule, road, [ran], [], [])
    page = _page(
        coaching=replace(_NO_COACHING, road=road, checkpoints=points, history=(ran,))
    )
    assert page.ladder is not None
    assert (
        [before.what for before in page.before],
        page.ladder.threshold,
        [rung.what for rung in page.ladder.rungs],
        page.threads,
    ) == (["3 × 8 min"], "12.6", ["5 km in 19:51", "10 km in 41:00"], {})


def test_build_page_compares_workouts_with_the_speeds_of_race_day() -> None:
    road = build_road()
    points = checkpoints.build(_schedule(), road, [], [], [])
    then = RepSession(
        day=date(2026, 7, 7),
        activity_id=ActivityId(3),
        thread="Threshold",
        count=3,
        rep_s=480.0,
        pace_s=300.0,
        peak_hr=171.0,
        is_indoor=True,
        is_timed=True,
        beats=(),
    )
    repeat = Repeat(
        thread="Threshold",
        now=replace(then, day=date(2026, 7, 14)),
        earlier=(Earlier(ran=then, compared=(), bpm_change=None),),
    )
    page = _page(
        coaching=replace(
            _NO_COACHING,
            road=road,
            checkpoints=points,
            then_and_now=ThenAndNow(chases=(), repeats=(repeat,)),
        )
    )
    assert page.progress is not None
    assert [
        (each.kind, each.now.day, each.needed_kmh) for each in page.progress.repeats
    ] == [("Threshold", date(2026, 7, 14), "13.9")]


def test_build_page_brings_the_weeks_behind_every_test() -> None:
    weeks = (TrainingWeek(monday=date(2026, 7, 13), minutes=300.0, fast=40.0),)
    compared = ThenAndNow(chases=(), repeats=())
    behind = replace(_NO_COACHING, weeks=weeks, then_and_now=compared)
    page = _page(coaching=replace(behind, road=build_road()))
    assert page.work is not None
    assert (page.work.weeks, len(page.work.tests), _page(coaching=behind).work) == (
        weeks,
        3,
        None,
    )


def test_build_page_holds_a_test_and_the_race_against_the_line() -> None:
    page = _page(coaching=replace(_NO_COACHING, road=build_road()))
    trial, race = _view(page, date(2026, 7, 28)), _view(page, date(2026, 8, 2))
    (step,) = trial.blocks[1].steps
    assert (trial.title, trial.facts) == (
        "5 km test",
        "45 min, about 9 km. The line to 41:00 asks for 19:51.",
    )
    assert (step.name, round(step.seconds), step.kmh) == ("5 km test", 1191, 15.2)
    assert (race.title, race.facts, race.blocks) == (
        "10 km race",
        "The goal is 41:00.",
        (),
    )


def test_build_page_draws_the_line_with_the_tests_on_it() -> None:
    page = _page(coaching=replace(_NO_COACHING, road=build_road()))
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


def _what_if(projection: Projection) -> WhatIf | None:
    return _page(coaching=replace(_NO_COACHING, projection=projection)).what_if


def test_build_page_works_out_every_change_to_the_plan() -> None:
    what_if = _what_if(projected(LONGER_PLAN))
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
    what_if = _what_if(projection)
    assert what_if is not None
    outcome = what_if.outcomes[lost][what_if.changes.index(change)]
    assert (outcome.ratio, outcome.warning) == (ratio, warning)


def test_build_page_offers_only_a_lost_week_when_it_is_too_late_to_add_load() -> None:
    projection = replace(projected(LONGER_PLAN), more=None)
    what_if = _what_if(projection)
    assert what_if is not None
    assert (what_if.span, what_if.changes, len(what_if.outcomes)) == ("", (0,), 8)


def test_build_page_asks_no_what_if_in_race_week() -> None:
    race_week = replace(projected(LONGER_PLAN), race_day=date(2026, 6, 13), more=None)
    assert _what_if(race_week) is None


def _trained_page(through: date = date(2026, 6, 7)) -> PlanPage:
    """The page for the longer plan, after eight weeks like its first."""
    schedule = parse_schedule(LONGER_PLAN, Path("p.md"), date(2026, 6, 1))
    reviews = weekly.review_plan(schedule, (), through)
    coaching = replace(_NO_COACHING, projection=projected(LONGER_PLAN))
    return plan_page.build_page(schedule, reviews, through, coaching)


def test_build_page_fits_every_kind_of_week_ahead_around_days_off() -> None:
    page = _trained_page()
    assert page.days_off is not None
    tuesday, sunday = 1 << 1, 1 << 6
    assert {
        shape: (len(table), {len(row) for row in table}, table[0][0])
        + (table[0][tuesday], table[2][tuesday], table[0][sunday])
        for shape, table in page.days_off.tables.items()
    } == {
        # One run moved beats two; the long run goes a day early, after a rest.
        "-,threshold,easy,easy,-,-,long": (
            *(7, {128}, ".123..6"),
            *("..231.6", "..231.6", ".123.6."),
        ),
        "-,threshold,easy,easy,-,-,test": (
            *(7, {128}, ".123..6"),
            *("..13..6", "..13..6", ".123.6."),
        ),
        "-,easy,-,-,-,-,race": (7, {128}, ".1....6", "......6", "......6", ".1....."),
    }


def test_build_page_fits_no_week_that_is_over_around_days_off() -> None:
    page = _trained_page(through=date(2026, 6, 15))
    assert page.days_off is not None
    assert list(page.days_off.tables) == [
        "-,threshold,easy,easy,-,-,test",
        "-,easy,-,-,-,-,race",
    ]


def test_build_page_brings_the_loads_around_the_dated_sessions() -> None:
    page = _trained_page()
    assert page.days_off is not None
    weekly_loads = ((1, 120.0), (2, 40.0), (3, 40.0), (6, 150.0))
    mondays = [
        date(2026, 5, 11) + timedelta(weeks=n) for n in (0, 1, 2, 3, 6, 7, 8, 9, 10)
    ]
    fitness = round(page.days_off.fitness, 2)
    assert replace(page.days_off, tables={}, fitness=fitness) == DaysOff(
        tables={},
        loads={
            f"{monday + timedelta(days=offset)}": load
            for monday in mondays
            for offset, load in weekly_loads
        },
        limit=1.3,
        memory_days=42,
        fitness=41.61,
        race_eve=date(2026, 8, 1),
    )
    assert {
        f"{view.session.day}": view.load
        for week in page.weeks
        for view in week.days
        if view is not None
    } == {
        "2026-06-09": 120.0,
        "2026-06-10": 40.0,
        "2026-06-11": 40.0,
        "2026-06-14": 150.0,
        "2026-06-16": 120.0,
        "2026-06-17": 40.0,
        "2026-06-18": 40.0,
        "2026-06-21": 200.0,
        "2026-07-28": 40.0,
        "2026-08-02": 0.0,
    }


def test_build_page_brings_the_long_run_without_its_faster_finish() -> None:
    long_run = _view(_page(), date(2026, 7, 19))
    assert long_run.eased is not None
    assert [
        (view.title, view.work, view.session.description, view.minutes)
        for view in (long_run, long_run.eased)
    ] == [
        (
            "Long",
            "1:50 h, last 15 min faster",
            "1:50; last 15 min @ Marathon 5:05–5:20/km",
            110.0,
        ),
        ("Long", "1:50 h", "1:50", 110.0),
    ]


def test_build_page_tells_weeks_apart_by_the_runs_already_done() -> None:
    page = _page(_threshold_run(date(2026, 7, 15)))
    assert [week.shape for week in page.weeks] == [
        "recovery,threshold,-,-,-,-,long;1>2",
        "-,-,-,-,-,-,-",
        "-,test,-,-,-,-,race",
    ]


def test_build_page_leaves_a_second_run_that_day_on_the_day_it_was_planned_for() -> (
    None
):
    jog = replace(_detail(), day=date(2026, 7, 14), moving_s=2100, hard_pct=0.0)
    page = _page(_threshold_run(date(2026, 7, 14)), jog)
    monday = _view(page, date(2026, 7, 13))
    assert monday.run is not None
    assert (monday.run.moved_to, page.weeks[0].shape) == (
        date(2026, 7, 14),
        "recovery,threshold,-,-,-,-,long;0>0;1>1",
    )


def test_build_page_moves_no_runs_without_recent_training() -> None:
    assert _page().days_off is None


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
