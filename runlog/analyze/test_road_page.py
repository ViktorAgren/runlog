"""Unit tests for laying out the road to the goal race."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

from runlog.analyze import road_page
from runlog.analyze.analytics import EffortRecord
from runlog.analyze.forecast import RaceForecast
from runlog.analyze.race import RaceTest
from runlog.analyze.report_model import FigureRef, Table
from runlog.coach.road import Line, NextTest, PastTest, Road
from runlog.coach.same_speed import Reading, SameSpeed
from runlog.coach.test_paces import HELD, proposed
from runlog.coach.test_projection import LONGER_PLAN, projected
from runlog.domain import RaceGoal

_START = RaceTest(
    effort=EffortRecord("5k", 5000.0, 1250.0, date(2026, 6, 1), avg_hr=170.0),
    vdot=47.48,
    indoor=True,
)
_CHECKPOINT = RaceTest(
    effort=EffortRecord("10k", 10000.0, 2551.0, date(2026, 7, 2)), vdot=48.37
)


def _forecast(day: date, distance_m: float) -> RaceForecast:
    return RaceForecast(
        goal=RaceGoal(day=day, distance_m=distance_m, target_s=None),
        predicted_s=2599.0,
        low_s=2592.0,
        high_s=2606.0,
        basis=_START.effort,
    )


FALLING = SameSpeed(
    kmh=12.7,
    point="reps",
    readings=tuple(
        Reading(day=date(2026, 6, day), kmh=12.7, hr=hr)
        for day, hr in ((1, 170.0), (8, 168.5), (15, 166.0), (22, 164.4))
    ),
)


def build_road(same_speed: tuple[SameSpeed, ...] = ()) -> Road:
    race_day = date(2026, 8, 2)
    return Road(
        line=Line(
            start=_START,
            race_day=race_day,
            distance_m=10000.0,
            target_s=2460.0,
            target_vdot=50.47,
        ),
        past=(
            PastTest(test=_START, needed_s=None, forecast=None),
            PastTest(
                test=_CHECKPOINT,
                needed_s=2524.0,
                forecast=_forecast(date(2026, 7, 2), 10000.0),
            ),
        ),
        ahead=(
            NextTest(
                day=race_day,
                distance_m=10000.0,
                needed_s=2460.0,
                forecast=_forecast(race_day, 10000.0),
            ),
        ),
        same_speed=same_speed,
    )


def test_build_page_lists_every_test_with_its_prediction_and_the_line() -> None:
    page = road_page.build_page(
        build_road(), None, None, 190.0, {"road_to_goal": "t/road.svg"}
    )
    tests = page.sections[0]
    assert (page.title, page.standing, page.tone, len(page.sections)) == (
        "Road to 41:00",
        "BEHIND",
        "bad",
        1,  # nothing to say between tests without treadmill sessions
    )
    assert tests.table == Table(
        header=(
            *("Date", "Test", "Result", "Heart rate", "Worth over 10 km"),
            *("Predicted before", "Line asks for"),
        ),
        rows=(
            (
                *("Mon 1 Jun 2026", "5k, treadmill", "20:50 (4:10/km)"),
                *("170 (89% of max)", "43:12", "-", "the line starts here"),
            ),
            (
                *("Thu 2 Jul 2026", "10k", "42:31 (4:15/km)"),
                *("-", "42:31", "43:19", "42:04"),
            ),
            ("Sun 2 Aug 2026", "10k", "to come", "-", "-", "43:19", "41:00"),
        ),
    )
    assert [figure.path for figure in tests.figures] == ["t/road.svg"]


def test_build_page_compares_heart_rate_between_tests() -> None:
    page = road_page.build_page(
        build_road((FALLING,)),
        None,
        None,
        190.0,
        {"road_to_goal": "a.svg", "same_speed": "b.svg"},
    )
    between = page.sections[1]
    assert between.table == Table(
        header=(
            *("Speed", "Sessions", "Since", "Latest"),
            *("Change per 30 days (95% range)", "Heart rate is"),
        ),
        rows=(
            (
                *("12.7 km/h (4:43/km), reps", "4", "1 Jun", "164 bpm"),
                *("-8.3 bpm (-10.8 to -5.8)", "falling"),
            ),
        ),
    )
    assert between.figures == [
        FigureRef(
            "Heart rate at the same belt speed",
            "b.svg",
            "One panel per speed, all on one scale. An orange line marks a change "
            "too steady to be scatter.",
        )
    ]


def test_build_page_shows_where_the_plan_leads_week_by_week() -> None:
    page = road_page.build_page(
        build_road(),
        None,
        projected(LONGER_PLAN),
        190.0,
        {"road_to_goal": "a.svg", "plan_ahead": "c.svg"},
    )
    ahead = page.sections[1]
    assert ahead.table is not None
    assert (ahead.title, ahead.figures[0].path, ahead.table.header) == (
        "The plan ahead",
        "c.svg",
        ("Week of", "Running", "Load", "Fitness after", "Form after", "Highest ACWR"),
    )
    assert (ahead.table.rows[0], ahead.table.rows[2], ahead.table.rows[-1]) == (
        ("8 Jun", "4:00 h", "350", "40", "-15", "1.00"),
        ("22 Jun, outlined", "4:00 h", "350", "44", "-13", "1.10"),
        ("27 Jul", "0:40 h", "40", "42", "+17", "1.00"),
    )


def test_build_page_proposes_paces_after_a_test() -> None:
    # The test speaks for a faster band in both zones, a short VO2 session against one.
    short = [*HELD[:3], replace(HELD[3], laps=HELD[3].laps[:-4]), HELD[4]]
    page = road_page.build_page(
        build_road(), proposed(47.0, short), None, 190.0, {"road_to_goal": "a.svg"}
    )
    section = page.sections[1]
    assert (
        section.title,
        [line.split(":")[0] for line in section.narrative.splitlines()],
        section.figures,
        section.table,
    ) == (
        "Your paces after the 5k on 18 Jul",
        [
            *("Threshold", "VO2", "Heart-rate bands stay"),
            "Put them in the plan from Tue 21 Jul with",
        ],
        [],
        Table(
            header=("Zone", "In the plan", "The test is worth", "Proposed", "Belt"),
            rows=(
                (
                    *("Threshold", "4:40–4:50/km", "4:28–4:41/km", "4:28–4:41/km"),
                    "13.1 km/h",
                ),
                ("VO2", "4:10–4:20/km", "4:02–4:12/km", "stays", "-"),
            ),
        ),
    )
