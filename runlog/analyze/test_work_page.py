"""Unit tests for laying out the weeks of running behind every test."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

from runlog.analyze import work_page
from runlog.analyze.analytics import EffortRecord
from runlog.analyze.race import RaceTest
from runlog.analyze.test_progress_page import _chaser
from runlog.analyze.test_road_page import build_road
from runlog.analyze.work_page import WorkTest, WorkView
from runlog.coach.road import NextTest, PastTest
from runlog.coach.then_and_now import Chase, Chaser, ThenAndNow
from runlog.coach.training_weeks import TrainingWeek


def _compared(*chasers: Chaser) -> ThenAndNow:
    chase = Chase(distance_m=5000.0, goal_s=1230.0, chasers=chasers)
    return ThenAndNow(chases=(chase,), repeats=())


def test_build_lists_every_test_with_what_it_is_worth() -> None:
    road = build_road()
    trial = NextTest(
        day=date(2026, 7, 20), distance_m=5000.0, needed_s=1195.0, forecast=None
    )
    weeks = (TrainingWeek(monday=date(2026, 6, 1), minutes=312.5, fast=41.25),)
    compared = _compared(_chaser(date(2026, 6, 1), 80.0, was_all_out=False))

    view = work_page.build(weeks, replace(road, ahead=(trial, *road.ahead)), compared)

    assert view == WorkView(
        weeks=weeks,
        tests=(
            WorkTest(
                day=date(2026, 6, 1),
                what="5 km in 20:50",
                note="not all-out",
                worth_s=2592,
                is_run=True,
                is_best=False,
                was_held_back=True,
            ),
            WorkTest(
                day=date(2026, 7, 2),
                what="10 km in 42:31",
                note="your best so far",
                worth_s=2551,
                is_run=True,
                is_best=True,
                was_held_back=False,
            ),
            WorkTest(
                day=date(2026, 7, 20),
                what="5 km in 19:55",
                note="",
                worth_s=2486,
                is_run=False,
                is_best=False,
                was_held_back=False,
            ),
            WorkTest(
                day=date(2026, 8, 2),
                what="10 km in 41:00",
                note="the race",
                worth_s=2460,
                is_run=False,
                is_best=False,
                was_held_back=False,
            ),
        ),
        distance="10 km",
        fast_pace="5:00",
        fast_kmh="12",
    )


def test_build_finds_the_best_test_by_what_it_is_worth() -> None:
    first, best = date(2026, 6, 1), date(2026, 7, 11)
    faster = RaceTest(effort=EffortRecord("5k", 5000.0, 1215.0, best), vdot=49.1)
    road = build_road()
    past = (*road.past, PastTest(test=faster, needed_s=None, forecast=None))
    compared = _compared(
        _chaser(best, 80.0, was_all_out=False), _chaser(first, 90.0, was_all_out=None)
    )

    view = work_page.build((), replace(road, past=past), compared)

    assert [(test.day, test.is_best, test.note) for test in view.tests] == [
        (first, False, ""),
        (date(2026, 7, 2), False, ""),
        (best, True, "your best so far, not all-out"),
        (date(2026, 8, 2), False, "the race"),
    ]
