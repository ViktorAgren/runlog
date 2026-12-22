"""Unit tests for running the plan's load forward to race day."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from runlog.analyze import metrics
from runlog.coach import projection
from runlog.coach.projection import Kind, ProjectedWeek, Projection, TrainingDay
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, Lap, SourceId
from runlog.plan import schedule

_PLAN = """# Plan 2026-06-01

| Phase | Dates | Weekly hrs |
|---|---|---|
| Taper | Jun 15 – Jun 21 | ~2:00 |

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jun 8 | Mon | Rest | — | — | Full rest |
| Jun 9 | Tue | Threshold | 4:50–5:00/km | ≤175 | 4×[6 min T · 90 s jog] · ~60 min |
| Jun 10 | Wed | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 11 | Thu | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 14 | Sun | Long | 6:00–6:40/km | ≤150 | 1:40 |
| Jun 23 | Tue | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 27 | Sat | 10k RACE | 4:06/km | max | go |
"""
LONGER_PLAN = """# Plan 2026-06-01
| Build | Jun 22 – Jul 26 | ~4:00 |
| Jun 9 | Tue | Threshold | 4:50–5:00/km | ≤175 | 4×[6 min T · 90 s jog] · ~60 min |
| Jun 10 | Wed | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 11 | Thu | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 14 | Sun | Long | 6:00–6:40/km | ≤150 | 1:40 |
| Jun 16 | Tue | Threshold | 4:50–5:00/km | ≤175 | 4×[6 min T · 90 s jog] · ~60 min |
| Jun 17 | Wed | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 18 | Thu | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Jun 21 | Sun | 5k TT | by feel | max | WU, all out, CD · ~100 min |
| Jul 28 | Tue | Easy | 6:00–6:40/km | ≤150 | 40 min |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""
_THROUGH = date(2026, 6, 7)


def _schedule(text: str = _PLAN) -> schedule.PlanSchedule:
    return schedule.parse_schedule(text, Path("p.md"), date(2026, 6, 1))


def _past() -> list[TrainingDay]:
    """Eight weeks of one workout, two easy runs and one long run."""
    week: tuple[tuple[int, Kind, float, float], ...] = (
        (1, "reps", 60.0, 120.0),
        (2, "easy", 40.0, 40.0),
        (3, "easy", 40.0, 40.0),
        (6, "long", 100.0, 150.0),
    )
    return [
        TrainingDay(
            day=date(2026, 4, 13) + timedelta(weeks=n, days=offset),
            kind=kind,
            minutes=minutes,
            load=load,
        )
        for n in range(8)
        for offset, kind, minutes, load in week
    ]


def projected(text: str) -> Projection:
    built = projection.project(_schedule(text), _past(), _THROUGH)
    assert built is not None
    return built


def _row(week: ProjectedWeek) -> tuple[object, ...]:
    return (
        *(week.monday, round(week.minutes), round(week.load), week.outlined),
        *(round(week.fitness, 2), round(week.form, 2), week.peak_ratio),
    )


def test_project_carries_the_load_of_the_athletes_own_sessions_to_race_day() -> None:
    built = projected(_PLAN)
    assert [_row(week) for week in built.weeks] == [
        (date(2026, 6, 8), 240, 350, False, 39.52, -15.08, 1.0),
        # Half the hours of the dated week, in the same shape.
        (date(2026, 6, 15), 120, 175, True, 37.31, 0.73, 1.0),
        (date(2026, 6, 22), 40, 40, False, 33.96, 13.44, 0.57),
    ]
    now, eve = built.past[-1], built.race_morning
    assert (now.day, round(now.fitness, 2), eve.day, built.more) == (
        _THROUGH,
        37.48,
        date(2026, 6, 26),
        None,  # the race is too close to add load
    )


def test_project_shows_what_more_load_after_the_next_test_would_change() -> None:
    built = projected(LONGER_PLAN)
    more = built.more
    assert more is not None
    assert (
        round(built.race_morning.fitness, 2),
        (more.first, more.last, round(more.fitness, 2), more.peak_ratio),
    ) == (41.61, (date(2026, 6, 22), date(2026, 7, 12), 42.85, 1.14))


@pytest.mark.parametrize(
    "plan",
    [
        _PLAN.replace("| 1:40 |", "| 17 km |"),
        _PLAN.replace("| ~2:00 |", "| two hours |"),  # leaves a week blank
        _PLAN.replace("10k RACE", "Long"),
        _PLAN.replace("Jun 27", "Jun 8"),
    ],
)
def test_project_none_when_the_plan_cannot_be_carried_forward(plan: str) -> None:
    assert projection.project(_schedule(plan), _past(), _THROUGH) is None


@pytest.mark.parametrize(
    ("extra", "lost_week", "race_morning", "peak"),
    [
        pytest.param(0.0, None, (41.61, 16.86), (1.1, date(2026, 6, 15)), id="as is"),
        pytest.param(0.1, None, (42.85, 17.86), (1.14, date(2026, 6, 22)), id="more"),
        pytest.param(
            -0.2, None, (39.13, 14.86), (1.18, date(2026, 7, 13)), id="less at first"
        ),
        pytest.param(
            0.0,
            date(2026, 6, 22),
            (38.15, 13.59),
            (1.16, date(2026, 7, 20)),
            id="a week lost",
        ),
        pytest.param(
            0.1,
            date(2026, 7, 6),
            (37.52, 14.34),
            (1.14, date(2026, 6, 22)),
            id="more, and a week of it lost",
        ),
    ],
)
def test_what_if_carries_a_changed_plan_to_race_day(
    extra: float,
    lost_week: date | None,
    race_morning: tuple[float, float],
    peak: tuple[float, date],
) -> None:
    built = projected(LONGER_PLAN)
    outlook = projection.what_if(built, extra, lost_week)
    eve = outlook.ahead[-1]
    assert (
        [point.day for point in outlook.ahead],
        (round(eve.fitness, 2), round(eve.next_form, 2)),
        outlook.peak,
    ) == (
        [point.day for point in built.ahead],
        race_morning,
        projection.RatioPeak(ratio=peak[0], monday=peak[1]),
    )


def test_what_if_leaves_the_load_alone_when_the_race_is_too_close() -> None:
    built = projected(_PLAN)
    assert projection.what_if(built, 0.2, None).ahead == built.ahead


def test_describe_says_where_the_plan_leads_and_what_more_load_would_change() -> None:
    assert projection.describe(projected(LONGER_PLAN)) == [
        "The plan takes fitness (CTL) from 37 to 47 by 26 Jul and leaves 42 on race "
        "morning, with form (TSB) +17.",
        "ACWR peaks at 1.10 in the week of 15 Jun, under the 1.3 limit.",
        "10% more load from 22 Jun to 12 Jul would leave 43, with ACWR at most 1.14. "
        "Decide that after the test on 21 Jun, and only if nothing hurts.",
    ]


def test_describe_warns_about_a_week_that_ramps_too_fast() -> None:
    heavy = _PLAN.replace("~60 min", "~150 min")
    assert projection.describe(projected(heavy))[1] == (
        "ACWR reaches 1.34 in the week of 8 Jun, over the 1.3 limit: shorten that week."
    )


def test_describe_finds_no_room_for_more_load_at_the_limit() -> None:
    built = projected(LONGER_PLAN)
    assert built.more is not None
    crowded = replace(built, more=replace(built.more, peak_ratio=1.31))
    assert projection.describe(crowded)[2] == (
        "There is no room for more load: 10% more would take ACWR to 1.31."
    )


def test_describe_in_the_taper_only_eases_off() -> None:
    taper = _PLAN.replace("~60 min", "~20 min").replace("| 1:40 |", "| 30 min |")
    assert projection.describe(projected(taper))[0] == (
        "Fitness (CTL) eases from 37 to 30 on race morning, with form (TSB) +15."
    )


def test_project_none_without_recent_training() -> None:
    assert projection.project(_schedule(), _past(), date(2026, 4, 1)) is None


def test_session_loads_cover_every_dated_session_also_the_ones_that_are_over() -> None:
    over = "| Jun 5 | Fri | Easy | 6:00–6:40/km | ≤150 | 30 min |"
    plan = _PLAN.replace("| Jun 8 | Mon | Rest | — | — | Full rest |", over)
    assert projection.session_loads(_schedule(plan), projected(plan)) == {
        date(2026, 6, 5): 30.0,
        date(2026, 6, 9): 120.0,
        date(2026, 6, 10): 40.0,
        date(2026, 6, 11): 40.0,
        date(2026, 6, 14): 150.0,
        date(2026, 6, 23): 40.0,
    }


def test_training_days_tells_workouts_and_long_runs_apart() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    laps = {
        1: ((900, 2500.0), (360, 1350.0), (90, 200.0), (360, 1350.0), (600, 1600.0)),
        3: ((2400, 6666.0),),
        6: ((5400, 15000.0),),
    }
    for day, splits in laps.items():
        store.store_record(
            conn,
            ActivityRecord(
                activity=Activity(
                    source="strava",
                    source_id=SourceId(str(day)),
                    sport_type="Run",
                    start_time_utc=datetime(2026, 6, day, 7, tzinfo=UTC),
                    distance_m=sum(metres for _s, metres in splits),
                    moving_s=sum(seconds for seconds, _m in splits),
                ),
                laps=tuple(
                    Lap(
                        lap_index=n,
                        elapsed_s=seconds,
                        distance_m=metres,
                        avg_pace_s_per_km=seconds / metres * 1000,
                    )
                    for n, (seconds, metres) in enumerate(splits, start=1)
                ),
            ),
        )
    runs = metrics.canonical_run_activities(conn)
    daily = [(date(2026, 6, day), 50.0) for day in laps]
    assert [
        (d.day.day, d.kind, d.minutes)
        for d in projection.training_days(conn, runs, daily)
    ] == [(1, "reps", 38.5), (3, "easy", 40.0), (6, "long", 90.0)]
