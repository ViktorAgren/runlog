"""Unit tests for the weekly review."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from runlog.analyze import metrics
from runlog.coach import daily, weekly
from runlog.coach.progression import NextSpeed
from runlog.coach.weekly import WeekReview
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, Lap, SourceId, StreamPoint
from runlog.plan import schedule
from runlog.plan.grading import RepGrade, SteadyGrade
from runlog.plan.test_adherence import _PLAN, _easy, _threshold


def _plan() -> schedule.PlanSchedule:
    return schedule.parse_schedule(_PLAN, Path("p.md"), date(2026, 7, 13))


def _statuses(week: WeekReview) -> list[tuple[int, str, int | None]]:
    return [
        (r.session.day.day, r.status, r.run.day.day if r.run else None)
        for r in week.sessions
    ]


def test_review_weeks_covers_the_finished_week_and_the_one_under_way() -> None:
    runs = [
        *(_threshold(14), _easy(15, 60), _easy(17, 35), _easy(18, 60)),
        *(_easy(19, 25), _easy(20, 34)),
    ]
    finished, current = weekly.review_weeks(_plan(), runs, date(2026, 7, 20))
    assert (_statuses(finished), _statuses(current)) == (
        [
            (13, "MOVED", 17),
            (14, "DONE", 14),
            (15, "DONE", 15),
            (16, "MISSED", None),
            (18, "DONE", 18),
            (19, "MISSED", None),  # 25 minutes was not the long run
        ],
        [(20, "DONE", 20), (21, "OPEN", None)],
    )
    assert (finished.monday, finished.runs, finished.unplanned) == (
        date(2026, 7, 13),
        tuple(runs[:5]),
        (runs[4],),
    )


def test_review_weeks_on_sunday_shows_only_the_week_that_ends() -> None:
    weeks = weekly.review_weeks(_plan(), [_easy(19, 110)], date(2026, 7, 19))
    assert [week.monday for week in weeks] == [date(2026, 7, 13)]


@pytest.mark.parametrize(
    ("today", "still_open"),
    [
        (14, {13, 14, 15, 16, 18, 19}),
        (17, {13, 14, 15, 16, 18, 19}),  # Friday is still free
        (18, {18, 19}),
        (19, {19}),
    ],
)
def test_review_weeks_calls_a_session_missed_once_no_day_is_free(
    today: int, still_open: set[int]
) -> None:
    (week,) = weekly.review_weeks(_plan(), [], date(2026, 7, today))
    assert {r.session.day.day for r in week.sessions if r.status == "OPEN"} == (
        still_open
    )


def test_review_weeks_leaves_a_session_still_ahead_to_its_own_day() -> None:
    # Tuesday's easy hour could pass for Wednesday's, but Wednesday is yet to come.
    runs = [_easy(13, 35), _easy(14, 60)]
    (week,) = weekly.review_weeks(_plan(), runs, date(2026, 7, 14))
    assert (_statuses(week)[:3], week.unplanned) == (
        [(13, "DONE", 13), (14, "OPEN", None), (15, "OPEN", None)],
        (runs[1],),
    )


def test_review_plan_goes_on_past_the_week_under_way() -> None:
    runs = [_easy(13, 35), _threshold(14)]
    current, ahead = weekly.review_plan(_plan(), runs, date(2026, 7, 14))
    assert (_statuses(current), _statuses(ahead)) == (
        [
            *((13, "DONE", 13), (14, "DONE", 14), (15, "OPEN", None)),
            *((16, "OPEN", None), (18, "OPEN", None), (19, "OPEN", None)),
        ],
        [(20, "OPEN", None), (21, "OPEN", None)],
    )


def test_build_weekly_grades_up_to_the_last_day_with_data(tmp_path: Path) -> None:
    conn = store.connect(tmp_path / "runlog.db")
    store.init_db(conn)
    empty = weekly.build_weekly(conn, _plan(), date(2026, 7, 21))

    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("r1"),
                sport_type="Run",
                start_time_utc=datetime(2026, 7, 19, 8, tzinfo=UTC),
                distance_m=18000.0,
                moving_s=6480,
                avg_pace_s_per_km=360.0,
                avg_hr=144.0,
                max_hr=149.0,
            )
        ),
    )
    card = weekly.build_weekly(conn, _plan(), date(2026, 7, 21))

    assert (empty.through, empty.weeks, empty.speeds) == (None, (), ())
    # Jul 20 and 21 are unknown, so that week is not under review yet.
    assert (card.through, [week.monday.day for week in card.weeks]) == (
        date(2026, 7, 19),
        [13],
    )
    assert card.weeks[0].sessions[-1].grade == SteadyGrade(
        pace_s_per_km=360.0,
        pace_verdict="IN BAND",
        avg_hr=144.0,
        peak_hr=149.0,
        hr_verdict="UNDER CAP",
        finish=None,
    )


def _threshold_record(day: date, kmh: float = 12.5) -> ActivityRecord:
    """Three 8 min reps, with heart rate climbing to 168 in each."""
    rep = (480, 480 * kmh / 3.6)
    laps = [(900, 2500.0), *[rep, (90, 200.0)] * 3, (600, 1500.0)]
    beats = [120.0] * 90
    for _rep in range(3):
        beats += [150.0] * 24 + [168.0] * 24 + [140.0] * 9
    return ActivityRecord(
        activity=Activity(
            source="strava",
            source_id=SourceId(day.isoformat()),
            sport_type="Run",
            start_time_utc=datetime(day.year, day.month, day.day, 8, tzinfo=UTC),
            distance_m=sum(metres for _s, metres in laps),
            moving_s=sum(seconds for seconds, _m in laps),
        ),
        laps=tuple(
            Lap(
                lap_index=n,
                elapsed_s=seconds,
                distance_m=metres,
                avg_pace_s_per_km=seconds / metres * 1000,
            )
            for n, (seconds, metres) in enumerate(laps)
        ),
        stream=tuple(
            StreamPoint(offset_s=n * 10, distance_m=n * 30.0, hr=hr)
            for n, hr in enumerate(beats)
        ),
    )


def _time_trial(day: date) -> ActivityRecord:
    """An even 5 km in 20:50."""
    return ActivityRecord(
        activity=Activity(
            source="strava",
            source_id=SourceId(day.isoformat()),
            sport_type="Run",
            start_time_utc=datetime(day.year, day.month, day.day, 8, tzinfo=UTC),
            distance_m=5000.0,
            moving_s=1250,
        ),
        stream=tuple(StreamPoint(offset_s=t, distance_m=4.0 * t) for t in range(1251)),
    )


def test_load_so_far_puts_the_runs_next_to_the_plan(tmp_path: Path) -> None:
    conn = store.connect(tmp_path / "runlog.db")
    store.init_db(conn)
    ran = date(2026, 7, 14)
    a_year_before = date(2025, 7, 14)
    for day in (a_year_before - timedelta(days=1), a_year_before, ran):
        store.store_record(conn, _threshold_record(day))
    plan = _plan()
    later = replace(plan.sessions[1], day=date(2026, 7, 28))
    plan = replace(plan, sessions=(*plan.sessions, later))
    runs = metrics.canonical_run_activities(conn)
    workouts = daily.plan_workouts(conn, plan, runs, 190.0, 50.0)

    so_far = weekly.load_so_far(conn, plan, runs, workouts, date(2026, 7, 19))

    assert so_far is not None
    assert (
        so_far.through,
        so_far.weeks,
        [(session.day, session.thread) for session in so_far.history],
        so_far.speeds,
    ) == (
        ran,
        weekly.review_plan(plan, workouts, ran),
        [(a_year_before, "Threshold"), (ran, "Threshold")],
        (
            NextSpeed(
                zone="Threshold",
                day=date(2026, 7, 28),
                kmh=12.7,
                is_past_range=False,
                reason="ROOM",
                proposed=None,
                ran_on=ran,
                ran_kmh=12.5,
                peak_hr=168.0,
                hr_middle=170,
                hr_high=175,
            ),
        ),
    )
    card = weekly.build_weekly(conn, plan, date(2026, 7, 19), 190.0, 50.0)
    assert card.speeds == so_far.speeds


def test_build_weekly_lets_speeds_follow_the_line_to_the_goal(tmp_path: Path) -> None:
    conn = store.connect(tmp_path / "runlog.db")
    store.init_db(conn)
    store.store_record(conn, _time_trial(date(2026, 6, 1)))
    store.store_record(conn, _threshold_record(date(2026, 7, 14), kmh=13.4))
    plan = schedule.parse_schedule(
        f"{_PLAN}| Jul 28 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T] |\n"
        "| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |\n",
        Path("p.md"),
        date(2026, 7, 13),
    )

    card = weekly.build_weekly(conn, plan, date(2026, 7, 19), 190.0, 50.0)

    grade = card.weeks[0].sessions[1].grade
    assert isinstance(grade, RepGrade)
    # The range ends at 12.8 km/h, and 13.9 goes with the race.
    assert (
        grade.pace_verdict,
        [(speed.day, speed.kmh, speed.is_past_range) for speed in card.speeds],
    ) == ("WITHIN REACH", [(date(2026, 7, 28), 13.6, True)])


def test_load_so_far_none_without_dated_sessions(tmp_path: Path) -> None:
    conn = store.connect(tmp_path / "runlog.db")
    store.init_db(conn)
    store.store_record(conn, _threshold_record(date(2026, 7, 14)))
    runs = metrics.canonical_run_activities(conn)
    undated = replace(_plan(), sessions=())
    assert weekly.load_so_far(conn, undated, runs, [], date(2026, 7, 19)) is None
