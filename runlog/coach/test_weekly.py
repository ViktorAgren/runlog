"""Unit tests for the weekly review."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from runlog.coach import weekly
from runlog.coach.weekly import WeekReview
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, SourceId
from runlog.plan import schedule
from runlog.plan.grading import SteadyGrade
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

    assert (empty.through, empty.weeks) == (None, ())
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
