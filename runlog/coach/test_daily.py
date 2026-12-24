"""Unit tests for the coaching-card assembly and guidance rule."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from runlog.coach import daily
from runlog.coach.test_weekly import _threshold_record, _time_trial
from runlog.db import store
from runlog.domain import (
    Activity,
    ActivityRecord,
    HealthMetric,
    Lap,
    SourceId,
    StreamPoint,
)
from runlog.plan import schedule
from runlog.plan.grading import RepGrade, SteadyGrade


class TestGuidance:
    @pytest.mark.parametrize(
        ("kwargs", "action", "reason_fragment"),
        [
            (
                {"planned_rest": True, "readiness_score": 80},
                "REST",
                "plan calls for rest",
            ),
            ({"red_flag": True, "readiness_score": 80}, "REST", "red flag"),
            ({"readiness_score": 30}, "REST", "well below normal"),
            ({"readiness_score": 40}, "EASY", "below normal band"),
            ({"readiness_score": 70, "tsb": -30}, "EASY", "deep fatigue"),
            ({"readiness_score": 70, "acwr": 1.6}, "EASY", "load spike"),
            (
                {"readiness_score": 50, "trimp_pctile": 95},
                "EASY",
                "big day yesterday",
            ),
            (
                {"readiness_score": 62, "tsb": -10, "acwr": 1.1},
                "GO",
                "recovered and absorbing",
            ),
            ({}, "EASY", "default easy"),  # all None
            ({"readiness_score": 50}, "EASY", "default easy"),  # mid, no green
        ],
    )
    def test_rule_table(
        self, kwargs: dict[str, object], action: str, reason_fragment: str
    ) -> None:
        base: dict[str, object] = {
            "readiness_score": None,
            "red_flag": False,
            "tsb": None,
            "acwr": None,
            "trimp_pctile": None,
            "planned_rest": False,
        }
        base.update(kwargs)
        result = daily.guidance_for(**base)  # type: ignore[arg-type]
        assert result.action == action
        assert any(reason_fragment in r for r in result.reasons)

    def test_rest_wins_over_easy_when_both_trigger(self) -> None:
        # Low readiness (REST) plus a load spike (EASY): REST is the action, but
        # both reasons are recorded.
        result = daily.guidance_for(
            readiness_score=30,
            red_flag=False,
            tsb=None,
            acwr=1.6,
            trimp_pctile=None,
            planned_rest=False,
        )
        assert result.action == "REST"
        assert any("load spike" in r for r in result.reasons)


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(connection)
    return connection


def _add_run(
    conn: sqlite3.Connection, when: datetime, speed_mps: float, avg_hr: float
) -> None:
    seconds = int(6000 / speed_mps)
    stream = tuple(
        StreamPoint(
            offset_s=i, distance_m=speed_mps * i, hr=avg_hr, velocity_mps=speed_mps
        )
        for i in range(seconds + 1)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(when.isoformat()),
                sport_type="Run",
                start_time_utc=when,
                distance_m=6000.0,
                moving_s=seconds,
                avg_pace_s_per_km=1000 / speed_mps,
                avg_hr=avg_hr,
            ),
            stream=stream,
        ),
    )


_SCHEDULE_MD = """# Plan — Revised 2026-07-16

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jul 17 | Fri | Rest | — | — | Full rest |
| Aug 30 | Sun | RACE — 3 km | target 4:00/km | max | race |
"""


def test_build_today_uses_plan_rest_day(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 7, 15, 7, tzinfo=UTC), 4.0, 150.0)
    sched = schedule.parse_schedule(_SCHEDULE_MD, Path("p.md"), date(2026, 7, 16))

    card = daily.build_today(conn, sched, date(2026, 7, 17), hr_max=193.0)
    assert card.session is not None and card.session.is_rest
    assert card.guidance.action == "REST"
    assert "plan calls for rest" in card.guidance.reasons


def test_build_today_without_schedule(conn: sqlite3.Connection) -> None:
    _add_run(conn, datetime(2026, 7, 15, 7, tzinfo=UTC), 4.0, 150.0)
    card = daily.build_today(conn, None, date(2026, 7, 17), hr_max=193.0)
    assert card.session is None
    assert card.forecast is None
    assert card.guidance.action in {"REST", "EASY", "GO"}


def test_build_last_none_without_runs(conn: sqlite3.Connection) -> None:
    assert daily.build_last(conn, None, date(2026, 7, 17)) is None


def test_build_last_pairs_run_date_with_plan(conn: sqlite3.Connection) -> None:
    # A run on Jul 17 must pair with the Jul 17 session, not today's (Jul 20).
    _add_run(conn, datetime(2026, 7, 17, 7, tzinfo=UTC), 4.0, 150.0)
    sched = schedule.parse_schedule(_SCHEDULE_MD, Path("p.md"), date(2026, 7, 16))

    card = daily.build_last(conn, sched, date(2026, 7, 20), hr_max=193.0)
    assert card is not None
    assert card.session is not None
    assert card.session.day == date(2026, 7, 17)


def test_build_last_grades_the_run_against_its_bands(
    conn: sqlite3.Connection,
) -> None:
    _add_run(conn, datetime(2026, 7, 16, 7, tzinfo=UTC), 4.0, 150.0)
    row = "| Jul 16 | Thu | Easy | 4:00–4:20/km | ≤145 (Z2) | 25 min |"
    sched = schedule.parse_schedule(row, Path("p.md"), date(2026, 7, 16))

    card = daily.build_last(conn, sched, date(2026, 7, 16), hr_max=193.0)
    assert card is not None
    assert card.grade == SteadyGrade(
        pace_s_per_km=250.0,
        pace_verdict="IN BAND",
        avg_hr=150.0,
        peak_hr=None,
        hr_verdict="OVER CAP",
        finish=None,
    )


def _lap(index: int, seconds: int, metres: float) -> Lap:
    return Lap(
        lap_index=index,
        elapsed_s=seconds,
        distance_m=metres,
        avg_pace_s_per_km=seconds / metres * 1000,
    )


def test_build_last_grades_a_moved_session_against_its_own_plan(
    conn: sqlite3.Connection,
) -> None:
    # Tuesday's threshold run on Wednesday, when the plan asks for an easy run.
    laps = [(900, 2500.0), (480, 1600.0), (90, 200.0), (480, 1600.0), (600, 1500.0)]
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("moved"),
                sport_type="Run",
                start_time_utc=datetime(2026, 7, 15, 7, tzinfo=UTC),
                distance_m=7400.0,
                moving_s=2550,
            ),
            laps=tuple(_lap(i, *lap) for i, lap in enumerate(laps)),
        ),
    )
    rows = (
        "| Jul 14 | Tue | Threshold | 4:55–5:05/km | 165–175 | 2×[8 min T · 90 s] |\n"
        "| Jul 15 | Wed | Easy | 6:00–6:40/km | ≤145 | 45 min |"
    )
    sched = schedule.parse_schedule(rows, Path("p.md"), date(2026, 7, 14))

    card = daily.build_last(conn, sched, date(2026, 7, 15), hr_max=193.0)
    assert card is not None and card.session is not None
    assert (card.session.day, card.grade) == (
        date(2026, 7, 14),
        RepGrade(
            planned=2,
            full=2,
            paces=(300.0, 300.0),
            pace_s_per_km=300.0,
            pace_verdict="IN BAND",
            peak_hr=None,
            hr_verdict=None,
        ),
    )


def _resting_hr(day: date) -> HealthMetric:
    return HealthMetric(
        "resting_hr", datetime(day.year, day.month, day.day, 6, tzinfo=UTC), 53.0
    )


def test_build_last_lets_a_session_go_past_its_range(conn: sqlite3.Connection) -> None:
    store.store_record(conn, _time_trial(date(2026, 6, 1)))
    store.store_record(conn, _threshold_record(date(2026, 7, 14), kmh=13.4))
    rows = (
        "| Jul 14 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T] |\n"
        "| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |"
    )
    sched = schedule.parse_schedule(rows, Path("p.md"), date(2026, 7, 14))

    card = daily.build_last(conn, sched, date(2026, 7, 14), hr_max=190.0)
    assert card is not None and isinstance(card.grade, RepGrade)
    assert card.grade.pace_verdict == "WITHIN REACH"


def test_build_today_counts_a_known_rest_day_toward_form(
    conn: sqlite3.Connection,
) -> None:
    _add_run(conn, datetime(2026, 7, 10, 7, tzinfo=UTC), 4.0, 150.0)
    unknown = daily.build_today(conn, None, date(2026, 7, 12), hr_max=193.0)
    store.insert_health_metrics(
        conn, [_resting_hr(date(2026, 7, 10)), _resting_hr(date(2026, 7, 12))]
    )
    rested = daily.build_today(conn, None, date(2026, 7, 12), hr_max=193.0)

    # Without health data past it, a day with no run may just not be imported.
    assert (unknown.load_through, rested.load_through) == (
        date(2026, 7, 10),
        date(2026, 7, 11),
    )
    # After one run form is load x (1/42 - 1/7); a rest day scales the two terms by
    # 41/42 and 6/7, which leaves 5/6 of it.
    assert unknown.tsb is not None
    assert rested.tsb == pytest.approx(unknown.tsb * 5 / 6, abs=0.1)


def test_build_today_forecast_and_health(conn: sqlite3.Connection) -> None:
    # A short block of runs plus resting-HR data -> a populated card with a
    # race forecast (from the plan's race row) and a resolved TSB.
    for i in range(20):
        _add_run(
            conn, datetime(2026, 7, 1, 7, tzinfo=UTC) + timedelta(days=i), 4.0, 150.0
        )
    store.insert_health_metrics(
        conn,
        [
            HealthMetric(
                "resting_hr", datetime(2026, 7, 1, tzinfo=UTC) + timedelta(days=i), 53.0
            )
            for i in range(20)
        ],
    )
    sched = schedule.parse_schedule(_SCHEDULE_MD, Path("p.md"), date(2026, 7, 16))

    card = daily.build_today(conn, sched, date(2026, 7, 21), hr_max=193.0)
    assert card.forecast is not None
    assert card.forecast.goal == sched.race_goal
    assert card.tsb is not None
