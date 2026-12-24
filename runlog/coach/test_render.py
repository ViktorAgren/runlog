"""Golden-ish tests for the plain-text card rendering."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from runlog.analyze.analytics import EffortRecord
from runlog.analyze.forecast import RaceForecast
from runlog.analyze.readiness import ReadinessDay
from runlog.analyze.records import RecordEvent
from runlog.analyze.test_road_page import FALLING, build_road
from runlog.coach import render
from runlog.coach.daily import EffortLine, Guidance, LastCard, TodayCard
from runlog.coach.limiters import LimiterCard, LimiterFinding
from runlog.coach.progression import NextSpeed
from runlog.coach.test_paces import proposed
from runlog.coach.test_projection import LONGER_PLAN, projected
from runlog.coach.weekly import SessionReview, WeeklyCard, WeekReview
from runlog.domain import ActivityId, RaceGoal
from runlog.plan.grading import (
    FinishGrade,
    RaceGrade,
    RepGrade,
    SessionGrade,
    SteadyGrade,
)
from runlog.plan.progress import WorkoutDetail
from runlog.plan.schedule import PlannedSession

_ENGINE_RX = (
    "Two quality days a week: LT2 threshold and vVO2max reps (3-5 min) to lift "
    "the aerobic ceiling."
)
_SPEED_RX = "Weekly neuromuscular speed: strides / short reps (10-20 x 100-200 m)."
_DURABILITY_RX = (
    "Progress the long run and add tempo-finish long runs; hold weekly "
    "aerobic volume to build fatigue resistance."
)
_SPEED_REASON = "short-distance efforts +5% vs your CS curve · D' 200 m reserve"
_NEXT_SPEED = NextSpeed(
    zone="Threshold",
    day=date(2026, 7, 21),
    kmh=12.8,
    is_past_range=False,
    reason="ROOM",
    proposed=None,
    ran_on=date(2026, 7, 14),
    ran_kmh=12.6,
    peak_hr=169.0,
    hr_middle=170,
    hr_high=175,
)


def _session() -> PlannedSession:
    return PlannedSession(
        day=date(2026, 7, 16),
        weekday="Thu",
        kind="Tempo",
        pace_low_s=295.0,
        pace_high_s=309.0,
        hr_low=172,
        hr_high=179,
        pace_text="4:55-5:09/km",
        hr_text="172-179",
        description="WU + 2x2.5 km @ Threshold",
        is_rest=False,
        is_race=False,
    )


def test_render_today_full_card() -> None:
    card = TodayCard(
        day=date(2026, 7, 17),
        readiness=ReadinessDay(
            date(2026, 7, 17), 62.0, {"resting_hr": 0.8, "hrv_sdnn": -0.2}
        ),
        yesterday_trimp=84.0,
        trimp_pctile=78.0,
        tsb=-13.4,
        acwr=1.21,
        session=PlannedSession(
            day=date(2026, 7, 17),
            weekday="Fri",
            kind="Rest",
            pace_low_s=None,
            pace_high_s=None,
            hr_low=None,
            hr_high=None,
            pace_text="—",
            hr_text="—",
            description="Full rest",
            is_rest=True,
            is_race=False,
        ),
        guidance=Guidance("REST", ("plan calls for rest",)),
        forecast=RaceForecast(
            goal=RaceGoal(day=date(2026, 8, 30), distance_m=3000.0, target_s=720.0),
            predicted_s=761.0,
            low_s=742.0,
            high_s=785.0,
            basis=EffortRecord("5k", 5000.0, 1392.0, date(2026, 7, 9)),
        ),
        load_through=date(2026, 7, 16),
        fresh_records=(),
        standing_records=(
            RecordEvent(date(2026, 5, 10), "1k", "all_time", 221.0, "1k 3:41"),
            RecordEvent(date(2026, 7, 9), "5k", "all_time", 1392.0, "5k 23:12"),
        ),
    )
    text = render.render_today(card)
    assert text.splitlines() == [
        "TODAY — Fri 2026-07-17",
        "Readiness   62.0  (normal 40-60)",
        "  markers   resting_hr +0.8 · hrv_sdnn -0.2",
        "Yesterday   TRIMP 84 (78th pctile 90d) · TSB -13.4 · ACWR 1.21",
        "Plan        Rest — Full rest",
        "Guidance    REST — plan calls for rest",
        "Race        3 km on 2026-08-30 (44 d): 12:41 if raced today "
        "(12:22-13:05, from 5k 23:12 on 9 Jul) · goal 12:00",
        "PBs         1k 3:41 · 5k 23:12",
    ]


def test_render_today_shows_new_records_when_fresh() -> None:
    card = TodayCard(
        day=date(2026, 7, 17),
        readiness=None,
        yesterday_trimp=None,
        trimp_pctile=None,
        tsb=None,
        acwr=None,
        session=None,
        guidance=Guidance("GO", ("recovered and absorbing load",)),
        forecast=None,
        load_through=None,
        fresh_records=(
            RecordEvent(date(2026, 7, 16), "5k", "all_time", 1392.0, "5k 23:12"),
        ),
        standing_records=(),
    )
    assert "Records     NEW all-time 5k 23:12" in render.render_today(card)


def test_render_today_sparse() -> None:
    card = TodayCard(
        day=date(2026, 7, 17),
        readiness=None,
        yesterday_trimp=None,
        trimp_pctile=None,
        tsb=None,
        acwr=None,
        session=None,
        guidance=Guidance("EASY", ("no green light — default easy",)),
        forecast=None,
        load_through=None,
        fresh_records=(),
        standing_records=(),
    )
    assert render.render_today(card).splitlines() == [
        "TODAY — Fri 2026-07-17",
        "Readiness   —",
        "Yesterday   —",
        "Plan        no active plan schedule",
        "Guidance    EASY — no green light — default easy",
    ]


def _detail() -> WorkoutDetail:
    return WorkoutDetail(
        activity_id=ActivityId(1),
        day=date(2026, 7, 16),
        weekday="Thu",
        kind="Quality",
        distance_km=7.10,
        moving_s=2172,
        avg_pace_s_per_km=306.0,
        avg_hr=168.0,
        max_hr=181.0,
        easy_pct=41.0,
        moderate_pct=22.0,
        hard_pct=37.0,
        gap_pace_s_per_km=302.0,
        negative_split_pct=1.8,
        elevation_gain_m=40.0,
    )


def test_render_today_says_when_the_data_ends() -> None:
    card = TodayCard(
        day=date(2026, 7, 17),
        readiness=None,
        yesterday_trimp=None,
        trimp_pctile=None,
        tsb=-4.0,
        acwr=1.1,
        session=None,
        guidance=Guidance("EASY", ("no green light — default easy",)),
        forecast=None,
        load_through=date(2026, 7, 14),
        fresh_records=(),
        standing_records=(),
    )
    assert render.render_today(card).splitlines()[2:4] == [
        "Yesterday   TSB -4.0 · ACWR 1.10",
        "Data        ends Tue 14 Jul: later days are unknown, import a newer export",
    ]


def test_render_today_puts_the_belt_speed_below_the_plan() -> None:
    card = TodayCard(
        day=date(2026, 7, 21),
        readiness=None,
        yesterday_trimp=None,
        trimp_pctile=None,
        tsb=None,
        acwr=None,
        session=_session(),
        guidance=Guidance("GO", ("recovered and absorbing load",)),
        forecast=None,
        load_through=None,
        fresh_records=(),
        standing_records=(),
    )
    assert render.render_today(card, _NEXT_SPEED).splitlines()[3:] == [
        "Plan        Tempo — WU + 2x2.5 km @ Threshold",
        "Belt        12.8 km/h, up from 12.6. Every rep on 14 Jul was finished with "
        "heart rate at 170 or lower, so there's room.",
        "Guidance    GO — recovered and absorbing load",
    ]


def _last_card(session: PlannedSession, grade: SessionGrade | None) -> LastCard:
    return LastCard(
        detail=_detail(),
        km_splits=(352.0, 310.0, 298.0),
        session=session,
        grade=grade,
        efforts=(
            EffortLine("1k", 262.0, 221.0, is_pb=False),
            EffortLine("5k", 1498.0, 1498.0, is_pb=True),
        ),
    )


def test_render_last_full_card() -> None:
    grade = RepGrade(
        planned=3,
        full=2,
        paces=(300.0, 301.4),
        pace_s_per_km=300.7,
        pace_verdict="IN BAND",
        peak_hr=181.0,
        hr_verdict="ABOVE BAND",
    )
    assert render.render_last(_last_card(_session(), grade)).splitlines() == [
        "LAST RUN — Thu 2026-07-16 · Quality · 7.10 km · 36:12 · 5:06/km · HR 168/181",
        "Splits      5:52  5:10  4:58",
        "Pacing      GAP 5:02/km · negative split +1.8% · zones E 41 / M 22 / H 37 %",
        "Plan        Tempo (Jul 16): WU + 2x2.5 km @ Threshold",
        "  reps      2 of 3 · 5:00 5:01",
        "  pace      4:55-5:09/km → 5:01  IN BAND",
        "  hr        172-179 → peak 181  ABOVE BAND",
        "Efforts     1k 4:22 (PB 3:41) · 5k 24:58 PB!",
    ]


def test_render_last_says_when_faster_is_fine() -> None:
    grade = RepGrade(
        planned=2,
        full=2,
        paces=(290.0, 290.0),
        pace_s_per_km=290.0,
        pace_verdict="WITHIN REACH",
        peak_hr=176.0,
        hr_verdict="IN BAND",
    )
    assert render.render_last(_last_card(_session(), grade)).splitlines()[5] == (
        "  pace      4:55-5:09/km → 4:50  FASTER (fine, the line to your goal asks "
        "for it)"
    )


_LONG_RUN = replace(
    _session(),
    kind="Long",
    hr_low=None,
    hr_high=150,
    pace_text="5:30-6:10/km",
    hr_text="≤150 (Z2)",
    description="1:45; last 15 min @ Marathon 4:55-5:10/km",
)
_STEADY = SteadyGrade(
    pace_s_per_km=390.0,
    pace_verdict="SLOWER",
    avg_hr=145.0,
    peak_hr=152.0,
    hr_verdict="UNDER CAP ON AVERAGE",
    finish=FinishGrade(
        seconds=900.0, pace_s_per_km=300.0, pace_verdict="IN BAND", avg_hr=162.0
    ),
)


@pytest.mark.parametrize(
    ("grade", "expected"),
    [
        (
            _STEADY,
            [
                "  pace      5:30-6:10/km → 6:30  SLOWER (fine, HR leads)",
                "  hr        ≤150 (Z2) → avg 145, peak 152  UNDER CAP ON AVERAGE",
                "  finish    15:00 at 5:00/km, HR 162  IN BAND",
            ],
        ),
        (
            replace(_STEADY, avg_hr=None, peak_hr=None, hr_verdict=None, finish=None),
            [
                "  pace      5:30-6:10/km → 6:30  SLOWER (fine, HR leads)",
                "  hr        ≤150 (Z2) → not recorded",
                "  finish    no faster lap at the end",
            ],
        ),
        (None, ["  not graded: the laps don't show the planned session"]),
    ],
)
def test_render_last_long_run(grade: SessionGrade | None, expected: list[str]) -> None:
    lines = render.render_last(_last_card(_LONG_RUN, grade)).splitlines()
    assert lines[4:-1] == expected


def test_render_last_shows_the_time_of_a_time_trial() -> None:
    session = replace(_session(), kind="5k TT", description="WU → 5k → CD")
    grade = RaceGrade(distance_m=5000.0, seconds=1290.0, avg_hr=176.4)
    lines = render.render_last(_last_card(session, grade)).splitlines()
    assert lines[4:-1] == ["  result    5k in 21:30 · 4:18/km · HR 176"]


def test_render_last_without_a_band() -> None:
    session = replace(
        _session(),
        kind="Easy",
        pace_low_s=None,
        pace_high_s=None,
        hr_low=None,
        hr_high=None,
        pace_text="by feel",
        hr_text="—",
        description="easy 6 km",
    )
    grade = replace(_STEADY, pace_verdict=None, hr_verdict=None, finish=None)
    lines = render.render_last(_last_card(session, grade)).splitlines()
    assert lines[4:-1] == [
        "  pace      by feel → 6:30  no band",
        "  hr        — → avg 145, peak 152  no band",
    ]


def test_render_last_grades_nothing_on_a_rest_day() -> None:
    rest = replace(_session(), kind="Rest", description="Full rest", is_rest=True)
    lines = render.render_last(_last_card(rest, None)).splitlines()
    assert lines[3:-1] == ["Plan        Rest (Jul 16): Full rest"]


def test_render_road_answers_whether_the_goal_is_on_track() -> None:
    assert render.render_road(build_road((FALLING,)), 190.0).splitlines() == [
        "ROAD TO 41:00 — BEHIND",
        "Your 10k on 2 Jul took 42:31 and the line asked for 42:04: 0:27 behind.",
        "Next: 10k on Sun 2 Aug. The line asks for 41:00 (4:06/km). Your runs so far "
        "predict 43:19 (43:12-43:26).",
        "That prediction scales your 5k on 1 Jun, run at 89% of your maximum heart "
        "rate. A race sits at 90% or more, so it likely understates you.",
        "12.7 km/h   reps · HR 164 on 22 Jun · falling over 4 sessions since 1 Jun",
    ]


@pytest.mark.parametrize(
    ("vdot", "last_line"),
    [
        (47.0, "Put them in the plan from Tue 21 Jul with: runlog paces --apply"),
        (
            45.0,  # nothing would move
            "Heart-rate bands stay: they are built on a maximum of 190, and this test "
            "peaked at 188.",
        ),
    ],
)
def test_render_goal_proposes_paces_after_a_test(vdot: float, last_line: str) -> None:
    road = build_road()
    text = render.render_goal(road, proposed(vdot), None, 190.0)
    lines = text.removeprefix(render.render_road(road, 190.0)).splitlines()
    assert (lines[:3], lines[-1]) == (
        ["", "", "YOUR PACES AFTER THE 5K ON 18 JUL"],
        last_line,
    )


def test_render_goal_ends_with_where_the_plan_leads() -> None:
    road = build_road()
    alone = render.render_goal(road, None, None, 190.0)
    with_plan = render.render_goal(road, None, projected(LONGER_PLAN), 190.0)
    assert (alone, with_plan.splitlines()[-4:]) == (
        render.render_road(road, 190.0),
        [
            "THE PLAN AHEAD",
            "The plan takes fitness (CTL) from 37 to 47 by 26 Jul and leaves 42 on "
            "race morning, with form (TSB) +17.",
            "ACWR peaks at 1.10 in the week of 15 Jun, under the 1.3 limit.",
            "10% more load from 22 Jun to 12 Jul would leave 43, with ACWR at most "
            "1.14. Decide that after the test on 21 Jun, and only if nothing hurts.",
        ],
    )


def test_render_weekly_shows_what_came_of_every_session() -> None:
    reps = RepGrade(
        planned=2,
        full=2,
        paces=(300.0, 302.0),
        pace_s_per_km=301.0,
        pace_verdict="IN BAND",
        peak_hr=176.0,
        hr_verdict="IN BAND",
    )
    tempo = replace(_session(), description="2×[12 min T · 90 s jog] · ~40 min")
    moved = replace(_LONG_RUN, day=date(2026, 7, 13), description="35 min")
    extra = replace(_detail(), day=date(2026, 7, 18), avg_hr=None)
    week = WeekReview(
        monday=date(2026, 7, 13),
        sessions=(
            SessionReview(
                session=moved,
                status="MOVED",
                run=replace(_detail(), day=date(2026, 7, 17), moving_s=2100),
                grade=replace(_STEADY, finish=None),
            ),
            SessionReview(session=tempo, status="DONE", run=_detail(), grade=reps),
            SessionReview(
                session=replace(tempo, day=date(2026, 7, 14)),
                status="MISSED",
                run=None,
                grade=None,
            ),
            SessionReview(
                session=replace(_LONG_RUN, day=date(2026, 7, 19)),
                status="OPEN",
                run=None,
                grade=None,
            ),
        ),
        runs=(_detail(), replace(_detail(), moving_s=2100), extra),
        unplanned=(extra,),
    )
    card = WeeklyCard(
        day=date(2026, 7, 19),
        plan="p.md",
        through=date(2026, 7, 18),
        weeks=(week,),
        speeds=(_NEXT_SPEED,),
    )
    assert render.render_weekly(card).splitlines() == [
        "WEEKLY REVIEW — Sun 2026-07-19 · data through Sat 18 Jul",
        "",
        "WEEK OF 13 Jul · 2 of 4 sessions · 21.3 km · 1:47:24 (plan 3:40:00)",
        "Mon 13 Jul  Long · MOVED to Fri 17 Jul · 7.1 km · 35:00 (plan 35:00)",
        "  pace      5:30-6:10/km → 6:30  SLOWER (fine, HR leads)",
        "  hr        ≤150 (Z2) → avg 145, peak 152  UNDER CAP ON AVERAGE",
        "Thu 16 Jul  Tempo · DONE · 7.1 km · 36:12 (plan 40:00)",
        "  reps      2 of 2 · 5:00 5:02",
        "  pace      4:55-5:09/km → 5:01  IN BAND",
        "  hr        172-179 → peak 176  IN BAND",
        "Tue 14 Jul  Tempo · MISSED",
        "Sun 19 Jul  Long · TO DO · 1:45; last 15 min @ Marathon 4:55-5:10/km",
        "            5:30-6:10/km · HR ≤150 (Z2)",
        "Also ran    Sat 18 Jul · 7.1 km · 36:12 · 5:06/km",
        "",
        "NEXT SPEEDS",
        "Tue 21 Jul  Threshold · 12.8 km/h, up from 12.6. Every rep on 14 Jul was "
        "finished with heart rate at 170 or lower, so there's room.",
    ]


@pytest.mark.parametrize(
    ("through", "expected"),
    [
        (None, "Nothing to review: no runs in the database yet."),
        (
            date(2026, 7, 18),
            "WEEKLY REVIEW — Sun 2026-07-19 · data through Sat 18 Jul\n"
            "p.md has no dated sessions for these weeks.",
        ),
    ],
)
def test_render_weekly_without_a_week(through: date | None, expected: str) -> None:
    card = WeeklyCard(
        day=date(2026, 7, 19), plan="p.md", through=through, weeks=(), speeds=()
    )
    assert render.render_weekly(card) == expected


def test_render_limiters_full_card() -> None:
    card = LimiterCard(
        day=date(2026, 11, 17),
        primary="speed",
        findings=(
            LimiterFinding(
                "speed",
                2.0,
                (_SPEED_REASON,),
                _SPEED_RX,
            ),
            LimiterFinding(
                "engine", 0.0, ("VDOT 60.0, rising (+0.5/mo) over 4 tests",), _ENGINE_RX
            ),
            LimiterFinding(
                "durability",
                0.0,
                ("fatigue resistance near reference",),
                _DURABILITY_RX,
            ),
            LimiterFinding(
                "structure",
                0.0,
                ("distribution & consistency on track",),
                "Hold the 80/20 structure and weekly consistency.",
            ),
        ),
        confidence="high",
        confidence_note=None,
        short_gap_pct=5.0,
        long_gap_pct=0.0,
    )
    assert render.render_limiters(card).splitlines() == [
        "LIMITERS — Tue 2026-11-17 · confidence high",
        "Primary     Speed (sev 2.0)",
        "Curve       short +5% · long +0% vs CS prediction",
        f"Speed       2.0 · {_SPEED_REASON}",
        f"  do        {_SPEED_RX}",
        "Engine      0.0 · VDOT 60.0, rising (+0.5/mo) over 4 tests",
        f"  do        {_ENGINE_RX}",
        "Durability  0.0 · fatigue resistance near reference",
        f"  do        {_DURABILITY_RX}",
        "Structure   0.0 · distribution & consistency on track",
        "  do        Hold the 80/20 structure and weekly consistency.",
    ]


def test_render_limiters_low_confidence_shows_note_and_no_curve() -> None:
    card = LimiterCard(
        day=date(2026, 11, 17),
        primary="structure",
        findings=(
            LimiterFinding(
                "structure",
                2.0,
                ("only 66% easy (Seiler ~80%), PI 2.3",),
                "Shift to ~80/20: raise easy-run time, keep hard days hard.",
            ),
            LimiterFinding(
                "engine",
                0.0,
                ("engine trend unavailable (need 2+ CS windows)",),
                _ENGINE_RX,
            ),
            LimiterFinding(
                "speed",
                0.0,
                ("speed vs curve unavailable (need 3+ effort distances)",),
                _SPEED_RX,
            ),
            LimiterFinding(
                "durability",
                0.0,
                ("fatigue resistance near reference",),
                _DURABILITY_RX,
            ),
        ),
        confidence="low",
        confidence_note="limited by missing best efforts at 3+ distances",
        short_gap_pct=None,
        long_gap_pct=None,
    )
    lines = render.render_limiters(card).splitlines()
    assert lines[:3] == [
        "LIMITERS — Tue 2026-11-17 · confidence low",
        "Primary     Structure (sev 2.0)",
        "Note        limited by missing best efforts at 3+ distances",
    ]
    assert not any(line.startswith("Curve") for line in lines)


def test_plan_prompt_note_targets_significant_limiters_and_drops_the_rest() -> None:
    card = LimiterCard(
        day=date(2026, 11, 17),
        primary="speed",
        findings=(
            LimiterFinding("speed", 2.0, (_SPEED_REASON,), _SPEED_RX),
            LimiterFinding(
                "durability", 1.0, ("fatigue fade 8% vs ref",), _DURABILITY_RX
            ),
            LimiterFinding("engine", 0.0, ("VDOT 60.0 rising",), _ENGINE_RX),
            LimiterFinding("structure", 0.0, ("distribution on track",), "Hold 80/20."),
        ),
        confidence="low",
        confidence_note="need best efforts at 3+ distances",
        short_gap_pct=5.0,
        long_gap_pct=0.0,
    )
    assert render.plan_prompt_note(card).splitlines() == [
        "PRIMARY LIMITER: speed (severity 2.0/3, confidence low) — bias the plan's "
        "emphasis toward fixing it.",
        "- confidence note: need best efforts at 3+ distances",
        f"- speed (2.0/3): {_SPEED_REASON} → {_SPEED_RX}",
        f"- durability (1.0/3): fatigue fade 8% vs ref → {_DURABILITY_RX}",
    ]


def test_plan_prompt_note_reports_no_clear_limiter_when_all_low() -> None:
    card = LimiterCard(
        day=date(2026, 11, 17),
        primary="engine",
        findings=(
            LimiterFinding("engine", 0.3, ("engine near curve",), _ENGINE_RX),
            LimiterFinding("speed", 0.0, ("speed near curve",), _SPEED_RX),
        ),
        confidence="high",
        confidence_note=None,
        short_gap_pct=None,
        long_gap_pct=None,
    )
    assert render.plan_prompt_note(card) == (
        "PRIMARY LIMITER: none clear — every axis sits near the athlete's "
        "performance curve (strongest: engine 0.3/3). Keep the plan balanced; "
        "there is no single weakness to target."
    )
