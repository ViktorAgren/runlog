"""Unit tests for the dated markdown schedule parser."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from runlog.domain import RaceGoal
from runlog.plan import schedule

_PLAN_SNIPPET = """# 3k Training Plan — Revised 2026-07-16 (mid-block update)

## Training zones (current — supersede the old table)

| Zone | Pace | HR | RPE | Purpose |
|---|---|---|---|---|
| Recovery | 6:25–7:08/km | 123–137 | 2–3 | Easy shakeout / recovery |
| Interval | 4:26–4:37/km | 182–193 | 8–9 | VO2max repeats |

## Week 3

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jul 17 | Fri | Rest | — | — | Full rest |
| Jul 23 | Thu | Intervals (VO2) | 4:26–4:37/km | 182–193 | WU 2 km + 5×1000 m, 400 m jog + CD · 9 km |
| Jul 26 | Sun | Reps + GRP intro | Rep 4:04–4:15 / GRP 4:00 | by feel | WU 2 km · 6×400 m @ Rep · 8 km |
| Aug 30 | Sun | RACE — 3 km | target 4:00/km | max | km1 ~4:06 · km2 ~4:02 · km3 all-in |
"""


def _parse(text: str = _PLAN_SNIPPET) -> schedule.PlanSchedule:
    return schedule.parse_schedule(text, Path("plan.md"), date(2026, 7, 16))


def test_parses_dated_session_row() -> None:
    session = _parse().session_on(date(2026, 7, 23))
    assert session == schedule.PlannedSession(
        day=date(2026, 7, 23),
        weekday="Thu",
        kind="Intervals (VO2)",
        pace_low_s=266.0,
        pace_high_s=277.0,
        hr_low=182,
        hr_high=193,
        pace_text="4:26–4:37/km",
        hr_text="182–193",
        description="WU 2 km + 5×1000 m, 400 m jog + CD · 9 km",
        is_rest=False,
        is_race=False,
    )


def test_rest_row() -> None:
    session = _parse().session_on(date(2026, 7, 17))
    assert session is not None
    assert (
        session.is_rest,
        session.pace_low_s,
        session.hr_low,
        session.description,
    ) == (True, None, None, "Full rest")


def test_race_row_and_distance() -> None:
    parsed = _parse()
    race = parsed.race
    assert race is not None
    assert (race.is_race, race.day, race.pace_low_s, race.pace_high_s) == (
        True,
        date(2026, 8, 30),
        240.0,
        240.0,
    )
    assert (race.hr_low, race.hr_text) == (None, "max")
    assert parsed.race_goal == RaceGoal(
        day=date(2026, 8, 30), distance_m=3000.0, target_s=720.0
    )


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            "| **Aug 30** | **Sun** | **🏁 10k RACE** | **4:00/km (40:00)** | max | go |",
            RaceGoal(day=date(2026, 8, 30), distance_m=10000.0, target_s=2400.0),
        ),
        (
            "| Aug 30 | Sun | 5k RACE | by feel | max | go |",
            RaceGoal(day=date(2026, 8, 30), distance_m=5000.0, target_s=None),
        ),
        ("| Aug 30 | Sun | Race-pace reps | 4:00/km | max | 5×1 km |", None),
        ("| Aug 30 | Sun | 10k CHECKPOINT | by feel | max | TT |", None),
    ],
)
def test_race_goal_reads_the_race_row(row: str, expected: RaceGoal | None) -> None:
    assert _parse(f"# Plan 2026-07-16\n{row}\n").race_goal == expected


@pytest.mark.parametrize(
    ("kind", "distance_m"),
    [
        ("🏁 10k RACE", 10000.0),
        ("10k CHECKPOINT (TM)", 10000.0),
        ("5 km TT", 5000.0),
        ("5k TIME TRIAL", 5000.0),
        ("RACE", None),
        ("Race-pace 10k", None),
        ("Easy", None),
    ],
)
def test_test_distance_reads_races_and_time_trials(
    kind: str, distance_m: float | None
) -> None:
    session = _parse(f"| Jul 23 | Thu | {kind} | by feel | max | go |").sessions[0]
    assert session.test_distance_m == distance_m


def test_compound_pace_takes_first_band() -> None:
    session = _parse().session_on(date(2026, 7, 26))
    assert session is not None
    assert (session.pace_low_s, session.pace_high_s) == (244.0, 255.0)
    assert (session.hr_low, session.hr_text) == (None, "by feel")


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("4:26–4:37/km", (266.0, 277.0)),
        ("4:26-4:37/km", (266.0, 277.0)),  # plain hyphen
        ("target 4:00/km", (240.0, 240.0)),
        ("Rep 4:04–4:15 / GRP 4:00", (244.0, 255.0)),
        ("by feel", (None, None)),
        ("—", (None, None)),
        ("", (None, None)),
    ],
)
def test_pace_cell_grammar(
    cell: str, expected: tuple[float | None, float | None]
) -> None:
    assert schedule.parse_pace(cell) == expected


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("182–193", (182, 193)),
        ("172-179", (172, 179)),
        ("≤150 (Z2)", (None, 150)),
        ("<150", (None, 150)),
        ("max", (None, None)),
        ("by feel", (None, None)),
        ("—", (None, None)),
    ],
)
def test_hr_cell_grammar(cell: str, expected: tuple[int | None, int | None]) -> None:
    assert schedule._parse_hr(cell) == expected


def test_year_rollover_for_december_plan() -> None:
    text = (
        "# Plan — Revised 2026-12-20\n\n"
        "| Date | Day | Type | Pace | HR | Session |\n"
        "|---|---|---|---|---|---|\n"
        "| Dec 22 | Tue | Easy | 5:39–6:25/km | 144–162 | 6 km |\n"
        "| Jan 4 | Mon | Easy | 5:39–6:25/km | 144–162 | 6 km |\n"
    )
    parsed = schedule.parse_schedule(text, Path("p.md"), date(2026, 12, 20))
    assert [s.day for s in parsed.sessions] == [date(2026, 12, 22), date(2027, 1, 4)]


def test_dates_stay_in_order_whenever_the_plan_was_edited() -> None:
    text = """| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Dec 30 | Wed | Easy | 6:00-6:40/km | ≤150 | 60 min |
| Jan 4 | Mon | Easy | 6:00-6:40/km | ≤150 | 60 min |
| Jul 25 | Sun | 10k RACE | 3:54/km | max | go |
| Jul 24 | Sat | Rest | — | — | a later table may go back in time |
"""
    expected = [
        date(2026, 12, 30),
        date(2027, 1, 4),
        date(2027, 7, 24),
        date(2027, 7, 25),
    ]
    edits = (date(2026, 12, 13), date(2027, 1, 10), date(2027, 5, 20))
    assert [
        [s.day for s in schedule.parse_schedule(text, Path("p.md"), day).sessions]
        for day in edits
    ] == [expected] * 3


def test_a_day_the_month_does_not_have_is_not_a_session() -> None:
    text = "| Feb 30 | Tue | Easy | 6:00-6:40/km | ≤150 | 60 min |"
    assert _parse(text).sessions == ()


def test_zone_table_and_headers_are_skipped() -> None:
    # The snippet contains the zones table and header/separator rows; only the
    # four dated session rows must parse.
    assert len(_parse().sessions) == 4


def test_undated_legacy_plan_yields_empty_schedule() -> None:
    text = (
        "| Day | Type | Venue | Pace | HR | Session |\n"
        "|---|---|---|---|---|---|\n"
        "| Mon | Rest | — | — | — | Full rest |\n"
    )
    parsed = schedule.parse_schedule(text, Path("plan.md"), date(2026, 7, 16))
    assert parsed.sessions == ()


def test_find_active_plan_picks_newest_mtime(tmp_path: Path) -> None:
    old = tmp_path / "plan-old.md"
    new = tmp_path / "plan-new.md"
    old.write_text("x")
    new.write_text("y")
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))
    assert schedule.find_active_plan(tmp_path) == new


def test_find_active_plan_none_when_empty(tmp_path: Path) -> None:
    assert schedule.find_active_plan(tmp_path) is None


def _session(description: str, hr: str = "≤150 (Z2)") -> schedule.PlannedSession:
    row = f"| Jul 23 | Thu | Session | 5:00/km | {hr} | {description} |"
    session = _parse(f"# Plan 2026-07-16\n{row}\n").session_on(date(2026, 7, 23))
    assert session is not None
    return session


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        (
            "WU 15 min + 4×[6 min T · 90 s jog] + 6×30 s fast + CD 10 min",
            schedule.RepSet(count=4, seconds=360),
        ),
        ("WU + 8×[90 s @ 4:00/km · 90 s jog]", schedule.RepSet(count=8, seconds=90)),
        ("WU + 3x[2.5 min hard · 1 min jog]", schedule.RepSet(count=3, seconds=150)),
        ("60 min + 6×20 s strides", None),
    ],
)
def test_rep_set_reads_the_main_set(
    description: str, expected: schedule.RepSet | None
) -> None:
    assert _session(description).rep_set == expected


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        (
            "1:45; last 15 min @ Marathon 4:55–5:10/km (11.6–12.2 km/h, Z3)",
            schedule.Finish(seconds=900, pace_low_s=295.0, pace_high_s=310.0),
        ),
        ("1:30 relaxed — no hard finish", None),
    ],
)
def test_finish_reads_the_faster_closing_stretch(
    description: str, expected: schedule.Finish | None
) -> None:
    assert _session(description).finish == expected


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("1:45; last 15 min @ Marathon 4:55–5:10/km (11.6–12.2 km/h, Z3)", "1:45"),
        ("1:30 relaxed — no hard finish", "1:30 relaxed — no hard finish"),
    ],
)
def test_without_finish_keeps_the_length_of_the_run(
    description: str, expected: str
) -> None:
    session = _session(description)
    assert session.without_finish() == replace(session, description=expected)


@pytest.mark.parametrize(
    ("hr", "capped"), [("≤150 (Z2)", True), ("build 168–178", False), ("max", False)]
)
def test_is_hr_capped_only_with_a_ceiling_and_no_floor(hr: str, capped: bool) -> None:
    assert _session("60 min", hr).is_hr_capped is capped


@pytest.mark.parametrize(
    ("low_s", "reach_kmh", "expected"),
    [
        pytest.param(280.0, None, 280.0, id="nothing to reach for"),
        pytest.param(280.0, 12.0, 280.0, id="the range goes further"),
        pytest.param(280.0, 15.0, 240.0, id="past the range"),
        pytest.param(None, 15.0, None, id="by feel"),
    ],
)
def test_fastest_s_goes_past_the_range_as_far_as_the_reach(
    low_s: float | None, reach_kmh: float | None, expected: float | None
) -> None:
    session = replace(_session("60 min"), pace_low_s=low_s, reach_kmh=reach_kmh)
    assert session.fastest_s == expected


@pytest.mark.parametrize(
    ("description", "minutes"),
    [
        ("WU 15 min + 4×[6 min T · 90 s jog] + CD 10 min · ~55 min", 55.0),
        ("60 min + 6×20 s strides", 60.0),
        ("1:45; last 15 min @ Marathon 4:55–5:10/km", 105.0),
        ("25–30 min very easy, or rest", 25.0),
        ("8 km + 4×20 s strides", None),
        ("WU 15 min easy + 4×20 s strides → 10 km", None),
    ],
)
def test_session_minutes(description: str, minutes: float | None) -> None:
    assert _session(description).minutes == minutes


def test_outline_gives_the_hours_of_weeks_without_dated_sessions() -> None:
    parsed = _parse("""# Plan 2026-06-01

| Phase | Weeks | Dates | Focus | Weekly hrs |
|---|---|---|---|---|
| **1 · Base** | 1–2 | Jun 1 – Jun 14 | easy | ~5:00 |
| **2 · Build** | 3–5 | Jun 15 – Jul 5 | hard | ~6:00 → 7:00 (W5 lighter) |
| **3 · Taper** | 6–7 | Jul 6 – Jul 18 | sharp | ~5:00 → 3:00 race wk |

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jun 3 | Wed | Easy | 6:00–6:40/km | ≤150 | 60 min |
| Jul 18 | Sat | 10k RACE | 4:06/km | max | go |
""")
    assert [(week.monday, round(week.minutes)) for week in parsed.outline] == [
        (date(2026, 6, 8), 300),
        (date(2026, 6, 15), 360),
        (date(2026, 6, 22), 390),
        (date(2026, 6, 29), 336),  # a lighter week is four fifths of a full one
        (date(2026, 7, 6), 300),
    ]


@pytest.mark.parametrize(
    "row",
    [
        "| 9 | Feb 8–14 | Specific intro | 5×[3 min @ 3:54] | Tue 6×5 min |",
        "| 3 | Jul 5 – Jun 15 | backwards | ~6:00 |",
        "| 3 | Jun 15 – Jul 5 | no hours |",
    ],
)
def test_outline_ignores_rows_without_dates_and_hours(row: str) -> None:
    assert _parse(row).outline == ()


def test_phases_are_named_after_the_overview_rows() -> None:
    parsed = _parse("""# Plan 2026-06-01
| **1 · Base + Speed** | 1–2 | Wed Jun 3 | easy | ~5:00 |
| **1 · Base + Speed** | 1–2 | Jun 3 – Jun 14 | easy | ~5:00 |
| Build | 3–5 | Jun 15 – Jul 5 | hard | ~6:00 → 7:00 (W5 lighter) |
| Jun 3 | Wed | Easy | 6:00–6:40/km | ≤150 | 60 min |
""")
    assert parsed.phases == (
        schedule.Phase(monday=date(2026, 6, 1), name="Base + Speed"),
        schedule.Phase(monday=date(2026, 6, 15), name="Build"),
    )


def test_belt_speeds_come_from_the_zone_table() -> None:
    parsed = _parse("""# Plan 2026-06-01
| Zone | Pace | Treadmill @1% | HR |
|---|---|---|---|
| Easy | 5:30–6:10/km | 9.7–10.9 km/h · **set 10.0** | ≤150 |
| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · **set 14** | 175–185 |
| **Goal pace** | **4:06/km** | **14.6 km/h** | max |

**Set** = the belt speed.
""")
    assert parsed.belt_speeds == (
        schedule.BeltSpeed(zone="Easy", kmh=10.0),
        schedule.BeltSpeed(zone="Interval (VO2)", kmh=14.0),
    )
    assert [parsed.belt_kmh(zone) for zone in ("easy", "vo2", "threshold")] == [
        10.0,
        14.0,
        None,
    ]


def test_belt_speeds_carry_the_effort_of_their_zone() -> None:
    parsed = _parse("""# Plan 2026-06-01
| Zone | Pace | Treadmill @1% | HR | RPE |
|---|---|---|---|---|
| Easy | 5:30–6:10/km | 9.7–10.9 km/h · **set 10.0** | ≤150 | 3 |
| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · **set 12.6** | 165–175 | 6–7 |
| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · **set 14.1** | 175–185 | hard |
""")
    assert [parsed.rpe(zone) for zone in ("easy", "threshold", "vo2", "rep")] == [
        "3",
        "6–7",
        None,
        None,
    ]


def test_notes_are_the_first_italics_below_a_week() -> None:
    parsed = _parse("""# Plan 2026-06-01

*Written before any week, so about none of them.*

### Week 1 — Base

| Jun 3 | Wed | Easy | 6:00–6:40/km | ≤150 | 60 min |
| Jun 7 | Sun | Long | 6:00–6:40/km | ≤150 | 1:30 |

Watch: 60 min easy.

*Easy running only, so **keep it slow**:
`Wed` is the longer day.*

*A second note is left out.*

### Week 2 — Build

| Jun 10 | Wed | Easy | 6:00–6:40/km | ≤150 | 65 min |

*Not* a note, as only *some* of it is in italics.

### Week 3 — Lighter

| Jun 17 | Wed | Easy | 6:00–6:40/km | ≤150 | 40 min |

*Less of everything.*

### Race week

| Jun 24 | Wed | Easy | 6:00–6:40/km | ≤150 | 30 min |

## Advice

*About the whole plan, not the race week.*
""")
    assert parsed.notes == (
        schedule.WeekNote(
            monday=date(2026, 6, 1),
            text="Easy running only, so keep it slow: Wed is the longer day.",
        ),
        schedule.WeekNote(monday=date(2026, 6, 15), text="Less of everything."),
    )
