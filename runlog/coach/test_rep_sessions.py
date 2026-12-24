"""Unit tests for reading interval sessions as they were run."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from runlog.analyze import metrics
from runlog.analyze.streams import StreamSample
from runlog.coach import rep_sessions
from runlog.coach.rep_sessions import RepSession, Thread
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, Lap, SourceId, StreamPoint
from runlog.plan.progress import LapSplit
from runlog.plan.schedule import PlanSchedule, parse_schedule

_PLAN = """# Plan 2026-07-13
| Jul 14 | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |
| Jul 15 | Wed | Easy | 5:30–6:10/km | ≤150 | 65 min |
| Jul 16 | Thu | VO2 | 4:10–4:20/km | 175–185 | 5×[4 min VO2 · 90 s jog] |
| Jul 21 | Tue | Sharpener | 4:06/km | by feel | 6×[90 s @ 4:06/km · 90 s jog] |
| Jul 23 | Thu | Fartlek | by feel | by feel | 8×[1 min on · 1 min jog] |
| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |
"""


def _schedule() -> PlanSchedule:
    return parse_schedule(_PLAN, Path("p.md"), date(2026, 7, 13))


@pytest.mark.parametrize(
    ("day", "expected"),
    [(14, "Threshold"), (15, None), (16, "VO2"), (21, "Goal pace"), (23, None)],
)
def test_planned_thread(day: int, expected: Thread | None) -> None:
    plan = _schedule()
    session = plan.session_on(date(2026, 7, day))
    assert session is not None
    assert rep_sessions.planned_thread(session, plan) == expected


@pytest.mark.parametrize(
    ("kmh", "planned_on", "expected"),
    [
        pytest.param(12.6, None, "Threshold", id="inside a range"),
        pytest.param(12.0, None, "Threshold", id="just under it"),
        pytest.param(13.3, None, "Threshold", id="between two, nearer the slower"),
        pytest.param(13.5, None, "VO2", id="between two, nearer the faster"),
        pytest.param(14.65, None, "Goal pace", id="at goal pace"),
        pytest.param(11.5, None, None, id="too slow for any"),
        pytest.param(16.5, None, None, id="too fast for any"),
        pytest.param(14.65, 16, "VO2", id="planned as VO2"),
        pytest.param(14.1, 14, "VO2", id="other reps than the plan had that day"),
        pytest.param(12.6, 15, "Threshold", id="reps on an easy day"),
    ],
)
def test_thread_of(kmh: float, planned_on: int | None, expected: Thread | None) -> None:
    plan = _schedule()
    planned = plan.session_on(date(2026, 7, planned_on)) if planned_on else None
    assert rep_sessions.thread_of(3600 / kmh, planned, plan) == expected


@pytest.mark.parametrize(
    ("reach_kmh", "expected"), [(None, "VO2"), (13.8, "Threshold")]
)
def test_thread_of_a_session_that_went_past_its_range(
    reach_kmh: float | None, expected: Thread
) -> None:
    plan = _schedule()
    planned = plan.session_on(date(2026, 7, 14))
    assert planned is not None
    planned = replace(planned, reach_kmh=reach_kmh)
    assert rep_sessions.thread_of(3600 / 14.1, planned, plan) == expected


def _splits(laps: Sequence[tuple[int, float | None]]) -> tuple[LapSplit, ...]:
    """Laps by length: fast ones with a highest heart rate, slow ones without."""
    return tuple(
        LapSplit(
            index=n,
            seconds=seconds,
            distance_m=seconds * (5.6 if peak else 2.2),
            pace_s_per_km=1000 / (5.6 if peak else 2.2),
            avg_hr=None,
            max_hr=peak,
        )
        for n, (seconds, peak) in enumerate(laps)
    )


def _stream(beats: Sequence[tuple[int, float | None]]) -> list[StreamSample]:
    return [
        StreamSample(
            offset_s=offset_s,
            distance_m=0.0,
            altitude_m=None,
            lat=None,
            lng=None,
            hr=hr,
            velocity_mps=None,
        )
        for offset_s, hr in beats
    ]


def _beats(reps: list[tuple[int, int]], rep_s: int) -> list[float]:
    """Heart rate every ten seconds: a warm-up, then reps from one value to another."""
    beats = [120.0] * 60
    steps = rep_s // 10
    for first, last in reps:
        beats += [first + (last - first) * n / (steps - 1) for n in range(steps)]
        beats += [140.0] * 9
    return beats


@pytest.mark.parametrize(
    ("rep_s", "reps", "expected"),
    [
        pytest.param(240, [(150, 178)] * 3, 178.0, id="climbs in every rep"),
        pytest.param(90, [(150, 170)] * 3, 170.0, id="climbs in short reps"),
        pytest.param(240, [(150, 178), (150, 179), (176, 176)], 179.0, id="mostly"),
        pytest.param(240, [(150, 178), (176, 176), (176, 176)], None, id="filled in"),
        pytest.param(40, [(140, 170)] * 3, None, id="too short to tell"),
    ],
)
def test_peak_hr_only_when_it_was_recorded(
    rep_s: int, reps: list[tuple[int, int]], expected: float | None
) -> None:
    work = [(rep_s, float(last)) for _first, last in reps]
    laps = [(600, None), *[lap for rep in work for lap in (rep, (90, None))]]
    stream = _stream([(n * 10, hr) for n, hr in enumerate(_beats(reps, rep_s))])
    assert rep_sessions.peak_hr(_splits(laps), stream) == expected


def test_beats_average_heart_rate_every_ten_seconds_of_a_rep() -> None:
    laps = _splits([(600, None), (120, 171.0), (90, None), (120, 168.0)])
    stream = _stream(
        [
            *((599, 120.0), (600, 150.0), (609, 153.0), (610, 160.0), (620, None)),
            *((719, 171.0), (720, 172.0), (809, 140.0), (825, 168.0)),
        ]
    )
    assert rep_sessions.beats(laps, stream) == (
        ((0, 152), (10, 160), (110, 171)),
        ((10, 168),),
    )


def _save(
    conn: sqlite3.Connection,
    day: date,
    laps: Sequence[tuple[int, float]],
    beats: Sequence[float | None],
    *,
    is_indoor: bool = False,
) -> None:
    """A run by its laps in seconds and metres, and heart rate every ten seconds."""
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(day.isoformat()),
                sport_type="Run",
                start_time_utc=datetime(day.year, day.month, day.day, 7, tzinfo=UTC),
                distance_m=sum(metres for _s, metres in laps),
                moving_s=sum(seconds for seconds, _m in laps),
                is_indoor=is_indoor,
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
        ),
    )


def test_load_reads_the_interval_sessions_since_a_day() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    beats = _beats([(150, 172)] * 3, 480)
    reps = [(480, 1600.0), (90, 200.0)] * 3
    for day, laps in (
        (7, [(600, 1700.0), *reps]),
        (14, [(600, 1700.0), *reps]),
        (15, [(1800, 5000.0), (1800, 5000.0)]),  # an easy run
        (17, [(600, 1700.0), *[(240, 960.0), (90, 200.0)] * 5]),
    ):
        recorded = beats if day < 15 else [None] * len(beats)
        _save(conn, date(2026, 7, day), laps, recorded, is_indoor=day < 15)
    runs = metrics.canonical_run_activities(conn)
    ids = {run.start.day: run.activity_id for run in runs}
    plan = _schedule()
    planned = plan.session_on(date(2026, 7, 14))
    assert planned is not None
    found = rep_sessions.load(
        conn, runs, plan, {ids[14]: planned}, since=date(2026, 7, 13)
    )
    assert found == (
        RepSession(
            day=date(2026, 7, 14),
            activity_id=ids[14],
            thread="Threshold",
            count=3,
            rep_s=480,
            pace_s=300.0,
            peak_hr=172.0,
            is_indoor=True,
            is_timed=True,
            beats=(tuple((n * 10, round(150 + 22 * n / 47)) for n in range(48)),) * 3,
        ),
        RepSession(
            day=date(2026, 7, 17),
            activity_id=ids[17],
            thread="VO2",
            count=5,
            rep_s=240,
            pace_s=250.0,
            peak_hr=None,
            is_indoor=False,
            is_timed=False,
            beats=(),
        ),
    )
    assert [round(session.kmh, 1) for session in found] == [12.0, 14.4]


@pytest.mark.parametrize(
    ("is_indoor", "is_planned", "is_timed"),
    [(True, False, True), (False, True, True), (False, False, False)],
)
def test_load_knows_reps_are_timed_on_a_belt_and_in_the_plan(
    is_indoor: bool, is_planned: bool, is_timed: bool
) -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    plan, laps = _schedule(), [(600, 1700.0), *[(480, 1600.0), (90, 200.0)] * 3]
    _save(conn, date(2026, 7, 14), laps, [], is_indoor=is_indoor)
    (run,) = metrics.canonical_run_activities(conn)
    planned = {run.activity_id: plan.sessions[0]} if is_planned else {}
    (found,) = rep_sessions.load(conn, [run], plan, planned, since=date(2026, 7, 13))
    assert (found.is_indoor, found.is_timed) == (is_indoor, is_timed)


@pytest.mark.parametrize(
    ("day", "kmh", "rep_s", "peak", "expected"),
    [
        pytest.param(18, 12.6, 240, 176, "VO2", id="over the threshold range"),
        pytest.param(18, 12.6, 240, 175, "Threshold", id="at the top of it"),
        pytest.param(18, 11.5, 240, 165, "Threshold", id="too slow by now"),
        pytest.param(18, 11.5, 240, 164, None, id="and too easy"),
        pytest.param(18, 14.1, 240, 170, "VO2", id="as fast as VO2 is now"),
        pytest.param(18, 12.6, 110, 180, "Threshold", id="too short to tell"),
        pytest.param(18, 12.6, 240, None, "Threshold", id="no heart rate"),
        pytest.param(19, 12.6, 240, 180, "Threshold", id="eight weeks before the plan"),
    ],
)
def test_load_goes_by_heart_rate_long_before_the_plan(
    day: int, kmh: float, rep_s: int, peak: int | None, expected: Thread | None
) -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    laps = [(600, 1500.0), *[(rep_s, rep_s * kmh / 3.6), (90, 150.0)] * 3]
    beats = _beats([(140, peak or 140)] * 3, rep_s)
    _save(conn, date(2026, 5, day), laps, beats if peak else [None] * len(beats))
    runs = metrics.canonical_run_activities(conn)
    (found,) = rep_sessions.load(conn, runs, _schedule(), {}, since=date(2026, 5, 1))
    assert found.thread == expected


def test_threshold_hr_is_what_the_plan_ends_on() -> None:
    later = "| Jul 28 | Tue | Threshold | 4:35–4:45/km | 168–178 | 2×[8 min T] |\n"
    plans = [
        parse_schedule(text, Path("p.md"), date(2026, 7, 13))
        for text in (_PLAN, _PLAN + later, _PLAN.replace("| Threshold |", "| Easy |"))
    ]
    assert [rep_sessions.threshold_hr(plan) for plan in plans] == [
        (165, 175),
        (168, 178),
        None,
    ]
