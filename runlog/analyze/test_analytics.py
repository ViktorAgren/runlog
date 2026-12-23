"""Unit tests for the high-level analytics calculations."""

from __future__ import annotations

import itertools
import math
import sqlite3
from datetime import UTC, date, datetime, timedelta

import pytest

from runlog.analyze import analytics, metrics
from runlog.analyze.metrics import Run
from runlog.analyze.streams import StreamSample
from runlog.db import store
from runlog.domain import (
    Activity,
    ActivityId,
    ActivityRecord,
    Lap,
    SourceId,
    StreamPoint,
)
from runlog.plan.progress import LapSplit


def _run(
    when: datetime,
    *,
    avg_hr: float | None = 150.0,
    moving_s: int = 1800,
    distance_m: float = 5000.0,
) -> Run:
    return Run(
        activity_id=ActivityId(1),
        source="strava",
        start=when,
        distance_m=distance_m,
        moving_s=moving_s,
        avg_pace_s_per_km=moving_s / (distance_m / 1000),
        avg_hr=avg_hr,
        max_hr=None,
    )


def test_linear_trend_recovers_slope() -> None:
    points = [(date(2026, 1, 1), 10.0), (date(2026, 1, 11), 20.0)]
    trend = analytics.linear_trend(points)
    assert trend is not None
    assert (round(trend.slope_per_day, 3), round(trend.r, 3)) == (1.0, 1.0)


def test_run_trimp_matches_banister_formula() -> None:
    run = _run(datetime(2026, 1, 1), avg_hr=150.0, moving_s=3600)
    # HRr = (150-50)/(190-50) = 0.714..., TRIMP = 60 * HRr * 0.64 * e^(1.92*HRr)
    hrr = (150 - 50) / (190 - 50)
    expected = 60 * hrr * 0.64 * math.exp(1.92 * hrr)
    got = analytics.run_trimp(run, hr_max=190.0, hr_rest=50.0)
    assert got is not None and math.isclose(got, expected, rel_tol=1e-9)


def test_acwr_requires_an_established_chronic_base() -> None:
    base = date(2026, 1, 1)
    # 40 days elapsed but only 5 active days -> chronic base never established.
    sparse = [(base + timedelta(days=d), 100.0) for d in (0, 7, 14, 21, 39)]
    assert analytics.acwr_series(sparse) == []
    # 40 consecutive active days -> ACWR emits once the 28-day base fills.
    dense = [(base + timedelta(days=d), 50.0) for d in range(40)]
    assert analytics.acwr_series(dense)


def test_correlation_matrix_recovers_perfect_relationships() -> None:
    a = [(date(2026, 1, d), float(d)) for d in range(1, 11)]
    b = [(date(2026, 1, d), float(d) * 2) for d in range(1, 11)]  # +1 with a
    c = [(date(2026, 1, d), -float(d)) for d in range(1, 11)]  # -1 with a
    labels, matrix = analytics.correlation_matrix([("a", a), ("b", b), ("c", c)])
    assert labels == ["a", "b", "c"]
    assert matrix[0][0] == 1.0
    assert matrix[0][1] is not None and round(matrix[0][1], 6) == 1.0
    assert matrix[0][2] is not None and round(matrix[0][2], 6) == -1.0
    assert matrix[1][2] == matrix[2][1]  # symmetric


def test_correlation_matrix_none_on_low_overlap() -> None:
    a = [(date(2026, 1, 1), 1.0)]
    b = [(date(2026, 2, 1), 1.0)]
    _labels, matrix = analytics.correlation_matrix([("a", a), ("b", b)])
    assert matrix[0][1] is None


def test_run_trimp_uses_female_coefficients() -> None:
    run = _run(datetime(2026, 1, 1), avg_hr=150.0, moving_s=3600)
    hrr = (150 - 50) / (190 - 50)
    expected = 60 * hrr * 0.86 * math.exp(1.67 * hrr)
    got = analytics.run_trimp(run, hr_max=190.0, hr_rest=50.0, sex="female")
    assert got is not None and math.isclose(got, expected, rel_tol=1e-9)


def test_trimp_coefficients_default_to_male() -> None:
    assert analytics.trimp_coefficients(None) == (0.64, 1.92)
    assert analytics.trimp_coefficients("male") == (0.64, 1.92)
    assert analytics.trimp_coefficients("female") == (0.86, 1.67)


def test_daily_trimp_threads_sex() -> None:
    runs = [_run(datetime(2026, 1, 1), avg_hr=150.0, moving_s=3600)]
    male = analytics.daily_trimp(runs, 190.0, 50.0)
    female = analytics.daily_trimp(runs, 190.0, 50.0, sex="female")
    assert male[0][1] != female[0][1]


def test_performance_management_ewma_and_form() -> None:
    daily = [(date(2026, 1, 1), 100.0)]
    pmc = analytics.performance_management(daily)
    # First day: form uses pre-load balance (0), then CTL/ATL take one EWMA step.
    first = pmc[0]
    assert (round(first.fitness, 4), round(first.fatigue, 4), first.form) == (
        round(100 / 42, 4),
        round(100 / 7, 4),
        0.0,
    )


def test_acwr_ratio_after_warmup() -> None:
    # 28 days at 50 TRIMP/day -> acute mean == chronic mean -> ratio 1.0.
    daily = [(date(2026, 1, 1) + timedelta(days=i), 50.0) for i in range(28)]
    series = analytics.acwr_series(daily)
    assert series[-1][1] == 1.0


def test_performance_management_runs_on_through_rest_days() -> None:
    pmc = analytics.performance_management(
        [(date(2026, 1, 1), 42.0)], through=date(2026, 1, 3)
    )
    assert [
        (p.day.day, round(p.fitness, 3), round(p.fatigue, 3), round(p.form, 3))
        for p in pmc
    ] == [(1, 1.0, 6.0, 0.0), (2, 0.976, 5.143, -5.0), (3, 0.953, 4.408, -4.167)]


def test_acwr_series_runs_on_through_rest_days() -> None:
    base = date(2026, 1, 1)
    daily = [(base + timedelta(days=d), 70.0) for d in range(28)]
    # Two days off: five loaded days in the last 7, 26 in the last 28.
    series = analytics.acwr_series(daily, through=base + timedelta(days=29))
    assert series[-1] == (base + timedelta(days=29), round((5 / 7) / (26 / 28), 2))


def test_daily_trimp_credits_a_run_without_hr_like_runs_at_its_pace() -> None:
    start = datetime(2026, 6, 1, 7)
    easy = [_run(start + timedelta(days=d), avg_hr=130.0) for d in range(5)]
    hard = [
        _run(start + timedelta(days=5 + d), avg_hr=175.0, moving_s=1200)
        for d in range(5)
    ]
    unscored = _run(start + timedelta(days=10), avg_hr=None, moving_s=1860)
    daily = dict(analytics.daily_trimp([*easy, *hard, unscored], 190.0, 50.0))
    easy_load = analytics.run_trimp(easy[0], 190.0, 50.0)
    assert easy_load is not None
    assert round(daily[date(2026, 6, 11)], 6) == round(easy_load * 1860 / 1800, 6)


def test_daily_trimp_skips_a_run_without_hr_when_nothing_recent_compares() -> None:
    old = _run(datetime(2026, 1, 1, 7))
    unscored = _run(datetime(2026, 6, 1, 7), avg_hr=None)
    assert [d for d, _ in analytics.daily_trimp([old, unscored], 190.0, 50.0)] == [
        date(2026, 1, 1)
    ]


@pytest.mark.parametrize(
    ("distance_m", "expected"),
    [
        (400.0, (2, 4)),  # the fast part in the middle
        (1000.0, (0, 5)),
        (1004.0, (0, 5)),  # 4 m short of it
        (1006.0, None),
    ],
)
def test_effort_stretch_finds_the_fastest_part_or_one_a_little_short(
    distance_m: float, expected: tuple[int, int] | None
) -> None:
    points = [(0, 0.0), (100, 200.0), (200, 400.0), (250, 600.0), (300, 800.0)]
    run = [*points, (400, 1000.0)]
    assert analytics.effort_stretch(run, distance_m) == expected


def _recording(*parts: tuple[int, int, int]) -> list[tuple[int, float]]:
    """Points from how many steps there were of so many seconds and metres."""
    steps = [
        (seconds, metres) for count, seconds, metres in parts for _ in range(count)
    ]
    at_s = itertools.accumulate((seconds for seconds, _metres in steps), initial=0)
    covered_m = itertools.accumulate((metres for _s, metres in steps), initial=0)
    return [(at, float(metres)) for at, metres in zip(at_s, covered_m, strict=True)]


_WALK, _RUN = (10, 2, 2), (249, 2, 8)  # 20 m, and 1,992 m at 4 m/s


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        pytest.param([_WALK, _RUN], (10, 259), id="a walk before"),
        pytest.param([_RUN, _WALK], (0, 249), id="a walk after"),
        pytest.param(
            [(8, 2, 2), (1, 0, 0), (2, 2, 2), _RUN],
            (11, 260),
            id="a walk with a point recorded twice",
        ),
        pytest.param([_WALK, (248, 2, 8)], (7, 258), id="at most 10 m may be missing"),
        pytest.param([(248, 2, 8), _WALK], (0, 251), id="nor more than 10 m after it"),
        pytest.param([(10, 2, 5), _RUN], (8, 259), id="running, only slower"),
        pytest.param(
            [(125, 2, 8), (10, 2, 0), (125, 2, 8)], (0, 260), id="a stop on the way"
        ),
    ],
)
def test_effort_stretch_leaves_out_the_walk_around_two_kilometres(
    parts: list[tuple[int, int, int]], expected: tuple[int, int]
) -> None:
    assert analytics.effort_stretch(_recording(*parts), 2000.0) == expected


@pytest.mark.parametrize(
    ("parts", "target_m", "expected"),
    [
        pytest.param([_RUN], 1500.0, 375.0, id="no point at the finish"),
        pytest.param([_RUN], 2000.0, 500.0, id="a few metres short"),
        pytest.param([_WALK, _RUN, _WALK], 2000.0, 500.0, id="short, then a walk"),
        pytest.param([(248, 2, 8)], 2000.0, None, id="too short"),
    ],
)
def test_best_effort_seconds_times_exactly_the_distance(
    parts: list[tuple[int, int, int]], target_m: float, expected: float | None
) -> None:
    assert analytics.best_effort_seconds(_recording(*parts), target_m) == expected


def test_best_effort_seconds_sliding_window() -> None:
    # 1 m/s for 100 s covering 100 m: fastest 50 m takes 50 s.
    points = [(t, float(t)) for t in range(0, 101)]
    assert analytics.best_effort_seconds(points, 50.0) == 50.0


def test_best_effort_seconds_rejects_stream_glitch() -> None:
    # Corrupted stream: 1000 m appears in 1 s (impossibly fast) -> rejected;
    # a real 1000 m at 4 m/s (250 s) is accepted.
    glitch = [(0, 0.0), (1, 1000.0)]
    real = [(t, float(t) * 4) for t in range(0, 300)]
    assert (
        analytics.best_effort_seconds(glitch, 1000.0),
        analytics.best_effort_seconds(real, 1000.0),
    ) == (None, 250.0)


def test_best_effort_seconds_ignores_mid_stream_teleport() -> None:
    # 300 s at 3 m/s (real), then a GPS teleport dumps 200 m in 1 s, then more
    # real running. The fastest 200 m must be the clean ~66.7 s, never the
    # teleport-inflated window that would read far too fast.
    real = [(t, float(t) * 3) for t in range(0, 301)]
    teleport = [(301, real[-1][1] + 200.0)]  # +200 m in 1 s
    after = [(301 + t, teleport[0][1] + t * 3) for t in range(1, 60)]
    seconds = analytics.best_effort_seconds([*real, *teleport, *after], 200.0)
    assert seconds is not None
    # 200 m at 3 m/s = 66.67 s; the sampled window lands at 67 s, never <30.
    assert seconds >= 60.0


@pytest.mark.parametrize(
    ("jump_m", "target_m", "expected"),
    [
        (24.0, 5000.0, 1245.0),  # within 0.5% of 5 km: ordinary GPS error
        (26.0, 5000.0, 1250.0),  # over 0.5%: only the 4,976 m before it count
        (36.0, 5010.0, None),  # and those are too short for this
        (24.0, 1000.0, 250.0),  # the same jump would flatter a short effort
    ],
)
def test_best_effort_seconds_admits_only_gps_sized_jumps(
    jump_m: float, target_m: float, expected: float | None
) -> None:
    steady = [(t, float(t) * 4) for t in range(1245)]  # 4976 m at 4 m/s
    points = [*steady, (1245, 4976.0 + jump_m)]
    assert analytics.best_effort_seconds(points, target_m) == expected


def _add_run_with_stream(
    conn: sqlite3.Connection, when: datetime, speed_mps: float, key: str
) -> None:
    seconds = int(2000 / speed_mps)
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=speed_mps * i, velocity_mps=speed_mps)
        for i in range(seconds + 1)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(key),
                sport_type="Run",
                start_time_utc=when,
                distance_m=2000.0,
                moving_s=seconds,
                avg_pace_s_per_km=1000 / speed_mps,
            ),
            stream=stream,
        ),
    )


def test_run_effort_series_per_run_values() -> None:
    # Two runs: the second is slower. Unlike best_effort_progressions (monotone),
    # run_effort_series must report the slower value for the second run.
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    _add_run_with_stream(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), 5.0, "a")  # 200s/1k
    _add_run_with_stream(conn, datetime(2026, 6, 8, 7, tzinfo=UTC), 4.0, "b")  # 250s/1k
    runs = metrics.canonical_run_activities(conn)

    series = analytics.run_effort_series(conn, runs, 1000.0)
    assert series == [(date(2026, 6, 1), 200.0), (date(2026, 6, 8), 250.0)]


def test_best_effort_records_uses_continuous_segments() -> None:
    # A single 2 km run at a constant 5 m/s: 1k in 200 s and 2k in 400 s, both
    # at 200 s/km (3:20/km) — continuous efforts pulled from the stream, dated.
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    _add_run_with_stream(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), 5.0, "fast")
    runs = metrics.canonical_run_activities(conn)

    records = {
        e.label: (e.seconds, e.pace_s_per_km, e.when)
        for e in analytics.best_effort_records(
            conn, runs, [("1k", 1000.0), ("2k", 2000.0)]
        )
    }
    assert records["1k"] == (200.0, 200.0, date(2026, 6, 1))
    assert records["2k"] == (400.0, 200.0, date(2026, 6, 1))


def test_best_effort_records_times_exactly_the_distance() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    # At 3 m/s there are points at 999 and 1,002 m.
    _add_run_with_stream(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), 3.0, "even")
    runs = metrics.canonical_run_activities(conn)
    (record,) = analytics.best_effort_records(conn, runs, [("1k", 1000.0)])
    assert round(record.seconds, 3) == 333.333


def test_best_effort_records_averages_heart_rate_inside_the_effort() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    # A kilometre of jogging at HR 120, then one at 5 m/s and HR 180.
    stream = tuple(
        StreamPoint(
            offset_s=t,
            distance_m=2.5 * t if t < 400 else 1000.0 + 5.0 * (t - 400),
            hr=120.0 if t < 400 else 180.0,
        )
        for t in range(601)
    )
    when = datetime(2026, 6, 1, 7, tzinfo=UTC)
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("tt"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=2000.0,
                moving_s=600,
            ),
            stream=stream,
        ),
    )
    runs = metrics.canonical_run_activities(conn)
    assert analytics.best_effort_records(conn, runs, [("1k", 1000.0)]) == [
        analytics.EffortRecord("1k", 1000.0, 200.0, date(2026, 6, 1), avg_hr=180.0)
    ]


@pytest.mark.parametrize(
    ("covered_m", "expected"),
    [
        (1992, [("2k", 2000.0, 500.0)]),
        (1984, []),
    ],
)
def test_best_effort_records_counts_a_distance_that_ends_a_few_metres_short(
    covered_m: int, expected: list[tuple[str, float, float]]
) -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    seconds = covered_m // 4  # at 4 m/s the whole 2 km takes 500 s
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("tt"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=float(covered_m),
                moving_s=seconds,
            ),
            stream=tuple(
                StreamPoint(offset_s=t, distance_m=4.0 * t) for t in range(seconds + 1)
            ),
        ),
    )
    runs = metrics.canonical_run_activities(conn)
    assert [
        (e.label, e.distance_m, round(e.seconds, 6))
        for e in analytics.best_effort_records(conn, runs, [("2k", 2000.0)])
    ] == expected


def test_mean_ef_averages_speed_per_hr_and_drops_zero_hr() -> None:
    # ratios 10/100 and 10/200 -> mean 0.075; the hr<=0 sample is dropped.
    assert math.isclose(
        analytics._mean_ef([(100.0, 10.0), (200.0, 10.0), (0.0, 9.0)]), 0.075
    )
    assert analytics._mean_ef([]) == 0.0


def test_aerobic_decoupling_flags_second_half_drift() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    # 8 km run at a steady 3 m/s: first half HR 140, second half 160, so
    # speed-per-HR fades 3/140 -> 3/160 = 12.5% decoupling.
    stream = tuple(
        StreamPoint(
            offset_s=i,
            distance_m=i * 1000.0,
            hr=140.0 if i < 4 else 160.0,
            velocity_mps=3.0,
        )
        for i in range(8)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("long"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=8000.0,
                moving_s=2667,
                avg_pace_s_per_km=333.0,
            ),
            stream=stream,
        ),
    )
    runs = metrics.canonical_run_activities(conn)
    assert analytics.aerobic_decoupling(conn, runs) == [(date(2026, 6, 1), 12.5)]


def _laps(
    *splits: tuple[int, float, float | None, float | None],
) -> tuple[LapSplit, ...]:
    return tuple(
        LapSplit(
            index=i, seconds=seconds, distance_m=metres, pace_s_per_km=pace, avg_hr=hr
        )
        for i, (seconds, metres, pace, hr) in enumerate(splits)
    )


# Activity #16410: warm-up, 5 x 1 km at 4:00/km with 150 m jogs, a 0 m lap of
# fast 30 s reps the treadmill did not measure, then a walking cool-down.
_REP_AND_JOG = ((240, 1000.0, 240.0, 166.0), (90, 150.0, 600.0, 150.0))
_INTERVAL_LAPS = _laps(
    (974, 2700.0, 360.0, 130.0),
    *(_REP_AND_JOG * 5),
    (325, 0.0, None, 151.0),
    (559, 1240.0, 450.0, 137.0),
)
# Activity #16408's shape: 1:30 steady at 6:00/km, then a marathon-pace lap.
_MP_FINISH_LAPS = _laps((5400, 15000.0, 360.0, 145.0), (1200, 4000.0, 300.0, 156.0))


@pytest.mark.parametrize(
    ("laps", "expected"),
    [
        pytest.param(_MP_FINISH_LAPS, range(0, 1), id="marathon-pace-finish"),
        pytest.param(
            _laps(
                (5228, 15000.0, 348.5, 147.0),
                (922, 3000.0, 307.3, 157.0),
                (951, 3180.0, 299.1, 162.0),
            ),
            range(0, 1),
            id="two-lap-progression-finish",
        ),
        pytest.param(
            _laps((2880, 8000.0, 360.0, 138.0), (513, 816.0, 628.0, 138.0)),
            range(0, 1),
            id="walking-cool-down",
        ),
        pytest.param(
            _laps(
                (360, 1000.0, 360.0, 145.0),
                (375, 1000.0, 375.0, 146.0),
                (345, 1000.0, 345.0, 147.0),
                (365, 1000.0, 365.0, 148.0),
            ),
            range(0, 4),
            id="even-km-splits",
        ),
        pytest.param(
            _laps(
                (1800, 5000.0, 360.0, 145.0),
                (325, 0.0, None, 150.0),
                (1800, 5000.0, 360.0, 146.0),
            ),
            range(0, 3),
            id="zero-distance-lap-inside",
        ),
    ],
)
def test_steady_stretch_spans_the_steady_laps(
    laps: tuple[LapSplit, ...], expected: range
) -> None:
    assert analytics.steady_stretch(laps) == expected


@pytest.mark.parametrize(
    "laps",
    [
        pytest.param(_INTERVAL_LAPS, id="interval-session"),
        pytest.param(
            _laps(
                (743, 2061.0, 360.0, 134.0),
                (106, 117.0, 906.0, 112.0),
                (1274, 5000.0, 255.0, 172.0),
                (68, 74.0, 919.0, 158.0),
                (722, 1604.0, 450.0, 138.0),
            ),
            id="tempo-between-warm-up-and-cool-down",
        ),
        pytest.param(
            _laps((411, 0.0, None, 160.0), (654, 0.0, None, 170.0)),
            id="no-lap-with-distance",
        ),
    ],
)
def test_steady_stretch_none_when_laps_show_no_steady_running(
    laps: tuple[LapSplit, ...],
) -> None:
    assert analytics.steady_stretch(laps) is None


@pytest.mark.parametrize(
    ("summary", "laps", "expected"),
    [
        # Without laps the whole run counts: 5000 m in 25 min at 150 bpm.
        pytest.param((5000.0, 1500, 150.0), (), 1.333, id="no-laps"),
        # 19 km in 110 min at 147 bpm reads 1.175, but the steady lap alone
        # (15 km in 90 min at 145 bpm) runs 1.149 m per beat.
        pytest.param(
            (19000.0, 6600, 147.0),
            _MP_FINISH_LAPS,
            1.149,
            id="marathon-pace-finish-left-out",
        ),
        # The 300 s with no distance is cut: 10 km in 60 min at 150 bpm.
        pytest.param(
            (10000.0, 3900, 150.0),
            _laps(
                (1800, 5000.0, 360.0, 140.0),
                (300, 0.0, None, 150.0),
                (1800, 5000.0, 360.0, 160.0),
            ),
            1.111,
            id="zero-distance-lap-left-out",
        ),
        # Activity #13932: the lap's timer kept running through stops that the
        # run's moving time leaves out; with nothing to cut the run keeps its
        # own 3880 m in 1532 s at 146 bpm, not the lap's 0.956.
        pytest.param(
            (3880.0, 1532, 146.0),
            _laps((1674, 3884.18, 431.0, 145.6), (1, 0.0, None, None)),
            1.041,
            id="nothing-to-cut-keeps-the-run-own",
        ),
        # Activity #301's laps carry durations only, so the whole run counts.
        pytest.param(
            (5000.0, 1500, 150.0),
            _laps((411, 0.0, None, 160.0), (654, 0.0, None, 170.0)),
            1.333,
            id="laps-without-distance",
        ),
        pytest.param((10000.0, 3574, 149.0), _INTERVAL_LAPS, None, id="intervals"),
        pytest.param((5000.0, 1500, None), (), None, id="run-without-hr"),
        pytest.param(
            (10000.0, 3600, 150.0),
            _laps((1800, 5000.0, 360.0, None), (1800, 5000.0, 360.0, None)),
            None,
            id="laps-without-hr",
        ),
    ],
)
def test_steady_ef_measures_steady_running_only(
    summary: tuple[float, int, float | None],
    laps: tuple[LapSplit, ...],
    expected: float | None,
) -> None:
    distance_m, moving_s, avg_hr = summary
    run = _run(
        datetime(2026, 6, 1), avg_hr=avg_hr, moving_s=moving_s, distance_m=distance_m
    )
    assert analytics.steady_ef(run, laps) == expected


def _samples(*legs: tuple[int, float, float]) -> list[StreamSample]:
    samples: list[StreamSample] = []
    distance = 0.0
    for seconds, speed_mps, hr in legs:
        for _ in range(seconds):
            samples.append(
                StreamSample(
                    offset_s=len(samples),
                    distance_m=distance,
                    altitude_m=None,
                    lat=None,
                    lng=None,
                    hr=hr,
                    velocity_mps=speed_mps,
                )
            )
            distance += speed_mps
    return samples


# A steady hour at 3 m/s whose HR steps from 140 to 147 bpm at halfway, then a
# 15 min marathon-pace finish at 3.6 m/s and 165 bpm.
_MP_FINISH_STREAM = _samples((1800, 3.0, 140.0), (1800, 3.0, 147.0), (900, 3.6, 165.0))
_MP_FINISH_STREAM_LAPS = _laps(
    (3600, 10800.0, 333.3, 143.5), (900, 3240.0, 277.8, 165.0)
)


@pytest.mark.parametrize(
    ("laps", "min_distance_m", "expected"),
    [
        # Speed-per-HR over the steady hour fades 3/140 -> 3/147: 4.76%.
        pytest.param(
            _MP_FINISH_STREAM_LAPS, 8000.0, 4.8, id="progression-finish-left-out"
        ),
        # Without laps the faster finish lifts the second half's efficiency:
        # halves (1800*3/140 + 450*3/147) vs (1350*3/147 + 900*3.6/165), /2250.
        pytest.param((), 8000.0, 1.2, id="no-laps-whole-run"),
        pytest.param(
            _laps((2250, 0.0, None, None), (2250, 0.0, None, None)),
            8000.0,
            1.2,
            id="laps-without-distance-whole-run",
        ),
        pytest.param(
            _MP_FINISH_STREAM_LAPS, 12000.0, None, id="steady-stretch-too-short"
        ),
        pytest.param(_INTERVAL_LAPS, 8000.0, None, id="interval-session"),
    ],
)
def test_run_decoupling_measures_the_steady_stretch(
    laps: tuple[LapSplit, ...], min_distance_m: float, expected: float | None
) -> None:
    decoupling = analytics.run_decoupling(_MP_FINISH_STREAM, laps, min_distance_m)
    assert decoupling == expected


def test_aerobic_decoupling_leaves_out_a_marathon_pace_finish() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("mp-finish"),
                sport_type="Run",
                start_time_utc=datetime(2026, 12, 20, 7, tzinfo=UTC),
                distance_m=14040.0,
                moving_s=4500,
                avg_pace_s_per_km=320.5,
            ),
            laps=tuple(
                Lap(
                    lap_index=lap.index,
                    elapsed_s=lap.seconds,
                    distance_m=lap.distance_m,
                    avg_hr=lap.avg_hr,
                    avg_pace_s_per_km=lap.pace_s_per_km,
                )
                for lap in _MP_FINISH_STREAM_LAPS
            ),
            stream=tuple(
                StreamPoint(
                    offset_s=s.offset_s,
                    distance_m=s.distance_m,
                    hr=s.hr,
                    velocity_mps=s.velocity_mps,
                )
                for s in _MP_FINISH_STREAM
            ),
        ),
    )
    runs = metrics.canonical_run_activities(conn)
    assert analytics.aerobic_decoupling(conn, runs) == [(date(2026, 12, 20), 4.8)]


def test_fill_daily_zero_fills_rest_days() -> None:
    daily = [(date(2026, 1, 1), 10.0), (date(2026, 1, 3), 30.0)]
    assert analytics.fill_daily(daily) == [
        (date(2026, 1, 1), 10.0),
        (date(2026, 1, 2), 0.0),
        (date(2026, 1, 3), 30.0),
    ]


def test_pearson_perfect_and_flat() -> None:
    assert analytics.pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    assert analytics.pearson([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]) is None


def test_efficiency_factor_speed_per_hr() -> None:
    run = _run(datetime(2026, 6, 1), avg_hr=150.0, moving_s=1500)
    # 5000 m / 25 min = 200 m/min; /150 bpm = 1.333.
    points = analytics.efficiency_factor([run])
    assert points == [(date(2026, 6, 1), 1.333)]
