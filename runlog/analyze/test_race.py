"""Unit tests for race-time modelling."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from runlog.analyze import cs, metrics, race
from runlog.analyze.analytics import EffortRecord
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, SourceId, StreamPoint


def test_vdot_matches_daniels_table() -> None:
    # Daniels: 5 km in 20:00 -> VDOT 50 (the formula gives 49.8).
    value = race.vdot(5000, 1200)
    assert value is not None and round(value, 1) == 49.8


def test_vdot_drops_physiologically_impossible_values() -> None:
    # A 5 km "in 90 s" implies a superhuman VDOT; it must be dropped, not shown.
    assert race.vdot(5000, 90) is None
    # A slow-but-real 5 km in 30 min scores inside the plausible band.
    assert race.vdot(5000, 1800) is not None


def _best(day: date, vdot: float) -> race.RaceTest:
    return race.RaceTest(effort=EffortRecord("5k", 5000.0, 1200.0, day), vdot=vdot)


def test_select_tests_keeps_runs_nothing_around_them_clearly_beat() -> None:
    bests = [
        _best(date(2026, 1, 5), 40.0),  # beaten by over 5% within four weeks
        _best(date(2026, 1, 20), 44.0),
        _best(date(2026, 2, 10), 41.0),  # training, against January's test
        _best(date(2026, 4, 1), 43.0),  # a slower day, but still a test
        _best(date(2026, 8, 20), 41.5),  # January is out of reach by now
        _best(date(2026, 11, 1), 47.0),  # progress does not undo August's test
    ]
    assert race.select_tests(bests) == [bests[1], bests[3], bests[4], bests[5]]


def test_race_tests_scores_each_run_by_its_best_effort(tmp_path: Path) -> None:
    conn = store.connect(tmp_path / "runlog.db")
    store.init_db(conn)
    for day, distance_m, seconds in (
        (date(2026, 6, 1), 5000, 1250),
        (date(2026, 6, 4), 5000, 1700),  # an easy run
    ):
        speed = distance_m / seconds
        store.store_record(
            conn,
            ActivityRecord(
                activity=Activity(
                    source="strava",
                    source_id=SourceId(day.isoformat()),
                    sport_type="Run",
                    start_time_utc=datetime(day.year, day.month, day.day, tzinfo=UTC),
                    distance_m=float(distance_m),
                    moving_s=seconds,
                    avg_pace_s_per_km=1000 / speed,
                ),
                stream=tuple(
                    StreamPoint(offset_s=i, distance_m=speed * i, velocity_mps=speed)
                    for i in range(seconds + 1)
                ),
            ),
        )
    tests = race.race_tests(conn, metrics.canonical_run_activities(conn))
    assert [(t.effort, round(t.vdot, 2)) for t in tests] == [
        (EffortRecord("5k", 5000.0, 1250.0, date(2026, 6, 1)), 47.48)
    ]


def test_vdot_series_tracks_each_window() -> None:
    models = [
        (
            date(2026, 6, 1),
            cs.fit_cs(
                [
                    cs.CsPoint(1000.0, 200.0),
                    cs.CsPoint(2000.0, 450.0),
                    cs.CsPoint(5000.0, 1200.0),
                ]
            ),
        ),
        (
            date(2026, 7, 1),
            cs.fit_cs(
                [
                    cs.CsPoint(1000.0, 190.0),
                    cs.CsPoint(2000.0, 430.0),
                    cs.CsPoint(5000.0, 1150.0),
                ]
            ),
        ),
    ]
    series = race.vdot_series([(day, m) for day, m in models if m is not None])
    assert [day for day, _ in series] == [date(2026, 6, 1), date(2026, 7, 1)]
    assert series[1][1] > series[0][1]  # the faster window scores higher


def test_fatigue_exponent_recovers_power_law() -> None:
    # time = a * distance^1.1 -> exponent 1.1.
    efforts = [(d, 0.5 * d**1.1) for d in (1000.0, 3000.0, 5000.0, 10000.0)]
    exponent = race.fatigue_exponent(efforts)
    assert exponent is not None and round(exponent, 3) == 1.1


@pytest.mark.parametrize(
    "efforts", [[(5000.0, 1200.0)], [(3000.0, 685.0), (5000.0, 1200.0)]]
)
def test_fatigue_exponent_none_without_a_doubling_of_distance(
    efforts: list[tuple[float, float]],
) -> None:
    assert race.fatigue_exponent(efforts) is None


# Two races (VDOT 49.8 and 50.6) and two training efforts (38.2 and 42.5). Expected
# times come from the published formula, solved separately by grid search.
_FIVE_K = (5000.0, 1200.0)
_THREE_K = (3000.0, 685.0)
_TRAINING_10K = (10000.0, 3120.0)
_TRAINING_1K = (1000.0, 240.0)


@pytest.mark.parametrize("distance_m", [3000.0, 5000.0, 10000.0, 42195.0])
def test_equivalent_seconds_inverts_vdot(distance_m: float) -> None:
    seconds = race.equivalent_seconds(50.0, distance_m)
    value = race.vdot(distance_m, seconds)
    assert value is not None and round(value, 6) == 50.0


def test_near_limit_keeps_only_efforts_close_to_the_best() -> None:
    efforts = [_TRAINING_1K, _THREE_K, _FIVE_K, _TRAINING_10K]
    assert race.near_limit(efforts) == [_THREE_K, _FIVE_K]


def test_near_limit_drops_a_split_of_a_longer_better_effort() -> None:
    # The 3 km inside an evenly paced 5 km was not run to its limit.
    assert race.near_limit([(3000.0, 720.0), _FIVE_K]) == [_FIVE_K]


def test_near_limit_ignores_sprints_the_vdot_curve_does_not_cover() -> None:
    # A 35 s 200 m scores VDOT 56 on a curve drawn for efforts of 3.5 min and up.
    assert race.near_limit([(200.0, 35.0), _FIVE_K]) == [_FIVE_K]


def test_predict_ignores_a_training_run_at_the_target_distance() -> None:
    prediction = race.predict([_THREE_K, _FIVE_K, _TRAINING_10K], 10000.0)
    assert prediction is not None
    assert (
        prediction.anchor,
        {name: round(s) for name, s in prediction.methods.items()},
    ) == (
        _FIVE_K,
        {"vdot": 2488, "riegel_generic": 2502},
    )
    assert (prediction.low_s, round(prediction.seconds), prediction.high_s) == (
        prediction.methods["vdot"],
        2495,
        prediction.methods["riegel_generic"],
    )


def test_predict_fits_the_athletes_own_exponent_to_race_efforts() -> None:
    # 2 km in 7:20 to 5 km in 20:00 is k = 1.095; the 10 km training run would have
    # pulled it to 1.21.
    prediction = race.predict([(2000.0, 440.0), _FIVE_K, _TRAINING_10K], 10000.0)
    assert prediction is not None
    assert round(prediction.methods["riegel_individual"]) == 2563


@pytest.mark.parametrize(("distance_m", "used"), [(5000.0, True), (10000.0, False)])
def test_predict_uses_critical_speed_only_inside_its_fitted_range(
    distance_m: float, used: bool
) -> None:
    model = cs.fit_cs(
        [cs.CsPoint(1000.0, 210.0), cs.CsPoint(*_THREE_K), cs.CsPoint(*_FIVE_K)]
    )
    prediction = race.predict([_THREE_K, _FIVE_K], distance_m, model)
    assert prediction is not None
    assert ("critical_speed" in prediction.methods) is used


def test_predict_none_without_an_effort_long_enough_to_judge() -> None:
    assert race.predict([(400.0, 90.0)], 10000.0) is None
