"""Unit tests for comparing heart rate at the same belt speed."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pytest

from runlog.analyze.streams import StreamSample
from runlog.coach import same_speed
from runlog.coach.same_speed import Reading, SameSpeed
from runlog.plan.progress import LapSplit

_DAY = date(2026, 7, 14)


def _stream(
    seconds: int, kmh: Callable[[int], float], hr: Callable[[int], float]
) -> list[StreamSample]:
    samples: list[StreamSample] = []
    metres = 0.0
    for t in range(0, seconds + 1, 10):
        samples.append(
            StreamSample(
                offset_s=t,
                distance_m=metres,
                altitude_m=None,
                lat=None,
                lng=None,
                hr=hr(t),
                velocity_mps=None,
            )
        )
        metres += kmh(t) / 3.6 * 10
    return samples


def _laps(*laps: tuple[int, float]) -> tuple[LapSplit, ...]:
    return tuple(
        LapSplit(
            index=i,
            seconds=seconds,
            distance_m=seconds * kmh / 3.6,
            pace_s_per_km=3600 / kmh,
            avg_hr=None,
        )
        for i, (seconds, kmh) in enumerate(laps)
    )


def test_rep_reading_takes_the_fourth_minute_of_reps_two_and_three() -> None:
    laps = _laps((600, 9.0), *([(300, 14.0), (100, 8.0)] * 4))
    # Reps start at 600, 1000, 1400 and 1800 s. Heart rate stands out in the fourth
    # minute of each: 150 in the first, then 164, 168 and 190.
    marks = {780: 150.0, 1180: 164.0, 1580: 168.0, 1980: 190.0}

    def hr(t: int) -> float:
        return next((v for at, v in marks.items() if at <= t < at + 60), 120.0)

    reading = same_speed.rep_reading(_DAY, laps, _stream(2200, lambda _t: 10.0, hr))
    assert reading is not None
    assert (reading.day, round(reading.kmh, 2), reading.hr) == (_DAY, 14.0, 166.0)


@pytest.mark.parametrize(
    "laps",
    [
        _laps((600, 9.0), *([(180, 15.0), (100, 8.0)] * 4)),  # reps under four minutes
        _laps((600, 9.0), (300, 14.0), (100, 8.0), (300, 14.0), (300, 8.0)),  # two reps
        _laps(  # the belt changed between the two reps
            (600, 9.0),
            *((300, 14.0), (100, 8.0), (300, 14.0), (100, 8.0), (300, 14.4)),
            (100, 8.0),
        ),
        (),
    ],
)
def test_rep_reading_none_without_two_comparable_reps(
    laps: tuple[LapSplit, ...],
) -> None:
    stream = _stream(2500, lambda _t: 10.0, lambda _t: 160.0)
    assert same_speed.rep_reading(_DAY, laps, stream) is None


@pytest.mark.parametrize(
    "opening",
    [
        pytest.param({1000: 168.0, 1400: 168.0}, id="level in both reps"),
        pytest.param({1400: 168.0}, id="level in one of them"),
        pytest.param({1000: 161.0, 1400: 161.0}, id="creeping up all session"),
    ],
)
def test_rep_reading_none_when_heart_rate_does_not_climb_in_a_rep(
    opening: dict[int, float],
) -> None:
    laps = _laps((600, 9.0), *([(300, 14.0), (100, 8.0)] * 4))

    def hr(t: int) -> float:
        rep = 600 + (t - 600) // 400 * 400
        return opening.get(rep, 150.0) if t < rep + 60 else 168.0

    stream = _stream(2200, lambda _t: 10.0, hr)
    assert same_speed.rep_reading(_DAY, laps, stream) is None


def test_rep_reading_none_without_heart_rate() -> None:
    laps = _laps((600, 9.0), *([(300, 14.0), (100, 8.0)] * 4))
    assert same_speed.rep_reading(_DAY, laps, []) is None


def test_steady_reading_takes_minutes_15_to_30() -> None:
    stream = _stream(2400, lambda _t: 9.5, lambda t: 141.0 if 900 <= t < 1800 else 99.0)
    reading = same_speed.steady_reading(_DAY, stream)
    assert reading is not None
    assert (reading.day, round(reading.kmh, 2), reading.hr) == (_DAY, 9.5, 141.0)


@pytest.mark.parametrize(
    ("seconds", "kmh"),
    [
        (1500, lambda _t: 9.5),  # over before minute 30
        (2400, lambda t: 9.5 if t < 1500 else 9.8),  # the belt changed
    ],
)
def test_steady_reading_none_unless_the_belt_held_one_speed(
    seconds: int, kmh: Callable[[int], float]
) -> None:
    stream = _stream(seconds, kmh, lambda _t: 141.0)
    assert same_speed.steady_reading(_DAY, stream) is None


def _reading(day: int, kmh: float, hr: float = 160.0) -> Reading:
    return Reading(day=date(2026, 7, day), kmh=kmh, hr=hr)


def test_group_by_speed_anchors_on_the_newest_session() -> None:
    readings = [
        *(_reading(1, 12.6), _reading(6, 12.7), _reading(9, 14.0)),
        *(_reading(13, 12.8), _reading(20, 12.7)),
    ]
    assert same_speed.group_by_speed(readings, "reps", date(2026, 7, 27)) == (
        SameSpeed(
            kmh=12.7,
            point="reps",
            readings=(readings[0], readings[1], readings[3], readings[4]),
        ),
    )


@pytest.mark.parametrize(
    ("beats", "expected"),
    [
        ((170.0, 168.5, 166.0, 164.5), "falling"),
        ((164.5, 166.0, 168.5, 170.0), "rising"),
        ((166.0, 170.0, 165.0, 168.0), "no clear change"),
        ((166.0, 166.0, 166.0, 166.0), "no clear change"),
    ],
)
def test_direction_needs_a_change_the_scatter_cannot_explain(
    beats: tuple[float, ...], expected: str
) -> None:
    group = SameSpeed(
        kmh=12.7,
        point="reps",
        readings=tuple(
            _reading(day, 12.7, hr)
            for day, hr in zip((1, 8, 15, 22), beats, strict=True)
        ),
    )
    assert group.direction == expected


def test_group_by_speed_drops_speeds_not_run_lately() -> None:
    readings = [_reading(day, 12.7) for day in (1, 3, 6, 9)]
    assert same_speed.group_by_speed(readings, "reps", date(2026, 8, 20)) == ()
