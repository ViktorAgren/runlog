"""Unit tests for reading a planned session as belt settings."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from runlog.plan.schedule import PlanSchedule, parse_schedule
from runlog.plan.steps import Block, Effort, Step, read_blocks

_ZONES = """
| Recovery | 6:20–7:00/km | 8.6–9.5 km/h · **set 9.0** | ≤130 |
| Easy | 5:30–6:10/km | 9.7–10.9 km/h · **set 10.0** | ≤150 |
| Marathon | 5:05–5:20/km | 11.3–11.8 km/h · **set 11.5** | 150–162 |
| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · **set 12.6** | 165–175 |
| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · **set 14.1** | 175–185 |
"""
_DAY = date(2026, 6, 9)


def _plan(kind: str, description: str, zones: str = _ZONES) -> PlanSchedule:
    return parse_schedule(
        f"# Plan 2026-06-01\n{zones}\n"
        f"| Jun 9 | Tue | {kind} | by feel | max | {description} |\n"
        "| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |\n",
        Path("p.md"),
        date(2026, 6, 1),
    )


def _blocks(plan: PlanSchedule, test_s: float | None = None) -> tuple[Block, ...]:
    session = plan.session_on(_DAY)
    assert session is not None
    return read_blocks(session, plan, test_s)


def _step(name: str, effort: Effort, minutes: float, kmh: float) -> Step:
    return Step(name=name, effort=effort, seconds=minutes * 60, kmh=kmh)


def _once(step: Step) -> Block:
    return Block(times=1, steps=(step,))


_WARM_UP = _once(_step("Warm-up", 1, 15, 10.0))
_COOL_DOWN = _once(_step("Cool-down", 1, 10, 9.0))
_JOG = _step("Jog", 1, 1.5, 8.0)


@pytest.mark.parametrize(
    ("kind", "description", "expected"),
    [
        pytest.param(
            "Threshold",
            "WU 15 min + 4×[6 min T · 90 s jog] + CD 10 min · ~55 min",
            (
                _WARM_UP,
                Block(times=4, steps=(_step("Threshold", 4, 6, 12.6), _JOG)),
                _COOL_DOWN,
            ),
            id="threshold",
        ),
        pytest.param(
            "VO2 + flat speed",
            "WU 15 min + 5×[4 min VO2 · 90 s jog] (last 2 faster) + "
            "6×30 s fast (16 km/h, by feel) + CD 10 min · ~62 min",
            (
                _WARM_UP,
                Block(times=5, steps=(_step("VO2", 5, 4, 14.1), _JOG)),
                Block(
                    times=6,
                    steps=(
                        _step("Fast", 5, 0.5, 16.0),
                        _step("Walk or jog", 1, 1.5, 6.0),
                    ),
                ),
                _COOL_DOWN,
            ),
            id="vo2 and fast reps",
        ),
        pytest.param(
            "Goal-pace",
            "WU 15 min + 6x[90 s @ 4:06/km (14.6 km/h) · 2 min jog] + 4×20 s strides "
            "(belt day: floor block) + CD 10 min · ~50 min",
            (
                _WARM_UP,
                Block(
                    times=6,
                    steps=(_step("Goal pace", 5, 1.5, 14.6), _step("Jog", 1, 2, 8.0)),
                ),
                _COOL_DOWN,
            ),
            id="goal pace, strides off the belt",
        ),
        pytest.param(
            "Sharpener",
            "3×[2 min @ 3:50/km (15.7 km/h) · 90 s jog]",
            (Block(times=3, steps=(_step("Rep", 5, 2, 15.7), _JOG)),),
            id="another pace",
        ),
        pytest.param(
            "Easy + strides",
            "60 min + 6×20 s strides",
            (_once(_step("Easy", 2, 60, 10.0)),),
            id="easy",
        ),
        pytest.param(
            "Recovery",
            "25–30 min very easy, or rest",
            (_once(_step("Recovery", 1, 25, 9.0)),),
            id="recovery",
        ),
        pytest.param(
            "Long",
            "1:50; last 15 min @ Marathon 5:05–5:20/km (11.3–11.8 km/h, Z3)",
            (
                _once(_step("Easy", 2, 95, 10.0)),
                _once(_step("Marathon pace", 3, 15, 11.5)),
            ),
            id="long run with a faster finish",
        ),
    ],
)
def test_read_blocks(kind: str, description: str, expected: tuple[Block, ...]) -> None:
    assert _blocks(_plan(kind, description)) == expected


def test_read_blocks_runs_a_test_at_a_speed_that_is_fast_enough() -> None:
    plan = _plan(
        "10k CHECKPOINT (TM)",
        "WU 15 min + 4×20 s → **treadmill 10 k TT @ 1% incline** → CD 10 min · ~70 min",
    )
    # 41:20 takes 14.52 km/h, and a belt at 14.5 would come in too late.
    assert _blocks(plan, 2480.0) == (
        _WARM_UP,
        _once(Step(name="10 km test", effort=5, seconds=2480.0, kmh=14.6)),
        _COOL_DOWN,
    )


def test_read_blocks_keeps_a_test_speed_the_belt_has() -> None:
    (test,) = _blocks(_plan("5k TT", "5 km"), 1200.0)
    assert test.steps[0].kmh == 15.0


@pytest.mark.parametrize(
    ("kind", "description", "test_s"),
    [
        pytest.param("Rest", "Full rest, or 15 min jog", None, id="rest"),
        pytest.param("10k RACE", "WU 15 min → 10 km → CD 10 min", 2460.0, id="race"),
        pytest.param("VO2", "WU 2 km + 5×1000 m, 400 m jog + CD", None, id="in km"),
        pytest.param("VO2", "WU 15 min + 3×[8 min H · 90 s jog]", None, id="no zone"),
        pytest.param("Easy", "8 km + 4×20 s strides", None, id="easy in km"),
        pytest.param("Long", "1:50; last 15 min @ Hard 4:40", None, id="odd finish"),
        pytest.param("5k TT", "WU 15 min → 5 km", None, id="test without a time"),
        pytest.param("5k TT", "5 km → easy CD", 1200.0, id="test and something else"),
    ],
)
def test_read_blocks_none_when_a_part_cannot_be_read(
    kind: str, description: str, test_s: float | None
) -> None:
    assert _blocks(_plan(kind, description), test_s) == ()


@pytest.mark.parametrize("kind", ["Easy", "Threshold"])
def test_read_blocks_none_without_belt_speeds(kind: str) -> None:
    description = "60 min" if kind == "Easy" else "WU 15 min + 3×[8 min T · 90 s jog]"
    assert _blocks(_plan(kind, description, zones="")) == ()
