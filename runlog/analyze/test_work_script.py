"""Unit tests for the script behind the plan page's weeks before every test."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import pytest

from runlog.analyze.test_then_and_now_script import _NODE, _worked_out

pytestmark = pytest.mark.skipif(_NODE is None, reason="Node runs the page's script")

_SCRIPTS = ("days_off", "work")


def _planned(
    monday: str, *runs: tuple[str, int, int], outlined: int | None = None
) -> dict[str, object]:
    """A week as the page arranges it: its runs by day, length and fast minutes."""
    slots = [
        {"iso": iso, "day": {"fast": fast}, "minutes": minutes}
        for iso, minutes, fast in runs
    ]
    return {
        "week": {
            "monday": monday,
            "minutes": outlined or 0,
            "is_outlined": outlined is not None,
        },
        "slots": [*slots, {"iso": monday, "day": None, "minutes": 0}],
    }


def _by_week(
    ran: Sequence[tuple[str, int, int]],
    arranged: Sequence[dict[str, object]],
    through: str,
) -> object:
    given = {
        "ran": [
            {"monday": monday, "minutes": minutes, "fast": fast}
            for monday, minutes, fast in ran
        ],
        "arranged": arranged,
        "through": through,
    }
    weeks = "workByWeek(given.ran, given.arranged, given.through)"
    values = "Object.values(week)"
    return _worked_out(f"{weeks}.map(week => {values})", given, _SCRIPTS)


def test_every_week_has_what_was_run_and_what_the_plan_has_left() -> None:
    weeks = _by_week(
        [("2026-06-01", 300, 20), ("2026-06-22", 120, 10)],
        [
            _planned("2026-06-15", ("2026-06-18", 60, 24)),  # over, and never run
            _planned(
                "2026-06-22",
                ("2026-06-24", 70, 30),  # done, or missed
                ("2026-06-25", 60, 24),
                ("2026-06-28", 110, 0),
            ),
            _planned("2026-06-29", ("2026-06-30", 55, 18)),
        ],
        through="2026-06-24",
    )
    assert weeks == [
        ["2026-06-01", 300, 20, 0, 0],
        ["2026-06-08", 0, 0, 0, 0],
        ["2026-06-15", 0, 0, 0, 0],
        ["2026-06-22", 120, 10, 170, 24],
        ["2026-06-29", 0, 0, 55, 18],
    ]


@pytest.mark.parametrize(("ran", "left"), [(120, 210), (400, 0)])
def test_an_outlined_week_has_a_length_but_no_fast_minutes_yet(
    ran: int, left: int
) -> None:
    weeks = _by_week(
        [("2026-06-01", 100, 10), ("2026-06-08", ran, 5)],
        [
            _planned("2026-06-01", outlined=330),
            _planned("2026-06-08", outlined=330),
            _planned("2026-06-15", outlined=360),
        ],
        through="2026-06-10",
    )
    assert weeks == [
        ["2026-06-01", 100, 10, 0, 0],
        ["2026-06-08", ran, 5, left, None],
        ["2026-06-15", 0, 0, 360, None],
    ]


_FIRST = date(2026, 6, 1)
# Hours and fast minutes, week by week.
_RAN = ((9, 90), (3, 10), (4, 20), (5, 30), (6, 40), (7, 50), (8, 61), (9, 90))


def _before(day: date, ahead: Sequence[tuple[int, int | None]] = ()) -> object:
    """What the script says came before a test, after some weeks as run and planned."""
    weeks: list[tuple[int, int, int, int | None]] = [
        *((60 * hours, fast, 0, 0) for hours, fast in _RAN),
        *((0, 0, 60 * hours, fast) for hours, fast in ahead),
    ]
    given = {
        "weeks": [
            {
                "monday": f"{_FIRST + timedelta(weeks=n)}",
                "minutes": minutes,
                "fast": fast,
                "toRun": to_run,
                "toRunFast": to_run_fast,
            }
            for n, (minutes, fast, to_run, to_run_fast) in enumerate(weeks)
        ],
        "on": f"{day}",
    }
    return _worked_out("workBefore(given.weeks, given.on)", given, _SCRIPTS)


@pytest.mark.parametrize("day", [date(2026, 7, 20), date(2026, 7, 26)])
def test_the_work_before_a_test_is_the_average_of_six_full_weeks(day: date) -> None:
    assert _before(day) == {
        "from": "2026-06-08",
        "to": "2026-07-20",
        "hours": "5.5",
        "fast": 35,
        "isRun": True,
    }


def test_the_work_before_a_test_leaves_out_the_first_week() -> None:
    assert _before(date(2026, 7, 19)) is None


@pytest.mark.parametrize(
    ("ahead", "hours", "fast"),
    [
        pytest.param([(6, 60), (5, 40)], "6.8", 55, id="sessions"),
        pytest.param([(6, None), (5, 40)], "6.8", None, id="an outline"),
        pytest.param([(6, 60), (5, None)], "6.8", 55, id="an outline after them"),
    ],
)
def test_the_work_before_a_test_counts_what_is_planned(
    ahead: list[tuple[int, int | None]], hours: str, fast: int | None
) -> None:
    assert _before(date(2026, 8, 9), ahead) == {
        "from": "2026-06-22",
        "to": "2026-08-03",
        "hours": hours,
        "fast": fast,
        "isRun": False,
    }


def _row(day: str, what: str, *, is_best: bool = False, **row: object) -> object:
    test = {"day": day, "what": what, "is_run": is_best, "is_best": is_best}
    return {"test": test, "on": day, "hours": "5.5", "fast": 35, "isRun": True, **row}


_BEST = _row("2026-07-02", "10 km in 42:31", is_best=True)
_LEAD = "In the 6 weeks before 9 August you"


@pytest.mark.parametrize(
    ("rows", "said"),
    [
        pytest.param(
            [_BEST, _row("2026-08-08", "5 km in 19:55", on="2026-08-09", isRun=False)],
            f"{_LEAD} run 5.5 hours and 35 fast minutes a week. Before your best test "
            "so far, the 10 km in 42:31 on 2 July, it was 5.5 hours and 35 fast "
            "minutes.",
            id="a test ahead, moved a day",
        ),
        pytest.param(
            [_row("2026-08-09", "5 km in 19:55", fast=None)],
            f"{_LEAD} ran 5.5 hours a week.",
            id="outlined weeks, and no best test to compare with",
        ),
        pytest.param([_BEST], "", id="no test ahead"),
    ],
)
def test_the_work_is_told_in_words(rows: list[object], said: str) -> None:
    assert _worked_out("workSaid(given)", rows, _SCRIPTS) == said
