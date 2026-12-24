"""Unit tests for the script that works out the speeds of the sessions ahead."""

from __future__ import annotations

import shutil

import pytest

from runlog.analyze.test_then_and_now_script import _worked_out

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node runs the page's script"
)

_SCRIPTS = ("days_off", "on_track")
# Up 0.1 a day.
_LINE = [["2026-06-01", 13.0], ["2026-06-08", 13.7], ["2026-06-12", 14.1]]
# The first two may not get past 12.8.
_AHEAD = [
    {"asked_kmh": asked, "top_kmh": top}
    for asked, top in (
        *((12.6, 12.8), (12.7, 12.8), (12.7, 13.9)),
        *((12.8, 13.9), (12.8, 13.9), (13.0, 13.9)),
    )
]


@pytest.mark.parametrize(
    ("good", "expected"),
    [
        (0, [12.7, 12.7, 12.7, 12.7, 12.7, 12.7]),
        (1, [12.7, 12.7, 12.7, 12.7, 12.7, 12.9]),
        (2, [12.7, 12.7, 12.7, 12.9, 12.9, 13.1]),
        (5, [12.7, 12.8, 13.0, 13.2, 13.4, 13.6]),
    ],
)
def test_good_sessions_are_spread_out_and_stop_at_the_top(
    good: int, expected: list[float]
) -> None:
    given = {"ahead": _AHEAD, "good": good}
    speeds = "speedsAhead(12.7, given.ahead, .2, given.good)"
    assert _worked_out(speeds, given, _SCRIPTS) == expected


def test_a_good_session_never_slows_down_one_that_is_past_the_top() -> None:
    assert _worked_out("speedsAhead(13.1, given, .2, 5)", _AHEAD, _SCRIPTS) == [
        *(13.1, 13.1, 13.3, 13.5, 13.7, 13.9)
    ]


@pytest.mark.parametrize(
    ("asked_kmh", "expected"),
    [
        pytest.param([12.7] * 6, 0, id="on the line without any"),
        pytest.param([each["asked_kmh"] for each in _AHEAD], 2, id="some of them"),
        pytest.param([12.7, 12.8, 13.0, 13.2, 13.4, 13.6], 5, id="every one"),
        pytest.param([12.7, 12.9, 13.0, 13.2, 13.4, 13.6], None, id="not even then"),
        pytest.param([12.7], 0, id="a single session left"),
        pytest.param([12.8], None, id="a single one behind the line"),
    ],
)
def test_fewest_sessions_that_have_to_go_well(
    asked_kmh: list[float], expected: int | None
) -> None:
    ahead = [
        {**each, "asked_kmh": kmh} for each, kmh in zip(_AHEAD, asked_kmh, strict=False)
    ]
    fewest = "fewestGood(12.7, given, .2)"
    assert _worked_out(fewest, ahead, _SCRIPTS) == expected


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        ("2026-05-20", _LINE),
        ("2026-06-01", _LINE),
        ("2026-06-04", [["2026-06-04", 13.3], *_LINE[1:]]),
        ("2026-06-08", _LINE[1:]),
    ],
)
def test_the_line_starts_no_earlier_than_the_chart(
    day: str, expected: list[list[object]]
) -> None:
    given = {"line": _LINE, "day": day}
    cut = "lineFrom(given.line, given.day).map(([day, kmh]) => [day, tenth(kmh)])"
    assert _worked_out(cut, given, _SCRIPTS) == expected


@pytest.mark.parametrize(
    ("kmh", "since", "expected"),
    [
        pytest.param(13.3, "2026-06-01", "2026-06-05", id="later on"),
        pytest.param(13.8, "2026-06-01", "2026-06-10", id="past a point of the line"),
        pytest.param(13.3, "2026-06-10", "2026-06-10", id="already"),
        pytest.param(14.1, "2026-06-01", None, id="never"),
    ],
)
def test_the_line_passes_a_speed_on_the_first_day_it_asks_for_more(
    kmh: float, since: str, expected: str | None
) -> None:
    given = {"line": _LINE, "kmh": kmh, "since": since}
    passed = "passedOn(given.line, given.kmh, given.since)"
    assert _worked_out(passed, given, _SCRIPTS) == expected
