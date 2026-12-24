"""Unit tests for the script behind the plan page's comparisons."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from runlog.analyze import html_report

_NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(_NODE is None, reason="Node runs the page's script")

_CHASE = {
    "distance_m": 100.0,
    "goal_s": 25.0,
    "chasers": [
        {"seconds": 32.4, "covered_m": [0, 30, 60, 90, 100], "gap": "20 m behind"},
        {"seconds": 20.0, "covered_m": [0, 60, 100], "gap": "20 m ahead"},
    ],
}
_RACE_AT = """
given.moments.map(at => {
  const { lead, tests } = raceAt(given.chase, 10, at);
  return [lead, ...tests.map(({ metres, gap }) => [metres, gap])];
})
"""


def _worked_out(
    expression: str, given: object, scripts: Sequence[str] = ("then_and_now",)
) -> object:
    """What the page's scripts make of some data."""
    templates = Path(html_report.__file__).parent / "templates"
    code = [(templates / f"{name}.js.j2").read_text("utf-8") for name in scripts]
    read = "const given = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
    show = f"console.log(JSON.stringify({expression.strip()}));"
    assert _NODE is not None
    ran = subprocess.run(
        [_NODE, "-e", "\n".join([*code, read, show])],
        input=json.dumps(given),
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    return json.loads(ran.stdout)


def test_the_race_moves_with_what_was_covered_until_either_has_finished() -> None:
    moments = [0, 5, 10, 20, 22, 25, 31.2, 40]
    assert _worked_out(_RACE_AT, {"chase": _CHASE, "moments": moments}) == [
        [0, [0, "level"], [0, "level"]],
        [20, [15, "10 m behind"], [30, "10 m ahead"]],
        [40, [30, "10 m behind"], [60, "20 m ahead"]],
        [80, [60, "20 m behind"], [100, "20 m ahead"]],
        [88, [66, "20 m behind"], [100, "20 m ahead"]],
        [100, [75, "20 m behind"], [100, "20 m ahead"]],
        [100, [95, "20 m behind"], [100, "20 m ahead"]],
        [100, [100, "20 m behind"], [100, "20 m ahead"]],
    ]


@pytest.mark.parametrize(
    ("earlier", "opens_on"),
    [
        pytest.param(
            [("1", True, True), ("2", True, True), ("3", True, False)],
            "2",
            id="the first on the same ground",
        ),
        pytest.param(
            [("1", True, True), ("2", False, True), ("3", False, False)],
            "1",
            id="the first with heart rate to compare",
        ),
        pytest.param(
            [("1", False, True), ("2", True, False), ("3", False, False)],
            "2",
            id="other ground when there is no better",
        ),
        pytest.param(
            [("1", False, True), ("2", False, True)],
            "2",
            id="the first of all without heart rate",
        ),
    ],
)
def test_a_workout_opens_on_the_earlier_one_that_says_the_most(
    earlier: list[tuple[str, bool, bool]], opens_on: str
) -> None:
    repeat = {
        "now": {"is_indoor": True},
        "earlier": [
            {
                "ran": {"day": day, "is_indoor": is_indoor},
                "compared": [None, [120, 180] if is_compared else None],
            }
            for day, is_compared, is_indoor in earlier
        ],
    }
    assert _worked_out("opensOn(given).ran.day", repeat) == opens_on
