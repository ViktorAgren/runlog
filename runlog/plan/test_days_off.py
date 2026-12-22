"""Unit tests for fitting a week's sessions around days without running."""

from __future__ import annotations

from datetime import date
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from runlog.plan import days_off
from runlog.plan.days_off import Arrangement, Role
from runlog.plan.schedule import parse_schedule

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping

_Roles = tuple[Role | None, ...]

_USUAL: _Roles = ("recovery", "threshold", "easy", "fast", None, "easy", "long")
_TEST_WEEK: _Roles = ("recovery", "threshold", "easy", "easy", None, "test", "long")
_RACE_WEEK: _Roles = ("recovery", "fast", "easy", "recovery", None, "race", None)
_MON, _TUE, _WED, _THU, _FRI, _SAT, _SUN = days_off.WEEK


@pytest.mark.parametrize(
    ("row", "role"),
    [
        ("Recovery | 6:20–7:00/km | ≤130 | 35 min", "recovery"),
        ("Easy + strides | 5:30–6:10/km | ≤150 | 50 min + 6×20 s", "easy"),
        ("Long | 5:30–6:10/km | ≤150 | 1:50", "long"),
        ("Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog]", "threshold"),
        ("VO2max | 4:20–4:30/km | 175–185 | 5×[3 min I · 2 min jog]", "fast"),
        ("Goal pace | 4:06/km | 170–180 | 6×[1 km · 90 s jog]", "fast"),
        ("5k TIME TRIAL | by feel | max | WU 12 min → 5 km → CD 10 min", "test"),
        ("10k RACE | 4:06/km | max | go", "race"),
        ("Rest | — | — | Full rest", None),
    ],
)
def test_role_of_says_what_a_session_asks_of_the_days_around_it(
    row: str, role: Role | None
) -> None:
    plan = f"# Plan 2026-07-13\n| Jul 14 | Tue | {row} |\n"
    schedule = parse_schedule(plan, Path("p.md"), date(2026, 7, 13))
    assert [days_off.role_of(session) for session in schedule.sessions] == [role]


@pytest.mark.parametrize(
    ("out", "days", "skipped"),
    [
        pytest.param((), (0, 1, 2, 3, None, 5, 6), (), id="none"),
        pytest.param((_FRI,), (0, 1, 2, 3, None, 5, 6), (), id="the rest day"),
        pytest.param((_MON,), (None, 1, 2, 3, 0, 5, 6), (), id="recovery"),
        pytest.param((_TUE,), (0, None, 1, 2, 3, 5, 6), (), id="threshold"),
        pytest.param((_WED,), (0, 1, None, 3, 2, 5, 6), (), id="easy run"),
        pytest.param((_THU,), (0, 1, 2, None, 3, 5, 6), (), id="fast session"),
        pytest.param((_SUN,), (0, 1, 2, 3, 5, 6, None), (), id="long run"),
        pytest.param(
            (_THU, _FRI, _SAT),
            (0, 1, 2, None, None, None, 6),
            (3, 5),
            id="no day left with an easy one before it",
        ),
        pytest.param(
            tuple(days_off.WEEK), (None,) * 7, (0, 1, 2, 3, 5, 6), id="the whole week"
        ),
    ],
)
def test_arrange_moves_a_week_around_the_days_that_are_out(
    out: tuple[int, ...], days: tuple[int | None, ...], skipped: tuple[int, ...]
) -> None:
    assert days_off.arrange(_USUAL, out) == Arrangement(
        days=days, skipped=skipped, is_long_run_easy=False
    )


@pytest.mark.parametrize(
    ("out", "first"),
    [
        pytest.param((_THU, _FRI), _MON, id="two days out"),
        pytest.param((_THU,), _SAT, id="missed two days ago"),
    ],
)
def test_arrange_keeps_the_hard_session_and_eases_the_long_run_after_it(
    out: tuple[int, ...], first: int
) -> None:
    assert days_off.arrange(_USUAL, out, first) == Arrangement(
        days=(0, 1, 2, None, None, 3, 6), skipped=(5,), is_long_run_easy=True
    )


@pytest.mark.parametrize(
    ("roles", "out", "days", "skipped"),
    [
        pytest.param(
            *(_TEST_WEEK, (_THU,)),
            *((0, 1, 2, None, None, 5, 6), (3,)),
            id="an easy run isn't made up",
        ),
        pytest.param(
            *(_TEST_WEEK, (_TUE,)),
            *((0, None, 1, 3, None, 5, 6), (2,)),
            id="threshold three days before",
        ),
        pytest.param(
            *(_TEST_WEEK, (_TUE, _WED)),
            *((0, None, None, 3, None, 5, 6), (1, 2)),
            id="threshold too close",
        ),
        pytest.param(
            *(_TEST_WEEK, (_SAT,)),
            *((0, 1, 2, None, 5, None, 6), (3,)),
            id="the test a day early, after a free day",
        ),
        pytest.param(
            *(_TEST_WEEK, (_FRI, _SAT)),
            *((0, 1, 2, 3, None, None, 5), (6,)),
            id="the test a day late, for the long run",
        ),
        pytest.param(
            *(("recovery", "easy", "threshold", "easy", None, "test", "long"), (_SAT,)),
            *((0, 1, 2, 3, None, None, 5), (6,)),
            id="the test a day late, away from a hard Wednesday",
        ),
        pytest.param(
            *(_TEST_WEEK, (_FRI, _SAT, _SUN)),
            *((0, 1, 2, 3, None, None, None), (5, 6)),
            id="no day for the test",
        ),
        pytest.param(
            *(_RACE_WEEK, (_WED, _THU)),
            *((0, 1, None, None, None, 5, None), (2, 3)),
            id="the race stays",
        ),
        pytest.param(
            *(_RACE_WEEK, (_SAT,)),
            *((0, 1, 2, 3, None, None, None), (5,)),
            id="the race never moves",
        ),
    ],
)
def test_arrange_puts_rest_first_before_a_test_or_race(
    roles: _Roles,
    out: tuple[int, ...],
    days: tuple[int | None, ...],
    skipped: tuple[int, ...],
) -> None:
    assert days_off.arrange(roles, out) == Arrangement(
        days=days, skipped=skipped, is_long_run_easy=False
    )


@pytest.mark.parametrize(
    ("out", "first", "done", "days"),
    [
        pytest.param((_THU,), _FRI, None, (0, 1, 2, None, 3, 5, 6), id="missed"),
        pytest.param(
            *((), _SAT, {_THU: _FRI}),
            (0, 1, 2, None, 3, 5, 6),
            id="already run a day later",
        ),
        pytest.param(
            *((_SAT,), _THU, {_SAT: _WED, _WED: _THU}),
            (0, 1, 5, 2, 3, None, 6),
            id="the rest goes around the runs that are done",
        ),
    ],
)
def test_arrange_leaves_the_days_that_are_over(
    out: tuple[int, ...],
    first: int,
    done: Mapping[int, int] | None,
    days: tuple[int | None, ...],
) -> None:
    assert days_off.arrange(_USUAL, out, first, done) == Arrangement(
        days=days, skipped=(), is_long_run_easy=False
    )


def test_arrange_still_fits_the_week_after_a_test_run_early() -> None:
    done = {_MON: _MON, _TUE: _WED, _THU: _THU, _SAT: _FRI}
    assert days_off.arrange(_TEST_WEEK, (_WED, _SUN), _SAT, done) == Arrangement(
        days=(0, None, 1, 3, 5, 6, None), skipped=(2,), is_long_run_easy=True
    )


def test_arrange_keeps_the_test_whatever_was_run_before_it() -> None:
    done = {_TUE: _THU, _THU: _FRI}
    assert days_off.arrange(_TEST_WEEK, (_WED,), _SAT, done) == Arrangement(
        days=(0, None, None, 1, 3, 5, 6), skipped=(2,), is_long_run_easy=False
    )


@pytest.mark.parametrize(
    ("roles", "out", "days", "skipped"),
    [
        pytest.param(
            ("easy", "threshold", "fast", None, "easy", "fast", "long"),
            *((_THU,), (0, 1, 2, None, 4, 5, 6), ()),
            id="hard days in a row, and one before the long run",
        ),
        pytest.param(
            ("recovery", None, "easy", "fast", "recovery", "race", None),
            *((_WED,), (0, None, None, 3, 4, 5, None), (2,)),
            id="a last fast session and a jog before the race",
        ),
    ],
)
def test_arrange_leaves_what_the_plan_puts_side_by_side(
    roles: _Roles,
    out: tuple[int, ...],
    days: tuple[int | None, ...],
    skipped: tuple[int, ...],
) -> None:
    assert days_off.arrange(roles, out) == Arrangement(
        days=days, skipped=skipped, is_long_run_easy=False
    )


def _broken_rules(
    roles: _Roles, out: Collection[int], first: int, now: Arrangement
) -> Iterator[str]:
    hard = {"threshold", "fast", "test", "race"}
    planned = [n for n in days_off.WEEK if roles[n] is not None]
    if sorted([*(s for s in now.days if s is not None), *now.skipped]) != planned:
        yield "every session is run once or skipped"
    before: Role | None = "long"
    for day, session in enumerate(now.days):
        role = roles[session] if session is not None else None
        if session is not None:
            if day in out:
                yield "no run on a day that is out"
            if session != day and (day < first or abs(session - day) > 4):
                yield "runs move to a day ahead, and not far"
            if role == "long" and day < _FRI:
                yield "the long run is at the end of the week"
            if before == "long" and role != "recovery":
                yield "a long run is followed by a jog or a rest"
            if role in hard and before in hard:
                yield "a day between hard sessions"
            if role in ("test", "race") and before is not None:
                yield "a free day before a test or race"
        before = role


@pytest.mark.parametrize("roles", [_USUAL, _TEST_WEEK, _RACE_WEEK])
def test_arrange_breaks_no_rule_whichever_days_are_out(roles: _Roles) -> None:
    every_out = [o for size in range(8) for o in combinations(days_off.WEEK, size)]
    assert [
        (out, first, rule)
        for out in every_out
        for first in days_off.WEEK
        for rule in _broken_rules(
            roles, out, first, days_off.arrange(roles, out, first)
        )
    ] == []
