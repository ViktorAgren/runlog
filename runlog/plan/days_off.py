"""Fit a week's sessions around days without running.

Hard sessions keep a day between them: recovery takes one to two days after threshold
work and at least two after anything faster (Stanley et al. 2013). An easy long run asks
far less (Seiler et al. 2007), so when there is no other way it may follow a hard day,
without its faster finish. When days run out the easy running goes first, because
intensity is what keeps fitness up (Spiering et al. 2021). Before a test or a race,
rest counts for more than any run that fell out.

Pure: a session is known by the weekday it was planned for, 0 for Monday to 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, assert_never

from runlog.plan.revise import zone_of

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from runlog.plan.schedule import PlannedSession

Role = Literal["recovery", "easy", "long", "threshold", "fast", "test", "race"]

WEEK = range(7)
_FRIDAY = 4
_HARD: frozenset[Role] = frozenset({"threshold", "fast", "test", "race"})

# A run further from its day than this is no longer recognised as the session.
_MAX_SHIFT = 4
# A hard session closer than this to a test or race would still be in the legs.
_FRESH_DAYS = 3
# What a change costs. Leaving a run out costs more than moving it, so runs only go when
# the days don't hold them, and then the ones that build the least.
_TOUCHED = 3
_LONG_AFTER_HARD = 15
_LONG_ON_FRIDAY = 45
_LONG_AFTER_TEST = 40


@dataclass(frozen=True, slots=True, kw_only=True)
class Arrangement:
    """A week's sessions on the days there are."""

    days: tuple[int | None, ...]  # Monday to Sunday: the session to run, None for rest
    skipped: tuple[int, ...]
    is_long_run_easy: bool  # it follows a hard day, so its faster finish goes


def role_of(session: PlannedSession) -> Role | None:
    """What a session asks of the days around it; None on a rest day."""
    if session.is_rest:
        return None
    if session.is_race:
        return "race"
    if session.test_distance_m is not None:
        return "test"
    if not session.is_easy:
        return "threshold" if zone_of(session.kind) == "Threshold" else "fast"
    name = session.kind.lower()
    if name.startswith("long"):
        return "long"
    return "recovery" if name.startswith("recovery") else "easy"


def _worth(role: Role) -> int:
    """How much a run builds, next to the others."""
    match role:
        case "recovery":
            return 10
        case "easy":
            return 30
        case "threshold":
            return 95
        case "fast":
            return 100
        case "long":
            return 110
        case "test" | "race":
            return 1000
        case _:
            assert_never(role)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Week:
    roles: tuple[Role | None, ...]
    out: frozenset[int]
    done: frozenset[int]
    goal: int | None  # the day planned for a test or race

    def can_move(self, session: int, day: int) -> bool:
        role, shift = self.roles[session], abs(day - session)
        if role in ("test", "race"):
            return role == "test" and session in self.out and shift == 1
        if role == "long":
            return day >= _FRIDAY
        if self.goal is not None and role not in _HARD:
            return False
        return shift <= _MAX_SHIFT

    def can_follow(self, session: int, day: int, before: int | None) -> bool:
        """Whether a session can go on a day, after the day before's run or a rest."""
        if session == day and (session == self.goal or before in (None, day - 1)):
            return True  # what the plan puts side by side can stay that way
        role = self.roles[session]
        yesterday = self.roles[before] if before is not None else None
        if day == 0 or yesterday == "long":  # the week before ends with one too
            return role == "recovery"
        if role in ("test", "race"):
            return yesterday is None
        return not (role in _HARD and yesterday in _HARD)

    def is_strained(self, session: int, day: int, before: int | None) -> bool:
        """Whether a long run follows a hard day that the plan didn't put before it."""
        if before is None or (before, session) == (day - 1, day):
            return False
        return self.roles[session] == "long" and self.roles[before] in _HARD

    def cost(self, session: int, day: int, before: int | None) -> int:
        """What running a session on a day costs next to running it as planned."""
        if session == day:
            moved = 0
        elif self.roles[session] == "long" and day == _FRIDAY:
            moved = _LONG_ON_FRIDAY
        else:
            moved = _TOUCHED + abs(day - session)
        is_strained = self.is_strained(session, day, before)
        return moved + (_LONG_AFTER_HARD if is_strained else 0)

    def cost_of_skipping(self, sessions: Collection[int]) -> int:
        worth = 0
        for session in sessions:
            role = self.roles[session]
            if role == "long" and self.goal is not None:
                worth += _LONG_AFTER_TEST
            elif role is not None:
                worth += _worth(role)
        return worth

    def is_fresh_for_goal(self, days: Sequence[int | None]) -> bool:
        """Whether no hard session has moved up close to the week's test or race."""
        if self.goal is None or self.goal in self.done or self.goal not in days:
            return True
        at = days.index(self.goal)
        return not any(
            session is not None
            and self.roles[session] in _HARD
            and (at != self.goal or (session != day and session not in self.done))
            for day, session in enumerate(days[:at])
            if at - day < _FRESH_DAYS
        )


def arrange(
    roles: Sequence[Role | None],
    out: Collection[int],
    first: int = 0,
    done: Mapping[int, int] | None = None,
) -> Arrangement:
    """The best way to run a week without the days that are ``out``.

    Days before ``first`` are over: their sessions were run, unless their day is out.
    ``done`` has the sessions known to be run, with the day each was run on.
    """
    planned = [n for n in WEEK if roles[n] is not None]
    ran = dict(done or {})
    ran |= {n: n for n in planned if n < first and n not in out and n not in ran}
    week = _Week(
        roles=tuple(roles),
        out=frozenset(out),
        done=frozenset(ran),
        goal=next((n for n in WEEK if roles[n] in ("test", "race")), None),
    )
    over = {day: session for session, day in ran.items()}
    is_open = [n >= first and n not in out and n not in over for n in WEEK]
    best: tuple[int, tuple[int | None, ...]] = (10**9, ())

    def place(days: tuple[int | None, ...], left: frozenset[int], cost: int) -> None:
        nonlocal best
        day = len(days)
        if cost + 10 * (len(left) - sum(is_open[day:])) >= best[0]:
            return
        if day == len(WEEK):
            cost += week.cost_of_skipping(left)
            if cost < best[0] and week.is_fresh_for_goal(days):
                best = (cost, days)
            return
        if not is_open[day]:
            place((*days, over.get(day)), left, cost)
            return
        before = days[-1] if days else None
        for session in sorted(left, key=lambda s: abs(s - day)):
            if (session == day or week.can_move(session, day)) and week.can_follow(
                session, day, before
            ):
                extra = week.cost(session, day, before)
                place((*days, session), left - {session}, cost + extra)
        place((*days, None), left, cost)

    place((), frozenset(planned) - ran.keys(), 0)
    days = best[1]
    return Arrangement(
        days=days,
        skipped=tuple(n for n in planned if n not in days),
        is_long_run_easy=any(
            session is not None and week.is_strained(session, day, before)
            for day, (before, session) in enumerate(pairwise(days), start=1)
        ),
    )
