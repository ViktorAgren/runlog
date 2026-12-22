"""Read a planned session as belt settings: how long at which speed.

A plan writes a session as "WU 15 min + 4×[6 min T · 90 s jog] + CD 10 min". A speed
comes from the text where it names one, and from the plan's zone table where it names a
zone. A session with a part that can't be read has no settings at all, because a list
with a gap in it would look complete.

Strides are left out: they carry no speed, as they are run off the belt.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from runlog.plan.schedule import parse_pace

if TYPE_CHECKING:
    from runlog.plan.schedule import PlannedSession, PlanSchedule

Effort = Literal[1, 2, 3, 4, 5]  # from recovery to the hardest work

_TOTAL = re.compile(r"\s*·\s*~\s*\d+\s*min\b.*$")
_PARTS = re.compile(r"\s+(?:\+|→)\s+")
_EDGE = re.compile(r"^(WU|CD)\s+(\d+)\s*min\b")
_SET = re.compile(
    r"^(\d+)\s*[×x]\s*\[\s*([\d.]+)\s*(min|s)\b([^·\]]*)"
    r"·\s*([\d.]+)\s*(min|s)\s+jog\s*\]"
)
_SHORT_SET = re.compile(r"^(\d+)\s*[×x]\s*(\d+)\s*s\b")
_KMH = re.compile(r"([\d.]+)\s*km/h")
_AT_MARATHON = re.compile(r"@\s*marathon\b", re.IGNORECASE)

# The zone table has no speed for the rests: an easy jog between reps, and a walk
# until ready after the short fast ones.
_JOG_KMH = 8.0
_WALK_KMH = 6.0
_WALK_S = 90.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """One belt setting."""

    name: str
    effort: Effort
    seconds: float
    kmh: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Block:
    """Steps run in order, as many times as the set asks for."""

    times: int
    steps: tuple[Step, ...]


def _seconds(length: str, unit: str) -> float:
    return float(length) * (60 if unit == "min" else 1)


def _at_zone(
    name: str, zone: str, effort: Effort, seconds: float, plan: PlanSchedule
) -> Step | None:
    kmh = plan.belt_kmh(zone)
    if kmh is None:
        return None
    return Step(name=name, effort=effort, seconds=seconds, kmh=kmh)


def _work(asked: str, seconds: float, plan: PlanSchedule) -> Step | None:
    """One rep, from what the plan writes after its length: "T" or "@ 4:06/km (…)"."""
    if speed := _KMH.search(asked):
        pace, _slow = parse_pace(asked)
        at_goal = plan.race is not None and pace == plan.race.pace_low_s
        return Step(
            name="Goal pace" if at_goal else "Rep",
            effort=5,
            seconds=seconds,
            kmh=float(speed.group(1)),
        )
    match asked.split():
        case ["T", *_]:
            return _at_zone("Threshold", "threshold", 4, seconds, plan)
        case ["VO2", *_]:
            return _at_zone("VO2", "vo2", 5, seconds, plan)
        case _:
            return None


def _test(distance_m: float, seconds: float) -> Block:
    # Rounded up to the next speed a belt has, so that holding it is fast enough.
    kmh = math.ceil(round(distance_m / seconds * 36, 6)) / 10
    step = Step(
        name=f"{distance_m / 1000:g} km test", effort=5, seconds=seconds, kmh=kmh
    )
    return Block(times=1, steps=(step,))


def _read_set(part: str, plan: PlanSchedule) -> Block | None:
    if reps := _SET.match(part):
        times, length, unit, asked, rest, rest_unit = reps.groups()
        work = _work(asked, _seconds(length, unit), plan)
        between = Step(
            name="Jog", effort=1, seconds=_seconds(rest, rest_unit), kmh=_JOG_KMH
        )
    elif (short := _SHORT_SET.match(part)) and (speed := _KMH.search(part)):
        times, length = short.groups()
        work = Step(
            name="Fast", effort=5, seconds=float(length), kmh=float(speed.group(1))
        )
        between = Step(name="Walk or jog", effort=1, seconds=_WALK_S, kmh=_WALK_KMH)
    else:
        return None
    return Block(times=int(times), steps=(work, between)) if work else None


def _read_part(
    part: str, plan: PlanSchedule, distance_m: float | None, test_s: float | None
) -> Block | None:
    if edge := _EDGE.match(part):
        seconds = _seconds(edge.group(2), "min")
        if edge.group(1) == "WU":
            step = _at_zone("Warm-up", "easy", 1, seconds, plan)
        else:
            step = _at_zone("Cool-down", "recovery", 1, seconds, plan)
        return Block(times=1, steps=(step,)) if step else None
    if distance_m and test_s and re.search(rf"\b{distance_m / 1000:g}\s*km?\b", part):
        return _test(distance_m, test_s)
    return _read_set(part, plan)


def _easy_run(session: PlannedSession, plan: PlanSchedule) -> list[Step | None]:
    if session.minutes is None:
        return [None]
    finish_s = session.finish.seconds if session.finish else 0.0
    easy_s = session.minutes * 60 - finish_s
    if session.kind.lower().startswith("recovery"):
        return [_at_zone("Recovery", "recovery", 1, easy_s, plan)]
    easy = _at_zone("Easy", "easy", 2, easy_s, plan)
    if not finish_s:
        return [easy]
    if not _AT_MARATHON.search(session.description):
        return [None]
    return [easy, _at_zone("Marathon pace", "marathon", 3, finish_s, plan)]


def read_blocks(
    session: PlannedSession, plan: PlanSchedule, test_s: float | None
) -> tuple[Block, ...]:
    """The session as belt settings; empty when the plan doesn't spell them out.

    ``test_s`` is the time to run a race or time trial in.
    """
    if session.is_rest or session.is_race:
        return ()
    if session.is_easy:
        steps = _easy_run(session, plan)
        blocks = [Block(times=1, steps=(step,)) if step else None for step in steps]
    else:
        parts = _PARTS.split(_TOTAL.sub("", session.description))
        blocks = [
            _read_part(part, plan, session.test_distance_m, test_s)
            for part in parts
            if _KMH.search(part) or not _SHORT_SET.match(part)
        ]
    readable = [block for block in blocks if block is not None]
    return tuple(readable) if len(readable) == len(blocks) else ()
