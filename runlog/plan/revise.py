"""Put new pace bands into a plan's markdown.

Sessions already run keep the bands they were run to, so they are still graded against
what was planned. What changes is everything that says what to run next: the sessions
from the first one at a new pace, the notes after it, the zone table and the belt
speeds listed for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from runlog.analyze.forecast import format_race_time
from runlog.plan.schedule import parse_schedule, session_days

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

    from runlog.plan.schedule import PlannedSession, PlanSchedule

Zone = Literal["Threshold", "VO2"]

# How plans name the two zones: "Threshold (sharpen)", "VO2 + flat speed",
# "Intervals (VO2)".
_NAMES: dict[Zone, str] = {"Threshold": "threshold", "VO2": "vo2|interval"}


class PlanRevisionError(ValueError):
    """A plan whose sessions would read wrongly with the new bands in it."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Band:
    """A pace band in seconds per km."""

    fast_s: int
    slow_s: int

    @property
    def middle_s(self) -> float:
        return (self.fast_s + self.slow_s) / 2

    @property
    def paces(self) -> tuple[str, str]:
        """Both ends in min/km, as a plan writes them: fast end first."""
        return format_race_time(self.fast_s), format_race_time(self.slow_s)

    @property
    def speeds(self) -> tuple[str, str]:
        """Both ends in km/h, as a plan writes them: slow end first."""
        return f"{3600 / self.slow_s:.1f}", f"{3600 / self.fast_s:.1f}"

    @property
    def belt(self) -> str:
        """Treadmill speed for the middle of the band."""
        return f"{3600 / self.middle_s:.1f}"


@dataclass(frozen=True, slots=True, kw_only=True)
class BandChange:
    zone: Zone
    old: Band
    new: Band
    first_day: date  # first session to run at the new pace


def zone_of(label: str) -> Zone | None:
    """The zone a session type or a zone-table row is about."""
    named = (z for z, names in _NAMES.items() if re.match(names, label, re.IGNORECASE))
    return next(named, None)


def _swap(text: str, change: BandChange) -> str:
    """Every mention of the old band, in min/km or km/h, turned into the new one."""
    for old, new in (
        (change.old.paces, change.new.paces),
        (change.old.speeds, change.new.speeds),
    ):
        first, last = map(re.escape, old)
        text = re.sub(
            rf"(?<![\d:.]){first}(\s*[-–—−]\s*){last}(?![\d:])",
            rf"{new[0]}\g<1>{new[1]}",
            text,
        )
    return text


def _update_settings(line: str, change: BandChange) -> str:
    """The zone's own row in the zone table, and its belt speed wherever one is set."""
    names, belt = _NAMES[change.zone], change.new.belt
    if re.match(rf"\|[\s*]*(?:{names})", line, re.IGNORECASE):
        line = re.sub(r"(\bset )\d+\.\d", rf"\g<1>{belt}", _swap(line, change))
    return re.sub(
        rf"((?:{names}) \*\*)\d+\.\d(?=\*\*)",
        rf"\g<1>{belt}",
        line,
        flags=re.IGNORECASE,
    )


def _note(
    changes: Sequence[BandChange], today: date, reason: str, first_day: date
) -> str:
    moves = "; ".join(
        f"{c.zone} {'–'.join(c.old.paces)} → {'–'.join(c.new.paces)}/km, "
        f"belt {c.new.belt} km/h"
        for c in changes
    )
    return (
        f"> **Revised {today}** after {reason}: {moves}. Sessions before "
        f"{first_day:%-d %b} keep the bands they were run to.\n"
    )


def _with_new_bands(
    session: PlannedSession, changes: Sequence[BandChange]
) -> PlannedSession:
    for change in changes:
        old, new = change.old, change.new
        if (session.pace_low_s, session.pace_high_s) == (old.fast_s, old.slow_s):
            session = replace(
                session,
                pace_low_s=float(new.fast_s),
                pace_high_s=float(new.slow_s),
            )
        session = replace(
            session,
            pace_text=_swap(session.pace_text, change),
            description=_swap(session.description, change),
        )
    return session


def revise(
    text: str,
    schedule: PlanSchedule,
    changes: Sequence[BandChange],
    today: date,
    reason: str,
) -> str:
    """The plan with new bands in what is still to be run, and a note on top.

    Raises PlanRevisionError if any session would then read differently than meant.
    """
    first_day = min(change.first_day for change in changes)
    days = session_days(text, schedule.plan_date)
    lines: list[str] = []
    ahead = False
    for number, line in enumerate(text.splitlines(keepends=True)):
        # Notes and undated tables belong with the sessions they follow.
        ahead = days[number] >= first_day if number in days else ahead
        for change in changes:
            line = _update_settings(line, change)
            if ahead:
                line = _swap(line, change)
        lines.append(line)
    title, *rest = lines
    gap = "" if rest and not rest[0].strip() else "\n"
    note = _note(changes, today, reason, first_day)
    revised = "".join([title, "\n", note, gap, *rest])

    after = parse_schedule(revised, schedule.path, schedule.plan_date)
    meant = tuple(
        _with_new_bands(s, changes) if s.day >= first_day else s
        for s in schedule.sessions
    )
    if (after.sessions, after.outline) != (meant, schedule.outline):
        raise PlanRevisionError(
            f"{schedule.path.name} would not read right with the new bands from "
            f"{first_day}, so it was left as it is"
        )
    return revised
