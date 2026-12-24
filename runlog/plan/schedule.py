"""Parse the dated session tables out of a training-plan markdown file.

Plans rendered since the 2026-07-16 revision carry per-week tables in the
form ``| Date | Day | Type | Pace | HR | Session |`` with rows like
``| Jul 23 | Thu | Intervals (VO2) | 4:26-4:37/km | 182-193 | WU 2 km ... |``.
This module turns those rows into typed sessions so the daily coach commands
can look up "what does the plan say for today?". Older plans with undated
(Day-only) tables simply yield an empty schedule — callers degrade to cards
without the plan comparison.

Duplicate dates keep the last row seen (a revision overriding an earlier
table in the same file).
"""

from __future__ import annotations

import itertools
import re
from calendar import monthrange
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import TYPE_CHECKING

from runlog.domain import RaceGoal

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
_DAY_CELL = re.compile(r"^([A-Z][a-z]{2})\s+(\d{1,2})$")
_PACE_BAND = re.compile(r"(\d+):(\d{2})\s*-\s*(\d+):(\d{2})")
_PACE_SINGLE = re.compile(r"(\d+):(\d{2})\s*/km")
_HR_BAND = re.compile(r"(\d{2,3})\s*-\s*(\d{2,3})")
_HR_CAP = re.compile(r"[≤<]\s*(\d{2,3})")
# Upper case only: "Race-pace reps" is a workout, not a race.
_RACE = re.compile(r"\bRACE\b")
_TEST = re.compile(r"\b(?:RACE|CHECKPOINT|TIME TRIAL|TT)\b")
_RACE_DISTANCE = re.compile(r"([\d.]+)\s*km?\b")
# "4×[6 min T · 90 s jog]": the brackets mark the main set, which keeps short
# add-ons such as "6×30 s fast" out.
_REP_SET = re.compile(r"(\d+)\s*[×x]\s*\[\s*([\d.]+)\s*(min|s)\b")
# "1:45; last 15 min @ Marathon 4:55-5:10/km"
_FINISH = re.compile(r"\blast\s+(\d+)\s*min\s*@(.*)")
# "… · ~55 min" gives a workout's whole length; easy running opens with it, as
# "60 min", "25-30 min" or "1:45".
_TOTAL_MIN = re.compile(r"~\s*(\d+)\s*min\b")
_LEADING_MIN = re.compile(r"^(\d+)(?:\s*-\s*\d+)?\s*min\b")
_LEADING_CLOCK = re.compile(r"^(\d+):(\d{2})\b")
_EASY_KIND = re.compile(r"^(?:easy|recovery|long|strides)\b", re.IGNORECASE)
_REVISED = re.compile(r"Revised (\d{4}-\d{2}-\d{2})")
_ISO_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")
# A plan's overview gives each block of weeks one row, "| Build | 5-8 | Jan 11 - Feb 7
# | ... | ~6:15 → 6:45 (W8 lighter) |", with the hours of its first and last week.
_BLOCK_DATES = re.compile(r"^([A-Z][a-z]{2} \d{1,2})\s*-\s*([A-Z][a-z]{2} \d{1,2})$")
_BLOCK_HOURS = re.compile(r"^~\s*(\d+):(\d{2})(?:\s*→\s*(\d+):(\d{2}))?")
_BLOCK_NUMBER = re.compile(r"^\d+\s*·\s*")
_LIGHTER_WEEK = 0.8
# The zone table gives a belt speed next to each band: "12.4-12.9 km/h · set 12.6".
_BELT_SPEED = re.compile(r"km/h\b.*\bset\s+(\d+(?:\.\d+)?)")
_RPE = re.compile(r"^\d{1,2}(?:-\d{1,2})?$")
_MARKS = re.compile(r"\*\*|`")
_ITALICS = re.compile(r"\*([^*]+)\*")
# Dates run forward through a plan, but may step back this far: to a table revising
# earlier weeks, or to the start of a plan edited months after it began.
_STEP_BACK = timedelta(days=150)


@dataclass(frozen=True, slots=True, kw_only=True)
class RepSet:
    """The main set of an interval session."""

    count: int
    seconds: float  # planned length of one rep


@dataclass(frozen=True, slots=True, kw_only=True)
class Finish:
    """The faster closing stretch planned for a long run."""

    seconds: float
    pace_low_s: float | None
    pace_high_s: float | None


@dataclass(frozen=True)
class PlannedSession:
    day: date
    weekday: str  # as written, e.g. "Thu"
    kind: str  # Type cell without markdown emphasis, e.g. "Intervals (VO2)"
    pace_low_s: float | None  # fast bound of the band, s/km
    pace_high_s: float | None  # slow bound; equals low for single targets
    hr_low: int | None  # None for a cap ("≤150"), which only sets hr_high
    hr_high: int | None
    pace_text: str  # raw cell, for "by feel" / "—" display
    hr_text: str
    description: str
    is_rest: bool
    is_race: bool
    # The speed training may get to before the next test, which can be past the pace
    # range. It comes from the line to the goal, not from the plan's text.
    reach_kmh: float | None = None

    @property
    def fastest_s(self) -> float | None:
        """The fastest pace it may be run at, s/km."""
        if self.pace_low_s is None or self.reach_kmh is None:
            return self.pace_low_s
        return min(self.pace_low_s, 3600 / self.reach_kmh)

    @property
    def rep_set(self) -> RepSet | None:
        match = _REP_SET.search(self.description)
        if match is None:
            return None
        count, length, unit = match.groups()
        return RepSet(
            count=int(count), seconds=float(length) * (60 if unit == "min" else 1)
        )

    @property
    def finish(self) -> Finish | None:
        match = _FINISH.search(self.description)
        if match is None:
            return None
        low, high = parse_pace(match.group(2))
        return Finish(
            seconds=int(match.group(1)) * 60, pace_low_s=low, pace_high_s=high
        )

    def without_finish(self) -> PlannedSession:
        """The same long run, easy to the end."""
        match = _FINISH.search(self.description)
        if match is None:
            return self
        return replace(self, description=self.description[: match.start()].rstrip(" ;"))

    @property
    def minutes(self) -> float | None:
        """Planned length of the whole session; None when it is given in km."""
        text = _normalize_dashes(self.description).strip()
        if clock := _LEADING_CLOCK.match(text):
            return float(int(clock.group(1)) * 60 + int(clock.group(2)))
        length = _TOTAL_MIN.search(text) or _LEADING_MIN.match(text)
        return float(length.group(1)) if length else None

    @property
    def is_easy(self) -> bool:
        """Easy, recovery or long running, as opposed to a workout or a race."""
        return _EASY_KIND.match(self.kind) is not None

    @property
    def test_distance_m(self) -> float | None:
        """Distance of a race, checkpoint or time trial; None for anything else."""
        distance = _RACE_DISTANCE.search(self.kind) if _TEST.search(self.kind) else None
        return float(distance.group(1)) * 1000 if distance else None

    @property
    def is_hr_capped(self) -> bool:
        """Easy running led by a heart-rate ceiling, so any slower pace is fine."""
        return self.hr_low is None and self.hr_high is not None


@dataclass(frozen=True, slots=True, kw_only=True)
class OutlinedWeek:
    """A week the plan gives hours for, but no dated sessions yet."""

    monday: date
    minutes: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Phase:
    """A named block of weeks in the plan's overview."""

    monday: date  # of its first week
    name: str


@dataclass(frozen=True, slots=True, kw_only=True)
class BeltSpeed:
    """The treadmill speed the zone table sets for a zone."""

    zone: str  # as written, e.g. "Interval (VO2)"
    kmh: float
    rpe: str | None = None  # effort out of ten, e.g. "6-7"


@dataclass(frozen=True, slots=True, kw_only=True)
class WeekNote:
    """What the plan says about a week, below its sessions."""

    monday: date
    text: str


@dataclass(frozen=True)
class PlanSchedule:
    path: Path
    plan_date: date
    sessions: tuple[PlannedSession, ...]  # date-sorted
    outline: tuple[OutlinedWeek, ...] = ()
    phases: tuple[Phase, ...] = ()
    belt_speeds: tuple[BeltSpeed, ...] = ()
    notes: tuple[WeekNote, ...] = ()

    def session_on(self, day: date) -> PlannedSession | None:
        return next((s for s in self.sessions if s.day == day), None)

    def belt_kmh(self, zone: str) -> float | None:
        """The belt speed of the zone with ``zone`` in its name, in lower case."""
        return next((b.kmh for b in self.belt_speeds if zone in b.zone.lower()), None)

    def rpe(self, zone: str) -> str | None:
        """How hard running in a zone should feel, found the same way."""
        return next((b.rpe for b in self.belt_speeds if zone in b.zone.lower()), None)

    @property
    def race(self) -> PlannedSession | None:
        return next((s for s in self.sessions if s.is_race), None)

    @property
    def race_goal(self) -> RaceGoal | None:
        race = self.race
        distance_m = race.test_distance_m if race else None
        if race is None or distance_m is None:
            return None
        pace_s = race.pace_low_s
        return RaceGoal(
            day=race.day,
            distance_m=distance_m,
            target_s=pace_s * distance_m / 1000 if pace_s is not None else None,
        )


def find_active_plan(plans_dir: Path) -> Path | None:
    """The most recently modified plan markdown, or None when there is none."""
    candidates = sorted(
        plans_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return candidates[0] if candidates else None


def load_schedule(path: Path) -> PlanSchedule:
    fallback = date.fromtimestamp(path.stat().st_mtime)
    return parse_schedule(path.read_text(encoding="utf-8"), path, fallback)


def monday_of(day: date) -> date:
    """The Monday that opens a day's week."""
    return day - timedelta(days=day.weekday())


def _normalize_dashes(cell: str) -> str:
    return cell.replace("–", "-").replace("—", "-").replace("−", "-")


def parse_pace(cell: str) -> tuple[float | None, float | None]:
    """(fast_s, slow_s) per km from a pace cell; (None, None) for no band."""
    text = _normalize_dashes(cell).strip()
    if not text or text == "-" or "by feel" in text.lower():
        return None, None
    band = _PACE_BAND.search(text)
    if band:
        low = int(band.group(1)) * 60 + int(band.group(2))
        high = int(band.group(3)) * 60 + int(band.group(4))
        return float(low), float(high)
    single = _PACE_SINGLE.search(text)
    if single:
        seconds = float(int(single.group(1)) * 60 + int(single.group(2)))
        return seconds, seconds
    return None, None


def _parse_hr(cell: str) -> tuple[int | None, int | None]:
    text = _normalize_dashes(cell).strip()
    band = _HR_BAND.search(text)
    if band:
        return int(band.group(1)), int(band.group(2))
    cap = _HR_CAP.search(text)
    return None, int(cap.group(1)) if cap else None


def _parse_day(cell: str, near: date) -> date | None:
    """Resolve "Jul 23" to the first such day from ``_STEP_BACK`` before ``near``."""
    match = _DAY_CELL.match(cell.strip())
    if match is None or match.group(1) not in _MONTHS:
        return None
    month, number = _MONTHS[match.group(1)], int(match.group(2))
    days = (
        date(year, month, number)
        for year in (near.year - 1, near.year, near.year + 1)
        if 1 <= number <= monthrange(year, month)[1]
    )
    return next((day for day in days if day >= near - _STEP_BACK), None)


def _plan_date(text: str, fallback: date) -> date:
    revised = _REVISED.search(text)
    if revised:
        return date.fromisoformat(revised.group(1))
    for line in text.splitlines()[:10]:
        iso = _ISO_DATE.search(line)
        if iso:
            return date.fromisoformat(iso.group(1))
    return fallback


def _cells(line: str) -> list[str]:
    """The cells of a table row, without emphasis; none for any other line."""
    if not line.lstrip().startswith("|"):
        return []
    return [
        cell.strip() for cell in line.replace("**", "").strip().strip("|").split("|")
    ]


def _session_rows(
    text: str, plan_date: date
) -> Iterator[tuple[int, date, Sequence[str]]]:
    """Each dated session row: its line in the text, its day and its cells."""
    # Each row is dated from the one before it: the plan date moves with every edit,
    # so on its own it would send December's sessions to the wrong year in January.
    near = plan_date
    for number, line in enumerate(text.splitlines()):
        cells = _cells(line)
        day = _parse_day(cells[0], near) if len(cells) >= 6 else None
        if day is not None:
            near = day
            yield number, day, cells


def session_days(text: str, plan_date: date) -> dict[int, date]:
    """The day of every session row, by its line in the text."""
    return {number: day for number, day, _cells in _session_rows(text, plan_date)}


def _outlined_weeks(cells: Sequence[str], near: date) -> list[OutlinedWeek]:
    """The weeks of an overview row; none when the row isn't one."""
    dates = [m for c in cells if (m := _BLOCK_DATES.match(_normalize_dashes(c)))]
    hours = [m for c in cells if (m := _BLOCK_HOURS.match(c))]
    if not dates or not hours:
        return []
    first = _parse_day(dates[0].group(1), near)
    last = _parse_day(dates[0].group(2), first) if first else None
    if first is None or last is None or last < first:
        return []
    monday = monday_of(first)
    count = (last - monday).days // 7 + 1
    from_h, from_min, to_h, to_min = hours[0].groups()
    opening = int(from_h) * 60 + int(from_min)
    closing = int(to_h) * 60 + int(to_min) if to_h else opening
    step = (closing - opening) / max(count - 1, 1)
    minutes = [opening + step * n for n in range(count)]
    if "lighter" in hours[0].string:
        minutes[-1] *= _LIGHTER_WEEK
    return [
        OutlinedWeek(monday=monday + timedelta(weeks=n), minutes=length)
        for n, length in enumerate(minutes)
    ]


def _belt_speeds(rows: Iterable[Sequence[str]]) -> tuple[BeltSpeed, ...]:
    return tuple(
        BeltSpeed(
            zone=cells[0],
            kmh=float(speed.group(1)),
            rpe=next((c for c in cells if _RPE.match(_normalize_dashes(c))), None),
        )
        for cells in rows
        for cell in cells
        if (speed := _BELT_SPEED.search(cell)) is not None
    )


def _week_notes(text: str, plan_date: date) -> tuple[WeekNote, ...]:
    """The first paragraph in italics below each week's sessions."""
    days = session_days(text, plan_date)
    notes: dict[date, str] = {}
    monday: date | None = None
    numbered = enumerate(text.splitlines())
    for is_blank, lines in itertools.groupby(
        numbered, lambda line: not line[1].strip()
    ):
        if is_blank:
            continue
        paragraph = list(lines)
        dated = [days[number] for number, _line in paragraph if number in days]
        words = " ".join(line.strip() for _number, line in paragraph)
        if dated:
            monday = monday_of(dated[-1])
        elif words.startswith("#"):
            monday = None
        elif monday and (note := _ITALICS.fullmatch(_MARKS.sub("", words))):
            notes.setdefault(monday, note.group(1))
    return tuple(WeekNote(monday=day, text=note) for day, note in notes.items())


def parse_schedule(text: str, path: Path, fallback_date: date) -> PlanSchedule:
    """Extract every dated session row; non-matching lines are ignored."""
    plan_date = _plan_date(text, fallback_date)
    by_day: dict[date, PlannedSession] = {}
    for _number, day, cells in _session_rows(text, plan_date):
        kind = cells[2]
        pace_low, pace_high = parse_pace(cells[3])
        hr_low, hr_high = _parse_hr(cells[4])
        by_day[day] = PlannedSession(
            day=day,
            weekday=cells[1],
            kind=kind,
            pace_low_s=pace_low,
            pace_high_s=pace_high,
            hr_low=hr_low,
            hr_high=hr_high,
            pace_text=cells[3],
            hr_text=cells[4],
            description=cells[5],
            is_rest="rest" in kind.lower(),
            is_race=_RACE.search(kind) is not None,
        )
    dated = {monday_of(day) for day in by_day}
    rows = [_cells(line) for line in text.splitlines()]
    blocks = [
        (cells[0], weeks)
        for cells in rows
        if (weeks := _outlined_weeks(cells, plan_date))
    ]
    outline = {week.monday: week for _name, weeks in blocks for week in weeks}
    return PlanSchedule(
        path=path,
        plan_date=plan_date,
        sessions=tuple(sorted(by_day.values(), key=lambda s: s.day)),
        outline=tuple(
            week for day, week in sorted(outline.items()) if day not in dated
        ),
        phases=tuple(
            Phase(monday=weeks[0].monday, name=_BLOCK_NUMBER.sub("", name))
            for name, weeks in blocks
        ),
        belt_speeds=_belt_speeds(rows),
        notes=_week_notes(text, plan_date),
    )
