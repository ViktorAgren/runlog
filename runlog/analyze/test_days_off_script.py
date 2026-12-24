"""Unit tests for the script that fits the plan's page around days without running."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path
from textwrap import dedent, fill
from typing import TYPE_CHECKING

import pytest

from runlog.analyze import html_report, plan_page
from runlog.analyze.plan_page import Coaching, PlanPage
from runlog.coach import projection, weekly
from runlog.coach.projection import Kind, TrainingDay
from runlog.domain import ActivityId
from runlog.plan.schedule import PlannedSession, parse_schedule
from runlog.plan.test_grading import _detail, _lap

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping

    from runlog.plan.progress import WorkoutDetail

_NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(_NODE is None, reason="Node runs the page's script")

_RECOVERY = "Recovery | 6:40–7:10/km | ≤135 | 30 min"
_THRESHOLD = "Threshold | 4:50–5:00/km | 160–170 | 4×[6 min T · 90 s jog] · ~60 min"
_EASY = "Easy | 6:00–6:40/km | ≤150 | 60 min"
_VO2 = "VO2 | 4:30–4:40/km | 170–180 | 5×[3 min I · 2 min jog] · ~50 min"
_REST = "Rest | — | — | Full rest"
_LONG = "Long | 6:00–6:40/km | ≤150 | 1:40; last 15 min @ Marathon 5:30–5:40/km"
_TEST = "5k TT | by feel | max | WU 15 min → 5 km → CD 10 min · ~50 min"
_RACE = "10k RACE | 4:45/km | max | go"

_USUAL = (_RECOVERY, _THRESHOLD, _EASY, _VO2, _REST, _EASY, _LONG)
_WEEKS = (
    *(_USUAL, _USUAL, _USUAL),
    (_RECOVERY, _THRESHOLD, _EASY, _EASY, _REST, _TEST, _LONG),
    (_RECOVERY, _THRESHOLD, _EASY, _REST, _REST, _RACE, _RECOVERY),
)
_MONDAY = date(2026, 6, 8)
_PLAN = "# Plan 2026-06-01\n" + "".join(
    f"| {day:%b} {day.day} | {day:%a} | {row} |\n"
    for n, week in enumerate(_WEEKS)
    for offset, row in enumerate(week)
    for day in [_MONDAY + timedelta(weeks=n, days=offset)]
)
_SCHEDULE = parse_schedule(_PLAN, Path("p.md"), date(2026, 6, 1))
_REPS = {
    "Threshold": [_lap(360, 1220.0, 162.0, 168.0), _lap(90, 200.0, 150.0, 165.0)] * 4,
    "VO2": [_lap(180, 655.0, 172.0, 178.0), _lap(120, 270.0, 150.0, 170.0)] * 5,
}

_GIVEN = """
const { page, today, out } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
"""
_WEEKS_AS_TEXT = """
for (const { slots, hours, isChanged, change } of fitWeeks(page, today, new Set(out))) {
  if (!isChanged && !change) continue;
  const runs = slots.map(({ iso, day, isOut, isEased }) => {
    const name = day && !day.session.is_rest ? day.kind : isOut ? '×' : '–';
    const words = isEased ? ` "${day.session.description}"` : '';
    return `${WEEKDAYS[weekday(iso)]} ${day?.run ? '✓ ' : ''}${name}${words}`;
  });
  console.log(`${shortDate(slots[0].iso)}: ${runs.join(', ')}. ${hours} h`);
  if (change) console.log([change.title, ...change.said].join('\\n'));
}
"""
_FREE_DAYS = """
for (const { slots, canMove } of fitWeeks(page, today, new Set(out))) {
  const free = slots.filter(slot => canMove && !slot.isFixed);
  console.log(free.map(slot => WEEKDAYS[weekday(slot.iso)]).join(' ') || 'none');
}
"""


def _day(month_day: float) -> date:
    """6.11 for 11 June."""
    month, day = divmod(round(month_day * 100), 100)
    return date(2026, month, day)


def _days(first: float, last: float) -> list[date]:
    start, length = _day(first), (_day(last) - _day(first)).days + 1
    return [start + timedelta(days=n) for n in range(length)]


def _trained(runs: Iterable[tuple[date, PlannedSession]]) -> list[TrainingDay]:
    """The days as run: an easy minute adds 1, a long run's 1.5 and a hard one's 2."""
    days: dict[date, TrainingDay] = {}
    for day, session in runs:
        kind: Kind = "easy" if session.is_easy else "reps"
        if session.kind == "Long":
            kind = "long"
        minutes = session.minutes or 0.0
        load = minutes * {"easy": 1.0, "long": 1.5, "reps": 2.0}[kind]
        if (earlier := days.get(day)) is not None:
            minutes, load = minutes + earlier.minutes, load + earlier.load
        days[day] = TrainingDay(day=day, kind=kind, minutes=minutes, load=load)
    return list(days.values())


def _run(day: date, session: PlannedSession) -> WorkoutDetail:
    reps = _REPS.get(session.kind)
    return replace(
        _detail((_lap(900, 2500.0), *reps, _lap(600, 1500.0)) if reps else ()),
        activity_id=ActivityId(session.day.toordinal()),
        day=day,
        moving_s=round((session.minutes or 0.0) * 60),
        hard_pct=0.0 if session.is_easy else 40.0,
    )


def _page(
    through: float,
    missed: Collection[date] = (),
    moved: Mapping[date, date] | None = None,
) -> PlanPage:
    """The page after eight usual weeks and what was run of the plan until a day."""
    ran_on = {s.day: s.day for s in _SCHEDULE.sessions if s.day not in missed}
    ran_on |= moved or {}
    runs = [
        (day, session)
        for session in _SCHEDULE.sessions
        if (day := ran_on.get(session.day)) is not None
        if day <= _day(through) and not session.is_rest
    ]
    before = [
        (session.day - timedelta(weeks=n), session)
        for n in range(8, 0, -1)
        for session in _SCHEDULE.sessions[: len(_USUAL)]
        if not session.is_rest
    ]
    coaching = Coaching(
        road=None,
        projection=projection.project(
            _SCHEDULE, _trained([*before, *runs]), _day(through)
        ),
        checkpoints=None,
        speeds=(),
        history=(),
        pacing=None,
        then_and_now=None,
        weeks=(),
    )
    details = [_run(day, session) for day, session in runs]
    reviews = weekly.review_plan(_SCHEDULE, details, _day(through))
    return plan_page.build_page(_SCHEDULE, reviews, _day(through), coaching)


def _printed(driver: str, page: PlanPage, today: date, out: Collection[date]) -> str:
    """What a few lines of script print about the page's plan, on a narrow screen."""
    rules = Path(html_report.__file__).parent / "templates" / "days_off.js.j2"
    given = {"page": asdict(page), "today": today, "out": out}
    assert _NODE is not None
    ran = subprocess.run(
        [_NODE, "-e", rules.read_text(encoding="utf-8") + _GIVEN + driver],
        input=json.dumps(given, default=str),
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    lines = [fill(line, 72, subsequent_indent="  ") for line in ran.stdout.splitlines()]
    return "".join(f"{line}\n" for line in lines)


@pytest.fixture(scope="module")
def ahead() -> PlanPage:
    """The page on the Monday the plan starts."""
    return _page(6.07)


@pytest.mark.parametrize(
    ("out", "told"),
    [
        pytest.param([], "", id="none"),
        pytest.param(
            _days(6.11, 6.11),
            """\
            8 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu ×, Fri VO2, Sat Easy,
              Sun Long run. 6:00 h
            All 6 runs still fit
            Thursday’s VO2 session moves to Friday.
            That takes your fitness on race day from 62.3 to 62.4.
            """,
            id="a hard session moves",
        ),
        pytest.param(
            _days(6.12, 6.12),
            """\
            8 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu VO2, Fri ×, Sat Easy,
              Sun Long run. 6:00 h
            Nothing changes
            There is no run on that day.
            """,
            id="the rest day",
        ),
        pytest.param(
            _days(6.11, 6.12),
            """\
            8 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu ×, Fri ×, Sat VO2, Sun
              Long run "1:40". 5:00 h
            5 of 6 runs fit
            Thursday’s VO2 session moves to Saturday.
            The long run follows a hard day, so keep it easy to the end.
            Skip Saturday’s easy run.
            Your fitness on race day: 61.7 instead of 62.3.
            """,
            id="the easy run makes way",
        ),
        pytest.param(
            _days(6.09, 6.13),
            """\
            8 Jun: Mon Recovery, Tue ×, Wed ×, Thu ×, Fri ×, Sat ×, Sun Long run.
              2:10 h
            2 of 6 runs fit
            Skip the other 4 runs.
            Your fitness on race day: 58.4 instead of 62.3.
            """,
            id="too many to name",
        ),
        pytest.param(
            [_day(6.11), _day(7.12)],
            """\
            8 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu ×, Fri VO2, Sat Easy,
              Sun Long run. 6:00 h
            All 6 runs still fit
            Thursday’s VO2 session moves to Friday.
            That takes your fitness on race day from 62.3 to 62.4.
            6 Jul: Mon Recovery, Tue Threshold, Wed Easy, Thu –, Fri –, Sat Race,
              Sun ×. 2:30 h
            4 of 5 runs fit
            Skip Sunday’s recovery jog.
            """,
            id="a day after the race",
        ),
    ],
)
def test_fit_weeks_moves_a_week_around_the_days_that_are_out(
    ahead: PlanPage, out: list[date], told: str
) -> None:
    assert _printed(_WEEKS_AS_TEXT, ahead, _MONDAY, out) == dedent(told)


@pytest.mark.parametrize(
    ("out", "told"),
    [
        pytest.param(
            _days(6.12, 6.16),
            """\
            8 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu VO2, Fri ×, Sat ×, Sun
              ×. 3:20 h
            4 of 6 runs fit
            Skip Saturday’s easy run and Sunday’s long run.
            Run 30 instead of 60 min on Thu 18 Jun, run 30 instead of 60 min on Sat
              20 Jun and rest on Mon 22 Jun instead of the recovery jog. Otherwise
              your load ratio would reach 1.39 on Tue 23 Jun, over the 1.3 limit.
            Your fitness on race day: 58.1 instead of 62.3.
            15 Jun: Mon ×, Tue ×, Wed Threshold, Thu Easy, Fri VO2, Sat Easy, Sun
              Long run. 4:30 h
            5 of 6 runs fit
            Tuesday’s threshold session moves to Wednesday, Wednesday’s easy run to
              Thursday and Thursday’s VO2 session to Friday.
            Skip Monday’s recovery jog.
            Run 30 instead of 60 min on Thu 18 Jun, run 30 instead of 60 min on Sat
              20 Jun and rest on Mon 22 Jun instead of the recovery jog. Otherwise
              your load ratio would reach 1.39 on Tue 23 Jun, over the 1.3 limit.
            Your fitness on race day: 58.1 instead of 62.3.
            22 Jun: Mon –, Tue Threshold, Wed Easy, Thu VO2, Fri –, Sat Easy, Sun
              Long run. 5:30 h
            A little less this week
            Rest on Mon 22 Jun instead of the recovery jog. Otherwise your load
              ratio would reach 1.33 on Thu 25 Jun, over the 1.3 limit.
            """,
            id="easy runs, and then a jog",
        ),
        pytest.param(
            _days(6.09, 6.14),
            """\
            8 Jun: Mon Recovery, Tue ×, Wed ×, Thu ×, Fri ×, Sat ×, Sun ×. 0:30 h
            1 of 6 runs fit
            Skip the other 5 runs.
            Run 45 instead of 60 min on Wed 17 Jun, run 45 instead of 60 min on Wed
              24 Jun and run 30 instead of 60 min on Wed 1 Jul. Otherwise your load
              ratio would reach 1.31 on Sun 21 Jun, over the 1.3 limit.
            Your fitness on race day: 55.4 instead of 62.3.
            15 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu VO2, Fri –, Sat Easy,
              Sun Long run. 5:45 h
            A little less this week
            Run 45 instead of 60 min on Wed 17 Jun. Otherwise your load ratio would
              reach 1.31 on Sun 21 Jun, over the 1.3 limit.
            22 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu VO2, Fri –, Sat Easy,
              Sun Long run. 5:45 h
            A little less this week
            Run 45 instead of 60 min on Wed 24 Jun. Otherwise your load ratio would
              reach 1.32 on Wed 24 Jun, over the 1.3 limit.
            29 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu Easy, Fri –, Sat
              Test, Sun Long run. 5:30 h
            A little less this week
            Run 30 instead of 60 min on Wed 1 Jul. Otherwise your load ratio would
              reach 1.33 on Wed 1 Jul, over the 1.3 limit.
            """,
            id="not the run that comes first after a rest",
        ),
    ],
)
def test_fit_weeks_takes_easy_running_out_where_the_load_would_climb_too_fast(
    ahead: PlanPage, out: list[date], told: str
) -> None:
    assert _printed(_WEEKS_AS_TEXT, ahead, _MONDAY, out) == dedent(told)


def test_fit_weeks_asks_for_a_new_plan_after_a_longer_break(ahead: PlanPage) -> None:
    out = _days(6.22, 7.01)
    assert _printed(_WEEKS_AS_TEXT, ahead, _MONDAY, out) == dedent("""\
        22 Jun: Mon ×, Tue ×, Wed ×, Thu ×, Fri ×, Sat ×, Sun ×. 0:00 h
        A week without running
        Back at full training after this many days off, your load ratio would
          reach 1.54 on Wed 8 Jul, over the 1.3 limit. Moving runs can’t fix
          that, so have the weeks after planned again.
        Your fitness on race day: 49.7 instead of 62.3.
        29 Jun: Mon ×, Tue ×, Wed ×, Thu Easy, Fri –, Sat Test, Sun Long run.
          3:30 h
        3 of 6 runs fit
        Skip Monday’s recovery jog, Tuesday’s threshold session and Wednesday’s
          easy run. This close to the test, rest does more for you than making
          it up.
        Back at full training after this many days off, your load ratio would
          reach 1.54 on Wed 8 Jul, over the 1.3 limit. Moving runs can’t fix
          that, so have the weeks after planned again.
        Your fitness on race day: 49.7 instead of 62.3.
        6 Jul: Mon Recovery, Tue Threshold, Wed Easy, Thu –, Fri –, Sat Race,
          Sun Recovery. 3:00 h
        Too much after your days off
        As planned, your load ratio would reach 1.54 on Wed 8 Jul, over the 1.3
          limit. Have this week planned again first.
        """)


@pytest.mark.parametrize(
    ("out", "told"),
    [
        pytest.param(
            _days(7.04, 7.04),
            """\
            29 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu –, Fri Test, Sat ×,
              Sun Long run. 5:00 h
            5 of 6 runs fit
            Saturday’s test moves to Friday.
            Skip Thursday’s easy run. This close to the test, rest does more for you
              than making it up.
            Your fitness on race day: 61.1 instead of 62.3.
            """,
            id="the test goes a day early",
        ),
        pytest.param(
            _days(7.05, 7.05),
            """\
            29 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu Easy, Fri –, Sat
              Test, Sun ×. 4:20 h
            5 of 6 runs fit
            Skip Sunday’s long run.
            Your fitness on race day: 59.2 instead of 62.3.
            """,
            id="the day after the test",
        ),
        pytest.param(
            _days(7.03, 7.05),
            """\
            29 Jun: Mon Recovery, Tue Threshold, Wed Easy, Thu Easy, Fri ×, Sat ×,
              Sun ×. 3:30 h
            4 of 6 runs fit
            Skip Sunday’s long run.
            There is no good day left for the 5 km test. It sets your next speeds,
              so run it on the first weekend you can.
            Your fitness on race day: 57.1 instead of 62.3.
            """,
            id="no day for the test",
        ),
        pytest.param(
            _days(7.08, 7.08),
            """\
            6 Jul: Mon Recovery, Tue Threshold, Wed ×, Thu –, Fri –, Sat Race, Sun
              Recovery. 2:00 h
            4 of 5 runs fit
            Skip Wednesday’s easy run. This close to the race, rest does more for
              you than making it up.
            """,
            id="race week",
        ),
    ],
)
def test_fit_weeks_puts_rest_first_before_a_test_or_race(
    ahead: PlanPage, out: list[date], told: str
) -> None:
    assert _printed(_WEEKS_AS_TEXT, ahead, _MONDAY, out) == dedent(told)


@pytest.mark.parametrize(
    ("page", "today", "out", "told"),
    [
        pytest.param(
            *(_page(6.11, missed=_days(6.11, 6.11)), 6.12, []),
            """\
            8 Jun: Mon ✓ Recovery, Tue ✓ Threshold, Wed ✓ Easy, Thu ×, Fri VO2, Sat
              Easy, Sun Long run. 6:00 h
            All 6 runs still fit
            Thursday’s VO2 session moves to Friday.
            That takes your fitness on race day from 61.2 to 62.4.
            """,
            id="a missed run finds a new day by itself",
        ),
        pytest.param(
            _page(6.12, moved={_day(6.11): _day(6.12)}),
            *(6.13, _days(6.11, 6.11)),
            """\
            8 Jun: Mon ✓ Recovery, Tue ✓ Threshold, Wed ✓ Easy, Thu ×, Fri ✓ VO2,
              Sat Easy, Sun Long run. 6:00 h
            """,
            id="a moved run is done",
        ),
        pytest.param(
            *(_page(6.11), 6.12, _days(6.11, 6.11), ""),
            id="a run on a day that was out after all",
        ),
        pytest.param(
            *(_page(6.14, missed=_days(6.11, 6.11)), 6.14, [], ""),
            id="a missed run when the week is over",
        ),
        pytest.param(
            *(_page(7.11, missed=_days(7.11, 7.11)), 7.12, [], ""),
            id="a race that is not in the exports yet",
        ),
        pytest.param(
            _page(6.11, missed=_days(6.11, 6.11), moved={_day(6.10): _day(6.11)}),
            *(6.11, []),
            """\
            8 Jun: Mon ✓ Recovery, Tue ✓ Threshold, Wed –, Thu ✓ Easy, Fri VO2, Sat
              Easy, Sun Long run. 6:00 h
            All 6 runs still fit
            Thursday’s VO2 session moves to Friday.
            That takes your fitness on race day from 61.2 to 62.4.
            """,
            id="another session run today",
        ),
        pytest.param(
            _page(
                through=6.11,
                missed=_days(6.08, 6.08),
                moved={_day(6.09): _day(6.10), _day(6.10): _day(6.11)},
            ),
            *(6.12, []),
            """\
            8 Jun: Mon ×, Tue ✓ Easy, Wed ✓ Threshold, Thu ✓ VO2, Fri Recovery, Sat
              Easy, Sun Long run. 6:00 h
            All 6 runs still fit
            Monday’s recovery jog moves to Friday.
            That takes your fitness on race day from 62.1 to 62.4.
            """,
            id="two runs on Thursday, one of them Wednesday's",
        ),
        pytest.param(
            *(_page(7.02, missed=_days(6.23, 6.28)), 7.03, []),
            """\
            29 Jun: Mon ✓ Recovery, Tue ✓ Threshold, Wed ✓ Easy, Thu ✓ Easy, Fri –,
              Sat Test, Sun Long run. 5:45 h
            A little less this week
            Run 1:25 instead of 1:40 h on Sun 5 Jul. Otherwise your load ratio would
              reach 1.31 on Sun 5 Jul, over the 1.3 limit.
            """,
            id="only a run still ahead gets shorter",
        ),
    ],
)
def test_fit_weeks_follows_what_was_run(
    page: PlanPage, today: float, out: list[date], told: str
) -> None:
    assert _printed(_WEEKS_AS_TEXT, page, _day(today), out) == dedent(told)


@pytest.mark.parametrize(
    ("through", "today", "free"),
    [
        pytest.param(6.07, 6.08, "Mon Tue Wed Thu Fri Sat Sun", id="a week ahead"),
        pytest.param(6.09, 6.12, "Wed Thu Fri Sat Sun", id="days not exported yet"),
        pytest.param(6.11, 6.11, "Fri Sat Sun", id="today's run is done"),
        pytest.param(6.14, 6.14, "none", id="the week is done"),
    ],
)
def test_fit_weeks_lets_only_open_days_be_taken_out(
    through: float, today: float, free: str
) -> None:
    this_week, *_, race_week = _printed(
        _FREE_DAYS, _page(through), _day(today), ()
    ).splitlines()
    assert (this_week, race_week) == (free, "Mon Tue Wed Thu Fri Sun")


def test_the_rules_load_along_with_the_rest_of_the_page(
    ahead: PlanPage, tmp_path: Path
) -> None:
    html = html_report.render_plan(ahead, {}, tmp_path).read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text(html.split("<script>\n")[1].split("</script>")[0], "utf-8")
    assert _NODE is not None
    ran = subprocess.run(
        [_NODE, "--check", script], capture_output=True, check=False, text=True
    )
    assert ran.stderr == ""
