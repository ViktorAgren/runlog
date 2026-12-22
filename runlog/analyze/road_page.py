"""Lay the road to the goal race out as the report's first page.

Pure formatting: every number comes ready from :mod:`runlog.coach.road`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from runlog.analyze.forecast import format_race_time
from runlog.analyze.report_model import FigureRef, RoadPage, Section, Table
from runlog.coach import paces
from runlog.coach import projection as projections
from runlog.coach import road as roads

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import date

    from runlog.analyze.analytics import EffortRecord
    from runlog.analyze.forecast import RaceForecast
    from runlog.analyze.report_model import Tone
    from runlog.coach.paces import Proposal, ZonePaces
    from runlog.coach.projection import ProjectedWeek, Projection
    from runlog.coach.road import Line, PastTest, Road, Standing
    from runlog.coach.same_speed import SameSpeed

_TONES: dict[Standing, Tone] = {
    "NOT TESTED YET": "neutral",
    "ON TRACK": "good",
    "BEHIND": "bad",
}
_NONE = "-"


def _date(day: date) -> str:
    return f"{day:%a %-d %b %Y}"


def _heart_rate(effort: EffortRecord, hr_max: float) -> str:
    if effort.avg_hr is None:
        return _NONE
    return f"{effort.avg_hr:.0f} ({effort.avg_hr / hr_max:.0%} of max)"


def _predicted(forecast: RaceForecast | None) -> str:
    return format_race_time(forecast.predicted_s) if forecast else _NONE


def _past_row(past: PastTest, line: Line, hr_max: float) -> tuple[str, ...]:
    test, effort = past.test, past.test.effort
    if past.needed_s is not None:
        asked = format_race_time(past.needed_s)
    else:
        asked = "the line starts here" if test == line.start else _NONE
    return (
        _date(effort.when),
        f"{effort.label}, treadmill" if test.indoor else effort.label,
        f"{format_race_time(effort.seconds)} "
        f"({format_race_time(effort.pace_s_per_km)}/km)",
        _heart_rate(effort, hr_max),
        format_race_time(line.worth_s(test)),
        _predicted(past.forecast),
        asked,
    )


def _tests_table(road: Road, hr_max: float) -> Table:
    km = road.line.distance_m / 1000
    return Table(
        header=(
            "Date",
            "Test",
            "Result",
            "Heart rate",
            f"Worth over {km:g} km",
            "Predicted before",
            "Line asks for",
        ),
        rows=(
            *(_past_row(past, road.line, hr_max) for past in road.past),
            *(
                (
                    _date(ahead.day),
                    f"{ahead.distance_m / 1000:g}k",
                    "to come",
                    _NONE,
                    _NONE,
                    _predicted(ahead.forecast),
                    format_race_time(ahead.needed_s),
                )
                for ahead in road.ahead
            ),
        ),
    )


def _speed_row(group: SameSpeed) -> tuple[str, ...]:
    change = _NONE
    if group.trend is not None:
        low, high = group.trend.ci_30d
        change = f"{group.trend.per_30_days:+.1f} bpm ({low:+.1f} to {high:+.1f})"
    where = "reps" if group.point == "reps" else "steady"
    return (
        f"{group.kmh:.1f} km/h ({format_race_time(3600 / group.kmh)}/km), {where}",
        str(len(group.readings)),
        f"{group.readings[0].day:%-d %b}",
        f"{group.readings[-1].hr:.0f} bpm",
        change,
        group.direction,
    )


def _zone_row(z: ZonePaces) -> tuple[str, ...]:
    now, worth = (f"{'–'.join(band.paces)}/km" for band in (z.now, z.worth))
    if z.move == "STAYS":
        return (z.zone, now, worth, "stays", _NONE)
    new = z.proposed
    return (z.zone, now, worth, f"{'–'.join(new.paces)}/km", f"{new.belt} km/h")


def _new_paces(proposal: Proposal, hr_max: float) -> Section:
    lines = [*paces.describe(proposal, hr_max), paces.how_to_apply(proposal)]
    return Section(
        paces.title(proposal),
        "\n".join(line for line in lines if line is not None),
        [],
        Table(
            header=("Zone", "In the plan", "The test is worth", "Proposed", "Belt"),
            rows=tuple(_zone_row(zone) for zone in proposal.zones),
        ),
    )


def _between_tests(road: Road, path: str) -> Section:
    return Section(
        "Between tests",
        "Heart rate on the treadmill at the same speed and the same point of the "
        "session: the fourth minute of the second and third rep, or minutes 15 to 30 "
        "of a steady run. Falling means that speed has become easier.",
        [
            FigureRef(
                "Heart rate at the same belt speed",
                path,
                "One panel per speed, all on one scale. An orange line marks a change "
                "too steady to be scatter.",
            )
        ],
        Table(
            header=(
                "Speed",
                "Sessions",
                "Since",
                "Latest",
                "Change per 30 days (95% range)",
                "Heart rate is",
            ),
            rows=tuple(_speed_row(group) for group in road.same_speed),
        ),
    )


def _week_row(week: ProjectedWeek) -> tuple[str, ...]:
    hours, minutes = divmod(round(week.minutes), 60)
    monday = f"{week.monday:%-d %b}"
    return (
        f"{monday}, outlined" if week.outlined else monday,
        f"{hours}:{minutes:02d} h",
        f"{week.load:.0f}",
        f"{week.fitness:.0f}",
        f"{week.form:+.0f}",
        f"{week.peak_ratio:.2f}" if week.peak_ratio is not None else _NONE,
    )


def _plan_ahead(projection: Projection, path: str) -> Section:
    return Section(
        "The plan ahead",
        " ".join(projections.describe(projection)),
        [
            FigureRef(
                "Fitness and form to race morning",
                path,
                "One value per week, on Sunday evening: solid is what you have run, "
                "dashed is the plan. A planned session counts the load per minute of "
                "your own sessions of its kind over the last eight weeks. An outlined "
                "week has only its hours in the plan, so it takes the shape of the "
                "longest dated week.",
            )
        ],
        Table(
            header=(
                "Week of",
                "Running",
                "Load",
                "Fitness after",
                "Form after",
                "Highest ACWR",
            ),
            rows=tuple(_week_row(week) for week in projection.weeks),
        ),
    )


def build_page(
    road: Road,
    proposal: Proposal | None,
    projection: Projection | None,
    hr_max: float,
    figures: Mapping[str, str],
) -> RoadPage:
    """The page's content; ``figures`` maps a chart's name to its path."""
    km = road.line.distance_m / 1000
    sections = [
        Section(
            "Tests",
            f"Every result is converted to a time over {km:g} km, so different "
            "distances can be compared. A prediction uses only the runs before its "
            "test, so it can't be adjusted afterwards.",
            [
                FigureRef(
                    "Tests against the line to the goal",
                    figures["road_to_goal"],
                    "Filled circles are tests, the dashed line runs from the last test "
                    "before the plan to the goal, and the open circle is what your "
                    "runs so far predict for the next test.",
                )
            ],
            _tests_table(road, hr_max),
        )
    ]
    if proposal is not None:
        sections.append(_new_paces(proposal, hr_max))
    if road.same_speed:
        sections.append(_between_tests(road, figures["same_speed"]))
    if projection is not None:
        sections.append(_plan_ahead(projection, figures["plan_ahead"]))
    return RoadPage(
        title=f"Road to {format_race_time(road.line.target_s)}",
        standing=road.standing,
        tone=_TONES[road.standing],
        notes=tuple(roads.describe(road, hr_max)),
        sections=tuple(sections),
    )
