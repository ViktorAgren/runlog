"""Render coaching cards to compact plain text (no ANSI, aligned columns)."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, assert_never

from runlog.analyze import forecast
from runlog.coach import paces, progression
from runlog.coach import projection as projections
from runlog.coach import road as roads
from runlog.plan.grading import RaceGrade, RepGrade, SteadyGrade

if TYPE_CHECKING:
    from datetime import date

    from runlog.coach.daily import LastCard, TodayCard
    from runlog.coach.limiters import LimiterCard
    from runlog.coach.paces import Proposal
    from runlog.coach.progression import NextSpeed
    from runlog.coach.projection import Projection
    from runlog.coach.road import Road
    from runlog.coach.weekly import SessionReview, WeeklyCard, WeekReview
    from runlog.plan.grading import FinishGrade, SessionGrade
    from runlog.plan.progress import WorkoutDetail
    from runlog.plan.schedule import PlannedSession

_LABEL = 11  # label column width; values begin one space past it


def _row(label: str, value: str) -> str:
    return f"{label:<{_LABEL}} {value}"


def _pace(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}:{secs:02d}"


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def render_today(card: TodayCard, belt: NextSpeed | None = None) -> str:
    """The morning card, with the belt speed when today's session is due a new one."""
    lines = [f"TODAY — {card.day:%a %Y-%m-%d}"]

    if card.readiness is not None:
        lines.append(_row("Readiness", f"{card.readiness.score:.1f}  (normal 40-60)"))
        markers = " · ".join(
            f"{name} {z:+.1f}" for name, z in card.readiness.contributors.items()
        )
        if markers:
            lines.append(_row("  markers", markers))
    else:
        lines.append(_row("Readiness", "—"))

    parts: list[str] = []
    if card.yesterday_trimp is not None:
        pct = (
            f" ({card.trimp_pctile:.0f}th pctile 90d)"
            if card.trimp_pctile is not None
            else ""
        )
        parts.append(f"TRIMP {card.yesterday_trimp:.0f}{pct}")
    if card.tsb is not None:
        parts.append(f"TSB {card.tsb:+.1f}")
    if card.acwr is not None:
        parts.append(f"ACWR {card.acwr:.2f}")
    lines.append(_row("Yesterday", " · ".join(parts) if parts else "—"))
    through = card.load_through
    if through is not None and through < card.day - timedelta(days=1):
        lines.append(
            _row(
                "Data",
                f"ends {through:%a %-d %b}: later days are unknown, "
                "import a newer export",
            )
        )

    if card.session is not None:
        lines.append(_row("Plan", f"{card.session.kind} — {card.session.description}"))
    else:
        lines.append(_row("Plan", "no active plan schedule"))
    if belt is not None:
        lines.append(_row("Belt", progression.describe(belt)))

    lines.append(
        _row("Guidance", f"{card.guidance.action} — {card.guidance.reasons[0]}")
    )

    if card.forecast is not None:
        lines.append(_row("Race", forecast.describe(card.forecast, card.day)))

    if card.fresh_records:
        recs = " · ".join(
            f"NEW {r.scope.replace('_', '-')} {r.label}" for r in card.fresh_records
        )
        lines.append(_row("Records", recs))
    elif card.standing_records:
        pbs = " · ".join(r.label for r in card.standing_records)
        lines.append(_row("PBs", pbs))
    return "\n".join(lines)


def _hr_row(session: PlannedSession, measured: str, verdict: str | None) -> str:
    result = f"{measured}  {verdict or 'no band'}" if measured else "not recorded"
    return _row("  hr", f"{session.hr_text} → {result}")


def _finish_row(finish: FinishGrade | None) -> str:
    if finish is None:
        return _row("  finish", "no faster lap at the end")
    hr = f", HR {finish.avg_hr:.0f}" if finish.avg_hr is not None else ""
    return _row(
        "  finish",
        f"{_clock(finish.seconds)} at {_pace(finish.pace_s_per_km)}/km{hr}"
        f"  {finish.pace_verdict or 'no band'}",
    )


def _grade_rows(session: PlannedSession, grade: SessionGrade | None) -> list[str]:
    match grade:
        case RepGrade():
            done = f"{grade.full} of {grade.planned}" if grade.planned else grade.full
            pace = _pace(grade.pace_s_per_km)
            verdict: str = grade.pace_verdict or "no band"
            if grade.pace_verdict == "WITHIN REACH":
                verdict = "FASTER (fine, the line to your goal asks for it)"
            peak = f"peak {grade.peak_hr:.0f}" if grade.peak_hr is not None else ""
            return [
                _row("  reps", f"{done} · {' '.join(_pace(p) for p in grade.paces)}"),
                _row("  pace", f"{session.pace_text} → {pace}  {verdict}"),
                _hr_row(session, peak, grade.hr_verdict),
            ]
        case SteadyGrade():
            verdict = grade.pace_verdict or "no band"
            if session.is_hr_capped and grade.pace_verdict == "SLOWER":
                verdict = "SLOWER (fine, HR leads)"
            heart = [
                f"{name} {value:.0f}"
                for name, value in (("avg", grade.avg_hr), ("peak", grade.peak_hr))
                if value is not None
            ]
            rows = [
                _row(
                    "  pace",
                    f"{session.pace_text} → {_pace(grade.pace_s_per_km)}  {verdict}",
                ),
                _hr_row(session, ", ".join(heart), grade.hr_verdict),
            ]
            if session.finish is not None:
                rows.append(_finish_row(grade.finish))
            return rows
        case RaceGrade():
            km = grade.distance_m / 1000
            hr = f" · HR {grade.avg_hr:.0f}" if grade.avg_hr is not None else ""
            pace = _pace(grade.seconds / km)
            return [
                _row("  result", f"{km:g}k in {_clock(grade.seconds)} · {pace}/km{hr}")
            ]
        case None:
            return ["  not graded: the laps don't show the planned session"]
        case _:
            assert_never(grade)


def render_last(card: LastCard) -> str:
    d = card.detail
    hr = (
        f"HR {d.avg_hr:.0f}/{d.max_hr:.0f}"
        if d.avg_hr is not None and d.max_hr is not None
        else "HR —"
    )
    header = (
        f"LAST RUN — {d.day:%a %Y-%m-%d} · {d.kind} · {d.distance_km:.2f} km · "
        f"{_clock(d.moving_s)} · {_pace(d.avg_pace_s_per_km)}/km · {hr}"
    )
    lines = [header]

    if card.km_splits:
        lines.append(_row("Splits", "  ".join(_pace(s) for s in card.km_splits)))

    pacing: list[str] = []
    if d.gap_pace_s_per_km is not None:
        pacing.append(f"GAP {_pace(d.gap_pace_s_per_km)}/km")
    if d.negative_split_pct is not None:
        pacing.append(f"negative split {d.negative_split_pct:+.1f}%")
    if d.easy_pct is not None:
        pacing.append(
            f"zones E {d.easy_pct:.0f} / M {d.moderate_pct:.0f} / H {d.hard_pct:.0f} %"
        )
    if pacing:
        lines.append(_row("Pacing", " · ".join(pacing)))

    if card.session is not None:
        session = card.session
        lines.append(
            _row(
                "Plan", f"{session.kind} ({session.day:%b %-d}): {session.description}"
            )
        )
        if not session.is_rest:
            lines += _grade_rows(session, card.grade)

    if card.efforts:
        parts = []
        for e in card.efforts:
            if e.is_pb:
                parts.append(f"{e.kind} {_clock(e.seconds)} PB!")
            elif e.pb_seconds is not None:
                parts.append(
                    f"{e.kind} {_clock(e.seconds)} (PB {_clock(e.pb_seconds)})"
                )
            else:
                parts.append(f"{e.kind} {_clock(e.seconds)}")
        lines.append(_row("Efforts", " · ".join(parts)))
    return "\n".join(lines)


def _date(day: date) -> str:
    return f"{day:%a %-d %b}"


def _session_rows(review: SessionReview) -> list[str]:
    session, run = review.session, review.run
    label = _date(session.day)
    if run is None:
        if review.status == "MISSED":
            return [_row(label, f"{session.kind} · MISSED")]
        return [
            _row(label, f"{session.kind} · TO DO · {session.description}"),
            _row("", f"{session.pace_text} · HR {session.hr_text}"),
        ]
    moved = f"MOVED to {_date(run.day)}" if review.status == "MOVED" else review.status
    planned = f" (plan {_clock(session.minutes * 60)})" if session.minutes else ""
    ran = f"{run.distance_km:.1f} km · {_clock(run.moving_s)}{planned}"
    return [
        _row(label, f"{session.kind} · {moved} · {ran}"),
        *_grade_rows(session, review.grade),
    ]


def _unplanned_row(run: WorkoutDetail) -> str:
    hr = f" · HR {run.avg_hr:.0f}" if run.avg_hr is not None else ""
    return _row(
        "Also ran",
        f"{_date(run.day)} · {run.distance_km:.1f} km · {_clock(run.moving_s)} · "
        f"{_pace(run.avg_pace_s_per_km)}/km{hr}",
    )


def _week_rows(week: WeekReview) -> list[str]:
    done = sum(1 for review in week.sessions if review.run is not None)
    km = sum(run.distance_km or 0.0 for run in week.runs)
    ran_s = sum(run.moving_s or 0 for run in week.runs)
    minutes = [review.session.minutes for review in week.sessions]
    known = [length for length in minutes if length is not None]
    planned = f" (plan {_clock(sum(known) * 60)})" if len(known) == len(minutes) else ""
    return [
        f"WEEK OF {week.monday:%-d %b} · {done} of {len(week.sessions)} sessions · "
        f"{km:.1f} km · {_clock(ran_s)}{planned}",
        *(row for review in week.sessions for row in _session_rows(review)),
        *(_unplanned_row(run) for run in week.unplanned),
    ]


def render_weekly(card: WeeklyCard) -> str:
    if card.through is None:
        return "Nothing to review: no runs in the database yet."
    lines = [
        f"WEEKLY REVIEW — {card.day:%a %Y-%m-%d} · data through {_date(card.through)}"
    ]
    if not card.weeks:
        lines.append(f"{card.plan} has no dated sessions for these weeks.")
    for week in card.weeks:
        lines += ["", *_week_rows(week)]
    if card.speeds:
        lines += ["", "NEXT SPEEDS"]
    lines += [
        _row(_date(speed.day), f"{speed.zone} · {progression.describe(speed)}")
        for speed in card.speeds
    ]
    return "\n".join(lines)


def render_road(road: Road, hr_max: float) -> str:
    goal = forecast.format_race_time(road.line.target_s)
    lines = [f"ROAD TO {goal} — {road.standing}", *roads.describe(road, hr_max)]
    for group in road.same_speed:
        first, last = group.readings[0], group.readings[-1]
        lines.append(
            _row(
                f"{group.kmh:.1f} km/h",
                f"{group.point} · HR {last.hr:.0f} on {last.day:%-d %b} · "
                f"{group.direction} over {len(group.readings)} sessions since "
                f"{first.day:%-d %b}",
            )
        )
    return "\n".join(lines)


def render_paces(proposal: Proposal, hr_max: float | None) -> str:
    title = paces.title(proposal).upper()
    return "\n".join([title, *paces.describe(proposal, hr_max)])


def render_goal(
    road: Road,
    proposal: Proposal | None,
    projection: Projection | None,
    hr_max: float,
) -> str:
    """Where the athlete stands, the paces a test proposes, and where the plan leads."""
    parts = [render_road(road, hr_max)]
    if proposal is not None:
        text, command = render_paces(proposal, hr_max), paces.how_to_apply(proposal)
        parts.append(f"{text}\n{command}" if command else text)
    if projection is not None:
        lines = projections.describe(projection)
        parts.append("\n".join(["THE PLAN AHEAD", *lines]))
    return "\n\n".join(parts)


def render_limiters(card: LimiterCard) -> str:
    top = card.findings[0]
    if top.severity < 0.5:
        primary = (
            f"none clear — all axes near your curve (top {top.axis} {top.severity:.1f})"
        )
    else:
        primary = f"{top.axis.capitalize()} (sev {top.severity:.1f})"
    lines = [
        f"LIMITERS — {card.day:%a %Y-%m-%d} · confidence {card.confidence}",
        _row("Primary", primary),
    ]
    if card.confidence_note is not None:
        lines.append(_row("Note", card.confidence_note))
    if card.short_gap_pct is not None and card.long_gap_pct is not None:
        lines.append(
            _row(
                "Curve",
                f"short {card.short_gap_pct:+.0f}% · long {card.long_gap_pct:+.0f}% "
                "vs CS prediction",
            )
        )
    for f in card.findings:
        lines.append(
            _row(f.axis.capitalize(), f"{f.severity:.1f} · {' · '.join(f.reasons)}")
        )
        lines.append(_row("  do", f.prescription))
    return "\n".join(lines)


def plan_prompt_note(card: LimiterCard) -> str:
    """The limiter diagnosis as a compact directive for the plan-generation prompt."""
    top = card.findings[0]
    if top.severity < 0.5:
        return (
            "PRIMARY LIMITER: none clear — every axis sits near the athlete's "
            f"performance curve (strongest: {top.axis} {top.severity:.1f}/3). "
            "Keep the plan balanced; there is no single weakness to target."
        )
    lines = [
        f"PRIMARY LIMITER: {top.axis} (severity {top.severity:.1f}/3, confidence "
        f"{card.confidence}) — bias the plan's emphasis toward fixing it.",
    ]
    if card.confidence_note is not None:
        lines.append(f"- confidence note: {card.confidence_note}")
    lines += [
        f"- {f.axis} ({f.severity:.1f}/3): {'; '.join(f.reasons)} → {f.prescription}"
        for f in card.findings
        if f.severity >= 0.5
    ]
    return "\n".join(lines)
