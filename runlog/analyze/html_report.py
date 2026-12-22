"""Render a :class:`~runlog.analyze.report_model.ReportModel` to a self-contained
HTML dashboard.

Figures are inlined as base64 data URIs so the single ``report.html`` needs no
sibling assets and can be shared as one file. jinja2 does the templating; the
modern-dashboard CSS lives in the template.
"""

from __future__ import annotations

import re
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from jinja2.utils import htmlsafe_json_dumps

from runlog.analyze import svg

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from runlog.analyze.activities_view import ActivityDetail, ActivityRow
    from runlog.analyze.plan_page import PlanPage, TracePoint
    from runlog.analyze.report_model import ReportModel, Section
    from runlog.domain import ActivityId

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _pace(seconds: float | None) -> str:
    """m:ss for a pace in s/km (template filter), or '-' when absent."""
    if seconds is None:
        return "-"
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    env.filters["pace"] = _pace
    return env


def _inline_svg(path: Path) -> str:
    """Return the figure's ``<svg>`` markup for inlining (drops the XML prolog)."""
    text = path.read_text(encoding="utf-8")
    start = text.find("<svg")
    return text[start:] if start != -1 else text


def _inline_sections(listed: Sequence[Section], out_dir: Path) -> list[dict[str, Any]]:
    """Each section with its existing figures inlined as SVG; empty ones dropped."""
    sections: list[dict[str, Any]] = []
    for section in listed:
        figures = [
            {"title": fig.title, "caption": fig.caption, "svg": _inline_svg(path)}
            for fig in section.figures
            if (path := out_dir / fig.path).exists()
        ]
        if figures or section.narrative:
            sections.append(
                {
                    "title": section.title,
                    "narrative": section.narrative,
                    "figures": figures,
                    "table": section.table,
                }
            )
    return sections


def render(model: ReportModel, out_dir: Path) -> Path:
    """Write ``out_dir/report.html`` with every figure embedded, return its path."""
    html = (
        _env()
        .get_template("report.html.j2")
        .render(
            model=model,
            sections=_inline_sections(model.sections, out_dir),
            road_sections=_inline_sections(
                model.road.sections if model.road else (), out_dir
            ),
        )
    )
    report_path = out_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def render_activity_pages(
    details: Sequence[ActivityDetail], out_dir: Path
) -> list[Path]:
    """Write ``out_dir/activities/<id>.html`` per workout, return the paths."""
    template = _env().get_template("activity.html.j2")
    activities_dir = out_dir / "activities"
    activities_dir.mkdir(parents=True, exist_ok=True)
    for stale in activities_dir.glob("*.html"):
        stale.unlink()  # keep the folder matching the current run set, no orphans
    written: list[Path] = []
    for detail in details:
        charts = [
            svg.line_chart(
                chart.points,
                title=chart.title,
                unit=chart.unit,
                color=chart.color,
                y_format=chart.y_format,
                min_span=chart.min_span,
            )
            for chart in detail.charts
        ]
        html = template.render(detail=detail, charts=charts)
        page = activities_dir / f"{detail.activity_id}.html"
        page.write_text(html, encoding="utf-8")
        written.append(page)
    return written


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def render_gallery(model: ReportModel, out_dir: Path) -> Path:
    """Write ``out_dir/figures.html``: every figure grouped by section, browsable."""
    sections = _inline_sections(model.all_sections, out_dir)
    for section in sections:
        section["slug"] = _slug(section["title"])
    figure_count = sum(len(section["figures"]) for section in sections)
    html = (
        _env()
        .get_template("gallery.html.j2")
        .render(sections=sections, figure_count=figure_count)
    )
    path = out_dir / "figures.html"
    path.write_text(html, encoding="utf-8")
    return path


def render_catalog(rows: Sequence[ActivityRow], out_dir: Path) -> Path:
    """Write ``out_dir/activities.html``: the full-history, sortable run catalog."""
    html = _env().get_template("catalog.html.j2").render(activities=rows)
    path = out_dir / "activities.html"
    path.write_text(html, encoding="utf-8")
    return path


def render_plan(
    page: PlanPage, traces: Mapping[ActivityId, Sequence[TracePoint]], out_dir: Path
) -> Path:
    """Write ``out_dir/plan.html``: the plan's page, with the traces of its runs."""
    data = htmlsafe_json_dumps(
        {"page": asdict(page), "traces": traces}, default=str, separators=(",", ":")
    )
    html = _env().get_template("plan.html.j2").render(page=page, data=data)
    path = out_dir / "plan.html"
    path.write_text(html, encoding="utf-8")
    return path


def render_index(
    figure_count: int,
    activity_count: int,
    out_dir: Path,
    plan_title: str | None = None,
) -> Path:
    """Write ``out_dir/index.html``: the landing linking every other page."""
    html = (
        _env()
        .get_template("index.html.j2")
        .render(
            figure_count=figure_count,
            activity_count=activity_count,
            plan_title=plan_title,
        )
    )
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
