"""Test that the HTML report is self-contained and shows the model's content."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

from runlog.analyze import html_report, style
from runlog.analyze.activities_view import (
    ActivityDetail,
    ActivityRow,
    Chart,
    LapRow,
    ZoneBand,
)
from runlog.analyze.plan_page import Coaching, build_page
from runlog.analyze.report_model import (
    FigureRef,
    Kpi,
    ReportModel,
    RoadPage,
    Section,
    StatsRow,
    StatsTable,
    Table,
    TodayPlan,
)
from runlog.analyze.test_road_page import build_road
from runlog.coach.test_checkpoints import _CHECKPOINT, _RACE, _TRIAL, _build
from runlog.coach.test_projection import LONGER_PLAN, projected
from runlog.coach.then_and_now import ThenAndNow
from runlog.domain import ActivityId
from runlog.plan.schedule import parse_schedule


def _row() -> ActivityRow:
    return ActivityRow(
        activity_id=7,
        page="activities/7.html",
        date="2026-06-01",
        weekday="Mon",
        sport="Treadmill",
        indoor=True,
        session="Easy",
        source="runna",
        distance_km=5.0,
        duration_s=1500,
        duration_disp="25:00",
        pace_s=300.0,
        pace_disp="5:00/km",
        work_pace_s=None,
        avg_hr=150,
        max_hr=170,
        cadence=160,
        elevation_m=None,
        calories=300,
        load=52,
        ef=1.33,
        gap_s=None,
        gap_disp="-",
        decoupling_pct=1.2,
        easy_pct=80.0,
        moderate_pct=15.0,
        hard_pct=5.0,
        is_pr=True,
        is_off=False,
    )


def _write_figure(out_dir: Path, rel: str) -> None:
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = style.figure("t")
    ax.plot([0, 1], [0, 1])
    style.save(fig, path.parent, path.name)


def _detail() -> ActivityDetail:
    return ActivityDetail(
        activity_id=7,
        title="Treadmill · Easy · 2026-06-01",
        subtitle="Monday · runna",
        session="Easy",
        elevation_m=None,
        header=[("Distance", "5.00 km")],
        analysis=[("Pacing", "even (+0.2%)")],
        charts=[
            Chart(
                title="Heart rate",
                unit="bpm",
                color="#dc2626",
                y_format="int",
                points=[(0.0, 140.0), (1.0, 150.0)],
                min_span=20.0,
            )
        ],
        zones=[ZoneBand("Z2", "Endurance", "134-148", 900, 100)],
        thresholds=[("LT1 (aerobic)", "148 bpm")],
        intervals=None,
        laps=[LapRow(1, "1.00", "5:00", "5:00/km", 145, 160, 170)],
        load=52,
        ef=1.33,
        gap_s=None,
        decoupling_pct=1.2,
        easy_pct=80.0,
        moderate_pct=15.0,
        hard_pct=5.0,
    )


def test_render_embeds_figures_and_kpis(tmp_path: Path) -> None:
    _write_figure(tmp_path, "analytics/pmc.svg")
    model = ReportModel(
        title="Running analytics report",
        subtitle="2025-01-01 to 2026-07-01 · 270 runs",
        generated_at="2026-07-10 09:00",
        kpis=[Kpi("Fitness (CTL)", "46", context="form -9 TSB", tone="neutral")],
        sections=[
            Section(
                "Fitness & form",
                "Fitness/fatigue balance.",
                [FigureRef("Fitness · Fatigue · Form", "analytics/pmc.svg")],
            )
        ],
        stats=StatsTable(
            caption="28 tests, Benjamini-Hochberg FDR at q<0.05",
            rows=[
                StatsRow(
                    label="Walking HR trend",
                    lane="recovery",
                    effect="-0.31 bpm/30d",
                    ci="[-0.52, -0.11]",
                    p="p<.001",
                    q="0.004",
                    n="561",
                    significant=True,
                )
            ],
        ),
    )

    report = html_report.render(model, tmp_path)
    html = report.read_text(encoding="utf-8")

    assert report.name == "report.html"
    # KPI, section, figure, and stats table present; figure embedded.
    checks = (
        "Fitness (CTL)" in html,
        "Fitness &amp; form" in html,  # autoescaped section title
        "<svg" in html,  # the figure is inlined as vector SVG
        "analytics/pmc.svg" not in html,  # path not referenced, only embedded
        "Results — what matters" in html,
        '<table class="stats">' in html,
        'class="sig"' in html,  # the significant row carries the accent
    )
    assert checks == (True, True, True, True, True, True, True)


def _road_page() -> RoadPage:
    return RoadPage(
        title="Road to 41:00",
        standing="ON TRACK",
        tone="good",
        notes=("Your 10k on 2 Jul took 41:50.",),
        sections=(
            Section(
                "Tests",
                "Every result over 10 km.\nThe line asks for more.",
                [FigureRef("The line", "training/road_to_goal.svg")],
                Table(header=("Date", "Result"), rows=(("2 Jul", "41:50"),)),
            ),
        ),
    )


def test_render_opens_on_the_road_page(tmp_path: Path) -> None:
    _write_figure(tmp_path, "training/road_to_goal.svg")
    model = ReportModel(
        title="Report",
        subtitle="",
        generated_at="",
        kpis=[],
        sections=[],
        road=_road_page(),
    )
    html = html_report.render(model, tmp_path).read_text(encoding="utf-8")
    page = html[html.index('<div id="road"') : html.index('<div id="overview"')]
    assert [
        '<button class="tab active" data-tab="road"' in html,
        '<button class="tab" data-tab="overview"' in html,
        '<div id="overview" class="panel" hidden>' in html,
        '<div class="standing good">' in page,
        "<p>Your 10k on 2 Jul took 41:50.</p>" in page,
        '<p class="narrative">Every result over 10 km.</p>' in page,
        '<p class="narrative">The line asks for more.</p>' in page,
        '<td class="num">2 Jul</td><td class="num">41:50</td>' in page,
        "<svg" in page,
    ] == [True] * 9


def test_render_opens_on_the_report_without_a_goal_race(tmp_path: Path) -> None:
    model = ReportModel(
        title="Report", subtitle="", generated_at="", kpis=[], sections=[]
    )
    html = html_report.render(model, tmp_path).read_text(encoding="utf-8")
    assert [
        'data-tab="road"' in html,
        '<button class="tab active" data-tab="overview"' in html,
        '<div id="overview" class="panel">' in html,
    ] == [False, True, True]


def test_render_links_the_plan_when_it_has_a_page(tmp_path: Path) -> None:
    model = ReportModel(
        title="Report", subtitle="", generated_at="", kpis=[], sections=[]
    )
    linked = replace(model, plan_link="plan.html")
    assert [
        '<a class="tab" href="plan.html">Plan</a>'
        in html_report.render(each, tmp_path).read_text(encoding="utf-8")
        for each in (model, linked)
    ] == [False, True]


def test_render_includes_activities_tab_and_rows(tmp_path: Path) -> None:
    model = ReportModel(
        title="Running analytics report",
        subtitle="270 runs",
        generated_at="2026-07-10 09:00",
        kpis=[],
        sections=[],
        activities=[_row()],
    )
    html = html_report.render(model, tmp_path).read_text(encoding="utf-8")
    checks = (
        'data-tab="activities"' in html,  # the tab button
        'id="detail-frame"' in html,  # the detail iframe
        'id="detail-modal"' in html,  # rows open in a modal overlay
        "openActivity('activities/7.html'" in html,  # the row opens its page
        "25:00" in html,  # the row's vital numbers
    )
    assert checks == (True, True, True, True, True)
    analytical = (
        ">Load<" in html and ">GAP<" in html and ">EF<" in html,  # new columns
        '<span class="badge pr">PR</span>' in html,  # the PR row badge
        'class="ibar"' in html,  # the intensity bar
        'id="acts-summary"' in html,  # the live summary bar
    )
    assert analytical == (True, True, True, True)


def test_render_gallery_groups_figures_by_section(tmp_path: Path) -> None:
    _write_figure(tmp_path, "analytics/pmc.svg")
    _write_figure(tmp_path, "training/weekly_volume.svg")
    model = ReportModel(
        title="r",
        subtitle="s",
        generated_at="t",
        kpis=[],
        sections=[
            Section(
                "Fitness & form",
                "Balance.",
                [FigureRef("Fitness · Fatigue · Form", "analytics/pmc.svg")],
            ),
            Section(
                "Volume & consistency",
                "How much.",
                [FigureRef("Weekly volume", "training/weekly_volume.svg")],
            ),
        ],
    )
    page = html_report.render_gallery(model, tmp_path)
    html = page.read_text(encoding="utf-8")
    checks = (
        page.name == "figures.html",
        '<section class="sec" id="fitness-form">' in html,  # slugged anchor
        '<section class="sec" id="volume-consistency">' in html,
        html.count("<figure>") == 2,  # both figures inlined
        "2 figures across" in html,  # the count in the lede
        "<svg" in html and "analytics/pmc.svg" not in html,  # embedded, not linked
    )
    assert checks == (True, True, True, True, True, True)


def test_render_catalog_lists_every_run_linking_to_its_page(tmp_path: Path) -> None:
    page = html_report.render_catalog([_row()], tmp_path)
    html = page.read_text(encoding="utf-8")
    checks = (
        page.name == "activities.html",
        "location.href='activities/7.html'" in html,  # row navigates to its page
        'id="acts"' in html and "sortActs(" in html,  # sortable table
        "2026-06-01" in html and "5:00/km" in html,  # the run's vitals
        '<span class="badge pr">PR</span>' in html,
    )
    assert checks == (True, True, True, True, True)


_NO_COACHING = Coaching(
    road=None,
    projection=None,
    checkpoints=None,
    speeds=(),
    history=(),
    pacing=None,
    then_and_now=None,
    weeks=(),
)


def test_render_plan_embeds_the_page_and_its_traces(tmp_path: Path) -> None:
    session = "60 min </script><script>alert(1)</script>"
    schedule = parse_schedule(
        f"| Jul 14 | Tue | Easy | 5:30–6:10/km | ≤150 | {session} |",
        Path("p.md"),
        date(2026, 7, 13),
    )
    page = build_page(schedule, [], date(2026, 7, 13), _NO_COACHING)

    path = html_report.render_plan(page, {ActivityId(7): [(0, 10.8, 140)]}, tmp_path)

    html = path.read_text(encoding="utf-8")
    embedded = html.split('id="data">')[1].split("</script>")[0]
    data = json.loads(embedded)
    (week,) = data["page"]["weeks"]
    assert (path.name, "<title>Training plan</title>" in html) == ("plan.html", True)
    assert (
        data["page"]["through"],
        week["monday"],
        week["days"][1]["session"]["description"],
        data["traces"],
    ) == ("2026-07-13", "2026-07-13", session, {"7": [[0, 10.8, 140]]})


def test_render_plan_leaves_out_what_there_is_nothing_to_show_for(
    tmp_path: Path,
) -> None:
    schedule = parse_schedule(
        "| Jul 14 | Tue | Easy | 5:30–6:10/km | ≤150 | 60 min |",
        Path("p.md"),
        date(2026, 7, 13),
    )
    points = _build(_CHECKPOINT, _TRIAL, _RACE)
    coaching = Coaching(
        road=build_road(),
        projection=projected(LONGER_PLAN),
        checkpoints=points,
        speeds=(),
        history=(),
        pacing=None,
        then_and_now=ThenAndNow(chases=(), repeats=()),
        weeks=(),
    )
    no_test_left = replace(coaching, checkpoints=replace(points, stakes=None))
    nothing_before = replace(coaching, then_and_now=None)
    pages = [
        html_report.render_plan(
            build_page(schedule, [], date(2026, 7, 13), each), {}, tmp_path
        ).read_text(encoding="utf-8")
        for each in (_NO_COACHING, no_test_left, nothing_before, coaching)
    ]
    parts = (
        "Checkpoints to 41:00",
        "The line to 41:00",
        "What if you train more, or miss a week?",
        "If you run 10 km in",
        "<h3>Then and now</h3>",
        "<h3>The work behind each test</h3>",
    )
    assert [[part in page for part in parts] for page in pages] == [
        [False, False, False, False, False, False],
        [True, True, True, False, True, True],
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
    ]


def test_render_index_links_the_three_surfaces(tmp_path: Path) -> None:
    page = html_report.render_index(42, 300, tmp_path)
    html = page.read_text(encoding="utf-8")
    checks = (
        page.name == "index.html",
        'href="figures.html"' in html,
        'href="activities.html"' in html,
        'href="report.html"' in html,
        "42 analysis charts" in html,
        "300 runs" in html,
    )
    assert checks == (True, True, True, True, True, True)


def test_render_index_links_the_plan_when_there_is_one(tmp_path: Path) -> None:
    page = html_report.render_index(42, 300, tmp_path, "Road to 41:00")
    html = page.read_text(encoding="utf-8")
    assert ('href="plan.html"' in html, "Road to 41:00 &rarr;" in html) == (True, True)


def test_render_activity_pages_clears_stale_orphans(tmp_path: Path) -> None:
    activities = tmp_path / "activities"
    activities.mkdir()
    (activities / "999.html").write_text("stale", encoding="utf-8")

    html_report.render_activity_pages([_detail()], tmp_path)

    # The folder matches the current run set: the orphan is gone, the run is written.
    assert not (activities / "999.html").exists()
    assert (activities / "7.html").exists()


def test_render_activity_pages_writes_a_page_with_chart_and_laps(
    tmp_path: Path,
) -> None:
    pages = html_report.render_activity_pages([_detail()], tmp_path)

    assert [p.name for p in pages] == ["7.html"]
    html = pages[0].read_text(encoding="utf-8")
    checks = (
        "<svg" in html,  # the inline chart rendered
        "Heart rate (bpm)" in html,
        'class="laps"' in html,  # the laps table
        "5.00 km" in html,  # a header chip
        "Z2 · Endurance" in html,  # the zone band
        "LT1 (aerobic)" in html,  # a lactate-threshold estimate
    )
    assert checks == (True, True, True, True, True, True)


def test_render_shows_kpi_delta_and_training_status(tmp_path: Path) -> None:
    model = ReportModel(
        title="Running analytics report",
        subtitle="270 runs",
        generated_at="2026-07-10 09:00",
        kpis=[
            Kpi(
                "Fitness (CTL)",
                "75",
                context="form -1 TSB",
                delta="▲ 10 in 4 wk",
                delta_dir="good",
            )
        ],
        sections=[],
        summary="162 runs covered 1254 km; rolling volume up 18% over 4 weeks.",
        provenance="HR model: max 193 bpm (configured), rest 43 bpm (athlete.toml).",
        coverage=[
            ("Streams", "190/236 with a usable trace"),
            ("Sources", "strava 236"),
        ],
        today=TodayPlan(
            action="GO",
            reason="recovered and absorbing load",
            session="Intervals — 6x800m @ 5k",
            race="10 km on 2026-12-06 (14 d): 42:56",
        ),
    )
    html = html_report.render(model, tmp_path).read_text(encoding="utf-8")
    assert (
        'class="k-delta good"' in html
        and "▲ 10 in 4 wk" in html
        and "Training status" in html
        and "rolling volume up" in html
        and 'class="provenance"' in html
        and "rest 43 bpm (athlete.toml)" in html
        and 'class="coverage"' in html
        and "190/236 with a usable trace" in html
        and "today t-go" in html
        and ">GO<" in html
        and "6x800m @ 5k" in html
    )
