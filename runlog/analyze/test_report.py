"""Tests for the summary formatter and end-to-end report generation."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from runlog.analyze import analytics, metrics, report, summary
from runlog.db import store
from runlog.domain import (
    Activity,
    ActivityId,
    ActivityRecord,
    HealthMetric,
    Source,
    SourceId,
    StreamPoint,
)
from runlog.plan.schedule import parse_schedule


def _add_run(
    conn: sqlite3.Connection,
    when: datetime,
    *,
    source: Source = "strava",
    distance_m: float = 5000.0,
    hr_stream: list[float] | None = None,
) -> None:
    stream = tuple(
        StreamPoint(offset_s=i, hr=hr) for i, hr in enumerate(hr_stream or [])
    )
    # Moving time follows distance at 5:00/km so fixtures stay plausible and
    # never trip the ingest-time pace quarantine.
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source=source,
                source_id=SourceId(f"{source}:{when.isoformat()}"),
                sport_type="Run" if source == "strava" else "Running",
                start_time_utc=when,
                distance_m=distance_m,
                moving_s=int(distance_m / 1000 * 300),
                avg_pace_s_per_km=300.0,
                avg_hr=150.0,
            ),
            stream=stream,
        ),
    )


def _run(activity_id: int) -> metrics.Run:
    return metrics.Run(
        activity_id=ActivityId(activity_id),
        source="strava",
        start=datetime(2026, 6, 1, 7, tzinfo=UTC),
        distance_m=5000.0,
        moving_s=1500,
        avg_pace_s_per_km=300.0,
        avg_hr=150.0,
        max_hr=170.0,
    )


def test_continuous_runs_drops_structured_keeps_continuous_and_unlabeled() -> None:
    runs = [_run(i) for i in (1, 2, 3, 4, 5)]
    sessions = {1: "Easy", 2: "Intervals", 3: "Threshold", 4: "VO2max"}
    # Run 5 has no session label; an unclassified run defaults to continuous.
    kept = report._continuous_runs(runs, sessions)
    assert [int(r.activity_id) for r in kept] == [1, 3, 5]


def test_build_summary_text_includes_key_sections() -> None:
    text = summary.build_summary_text(
        summary=metrics.Summary(
            run_count=3,
            total_km=17.0,
            first_run=date(2026, 6, 1),
            last_run=date(2026, 6, 20),
            longest_km=12.0,
            this_week_km=5.0,
            this_month_km=17.0,
        ),
        weekly=[metrics.WeeklyVolume(date(2026, 6, 1), 5.0, 1, 5.0)],
        efforts=[
            analytics.EffortRecord("5k", 5000.0, 1450.0, date(2026, 6, 10)),
        ],
        latest_markers={"vo2max": (date(2026, 6, 1), 52.0), "resting_hr": None},
        streak=(2, 3),
    )
    assert "Total distance 17.0 km" in text
    assert "2 current / 3 longest" in text
    assert "Fastest pace by distance (continuous best)" in text
    assert "5k     4:50/km" in text  # 1450s / 5km = 290s/km
    assert "VO2max       52.0  (2026-06-01)" in text


def test_advanced_section_renders_cs_and_readiness() -> None:
    from runlog.analyze.cs import CsModel, CsPoint
    from runlog.analyze.readiness import ReadinessDay
    from runlog.analyze.stats import CorrTest

    model = CsModel(
        cs_mps=5.0, d_prime_m=200.0, r=1.0, points=[CsPoint(5000.0, 1160.0)]
    )
    latest = ReadinessDay(date(2026, 6, 20), 72.0, {})
    corr = CorrTest(r=0.3, ci_low=0.04, ci_high=0.52, p=0.024, n=52)
    text = summary.advanced_section(model, latest, corr)

    # CS 3k time = (3000 - 200) / 5 = 560 s = 9:20; r=0.3 -> ~9% of variance.
    assert "Critical speed 5.00 m/s  (D' 200 m, r=1.00)" in text
    assert "CS 3k   9:20" in text
    assert "CS 10k" not in text  # twice the longest effort the line was fitted on
    assert "Readiness      72/100  (2026-06-20, 40-60 normal)" in text
    assert (
        "r=+0.30 [+0.04, +0.52] p=.024, n=52 "
        "(explains ~9% of off-day variance)" in text
    )


def test_advanced_section_empty_without_models() -> None:
    assert summary.advanced_section(None, None, None) == ""


def test_energy_section_renders_bmr_and_tdee() -> None:
    from runlog.analyze.energy import EnergySummary
    from runlog.analyze.stats import TrendTest

    trend = TrendTest(
        slope_per_day=1.0,
        se_per_day=0.4,
        ci_low_per_day=0.2,
        ci_high_per_day=1.8,
        p=0.024,
        n=52,
    )
    text = summary.energy_section(
        EnergySummary(
            bmr=1716.0,
            active_30d=520.0,
            tdee_30d=2236.0,
            weight_latest=74.2,
            active_trend=None,
            tdee_trend=trend,
            weight_trend=None,
            tdee_contrast=None,
            method="mifflin",
        )
    )

    assert "Resting (BMR)  1,716 kcal/day (Mifflin-St Jeor estimate)" in text
    assert "Total (30d)    2,236 kcal/day" in text
    assert "Body mass      74.2 kg" in text
    assert "Total trend    +30 kcal/30d (p=.024, n=52)" in text


def test_energy_section_empty_without_estimate() -> None:
    assert summary.energy_section(None) == ""


def test_records_section_with_forecast() -> None:
    from runlog.analyze.records import RecordEvent

    events = [
        RecordEvent(date(2026, 5, 10), "1k", "all_time", 221.0, "1k 3:41"),
        RecordEvent(date(2026, 7, 9), "5k", "all_time", 1392.0, "5k 23:12"),
        RecordEvent(
            date(2025, 8, 31), "longest_run", "all_time", 17.0, "Longest run 17.0 km"
        ),
    ]
    text = summary.records_section(events, "3 km on 2026-08-30 (44 d): 12:41")

    assert "Records & racing" in text
    assert "1k            3:41  (2026-05-10)" in text
    assert "5k            23:12  (2026-07-09)" in text
    assert "Longest run   17.0 km  (2025-08-31)" in text
    assert "Race forecast  3 km on 2026-08-30 (44 d): 12:41" in text


def test_records_section_empty_without_events() -> None:
    assert summary.records_section([], "") == ""


def test_report_run_writes_charts_and_summary(tmp_path: Path) -> None:
    db_path = tmp_path / "runlog.db"
    conn = store.connect(db_path)
    store.init_db(conn)
    _add_run(conn, datetime(2026, 6, 1, 7, tzinfo=UTC), hr_stream=[140.0, 160.0])
    _add_run(conn, datetime(2026, 6, 8, 7, tzinfo=UTC), distance_m=12000.0)
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="apple_health",
                source_id=SourceId("apple:strength-1"),
                sport_type="TraditionalStrengthTraining",
                start_time_utc=datetime(2026, 6, 2, 17, tzinfo=UTC),
                moving_s=3600,
                avg_hr=110.0,
            )
        ),
    )
    store.insert_health_metrics(
        conn,
        [
            HealthMetric("vo2max", datetime(2026, 6, 1, tzinfo=UTC), 52.0),
            HealthMetric("walking_hr_avg", datetime(2026, 6, 1, tzinfo=UTC), 82.0),
            HealthMetric("respiratory_rate", datetime(2026, 6, 1, tzinfo=UTC), 14.5),
            HealthMetric("steps", datetime(2026, 6, 1, tzinfo=UTC), 9500.0),
            HealthMetric("steps", datetime(2026, 6, 2, tzinfo=UTC), 7000.0),
            # A rest day, so the training-vs-rest steps contrast has both sides.
            HealthMetric("steps", datetime(2026, 6, 3, tzinfo=UTC), 5000.0),
            HealthMetric("physical_effort", datetime(2026, 6, 1, tzinfo=UTC), 3.2),
            HealthMetric("walking_speed", datetime(2026, 6, 1, tzinfo=UTC), 1.4),
            HealthMetric("flights_climbed", datetime(2026, 6, 1, tzinfo=UTC), 12.0),
        ],
    )
    conn.close()

    result = report.run(db_path, tmp_path / "out")

    names = {p.name for p in result.charts}
    assert {
        "weekly_volume.svg",
        "vo2max.svg",
        "hr_histogram.svg",
        "walking_hr_avg.svg",
        "respiratory_rate.svg",
    } <= names
    assert all(p.exists() for p in result.charts)
    assert "Running summary" in result.summary_text
    assert "Walking HR" in result.summary_text
    assert "Resp rate" in result.summary_text
    # All-sport mix appears, and the strength session must NOT leak into the
    # running totals (5 km + 12 km runs only).
    assert "sport_hours.svg" in names
    assert "Training mix (all sports)" in result.summary_text
    assert "Strength" in result.summary_text
    assert "Total distance 17.0 km" in result.summary_text
    # Lifestyle: steps chart lands in its own folder + summary block appears.
    assert any(
        p.name == "steps.svg" and p.parent.name == "lifestyle" for p in result.charts
    )
    assert "Lifestyle (passive daily patterns)" in result.summary_text
    # Full-coverage series chart into lifestyle/ as well.
    assert {
        "physical_effort.svg",
        "walking_speed.svg",
        "flights_climbed.svg",
    } <= names
    # Uncharted markers still produce no figure.
    assert "spo2.svg" not in names and "walking_asymmetry.svg" not in names
    # The what-matters panel appears once anything is scored.
    assert "What matters (FDR-corrected)" in result.summary_text
    # Without athlete demographics the energy section is absent, but says so
    # rather than vanishing silently.
    assert "Energy expenditure not estimated" in result.summary_text
    # The limiter diagnosis appears in the terminal summary and as an HTML KPI.
    assert "Performance limiters" in result.summary_text
    assert result.report_html is not None
    assert "Primary limiter" in result.report_html.read_text()
    assert result.plan_html is None  # there is no plan to lay out
    # The dedicated browsable pages are emitted beside the report.
    assert result.index_html is not None and result.index_html.exists()
    assert (
        result.gallery_html is not None and result.gallery_html.name == "figures.html"
    )
    assert (
        result.catalog_html is not None
        and result.catalog_html.name == "activities.html"
    )
    assert "<figure>" in result.gallery_html.read_text()
    assert "location.href='activities/" in result.catalog_html.read_text()
    # Every run gets a detail page the catalog links to.
    assert list((tmp_path / "out" / "activities").glob("*.html"))


def _add_continuous_run(conn: sqlite3.Connection, when: datetime) -> None:
    # A cumulative-distance stream spanning >2 km yields at least two km splits,
    # so pacing stats exist; no per-point HR, so the session reads as a plain
    # continuous "Run" (not a structured interval session).
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=float(i) * 3.0) for i in range(700)
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(f"strava:{when.isoformat()}"),
                sport_type="Run",
                start_time_utc=when,
                distance_m=2097.0,
                moving_s=700,
                avg_pace_s_per_km=334.0,
                avg_hr=140.0,
            ),
            stream=stream,
        ),
    )


def test_report_run_emits_pacing_trends_for_continuous_runs(tmp_path: Path) -> None:
    db_path = tmp_path / "runlog.db"
    conn = store.connect(db_path)
    store.init_db(conn)
    for week in range(3):
        _add_continuous_run(conn, datetime(2026, 6, 1 + week * 7, 7, tzinfo=UTC))
    conn.close()

    result = report.run(db_path, tmp_path / "out")

    pacing = {
        (p.parent.name, p.name)
        for p in result.charts
        if p.name in {"negative_split.svg", "pace_evenness.svg"}
    }
    assert pacing == {
        ("training", "negative_split.svg"),
        ("training", "pace_evenness.svg"),
    }
    assert all(p.exists() for p in result.charts)


def test_report_run_opens_on_the_road_to_the_plans_race(tmp_path: Path) -> None:
    db_path = tmp_path / "runlog.db"
    conn = store.connect(db_path)
    store.init_db(conn)
    for day, metres, seconds in ((1, 5000.0, 1250), (20, 10000.0, 2600)):
        store.store_record(
            conn,
            ActivityRecord(
                activity=Activity(
                    source="strava",
                    source_id=SourceId(f"test-{day}"),
                    sport_type="Run",
                    start_time_utc=datetime(2026, 6, day, 7, tzinfo=UTC),
                    distance_m=metres,
                    moving_s=seconds,
                    avg_pace_s_per_km=seconds / metres * 1000,
                ),
                stream=tuple(
                    StreamPoint(offset_s=t, distance_m=metres * t / seconds)
                    for t in range(seconds + 1)
                ),
            ),
        )
    conn.close()
    plan = parse_schedule(
        "# Plan 2026-06-08\n"
        "| Jun 8 | Mon | Easy | 6:00-6:30/km | ≤150 | 40 min |\n"
        "| Aug 2 | Sun | 10k RACE | 4:06/km | max | go |\n",
        Path("plan.md"),
        date(2026, 6, 8),
    )

    result = report.run(db_path, tmp_path / "out", schedule=plan)

    assert result.report_html is not None and result.gallery_html is not None
    assert result.plan_html is not None and result.index_html is not None
    html = result.report_html.read_text()
    assert (
        result.road_text.splitlines()[0],
        "road_to_goal.svg" in {path.name for path in result.charts},
        '<button class="tab active" data-tab="road"' in html,
        "Tests against the line to the goal" in result.gallery_html.read_text(),
    ) == ("ROAD TO 41:00 — BEHIND", True, True, True)
    assert (
        result.plan_html.name,
        "<title>Road to 41:00</title>" in result.plan_html.read_text(),
        '<a class="tab" href="plan.html">Plan</a>' in html,
        "Road to 41:00 &rarr;" in result.index_html.read_text(),
    ) == ("plan.html", True, True, True)


def test_report_run_holds_the_next_test_against_the_last_one(tmp_path: Path) -> None:
    today = datetime.now().date()
    ran, began = today - timedelta(days=10), today - timedelta(days=7)
    db_path = tmp_path / "runlog.db"
    conn = store.connect(db_path)
    store.init_db(conn)
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("test"),
                sport_type="Run",
                start_time_utc=datetime(ran.year, ran.month, ran.day, 7, tzinfo=UTC),
                distance_m=5000.0,
                moving_s=1250,
                avg_pace_s_per_km=250.0,
            ),
            stream=tuple(
                StreamPoint(offset_s=t, distance_m=4.0 * t, hr=170.0)
                for t in range(1251)
            ),
        ),
    )
    conn.close()
    checkpoint, race = today + timedelta(days=10), today + timedelta(days=40)
    plan = parse_schedule(
        f"# Plan {began}\n"
        "| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · set 12.6 | 165–175 |\n"
        "| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · set 14.1 | 175–185 |\n"
        f"| {began:%b %-d} | {began:%a} | Easy | 6:00-6:30/km | ≤150 | 40 min |\n"
        f"| {checkpoint:%b %-d} | {checkpoint:%a} | 10k CHECKPOINT | by feel | max | "
        "WU 15 min → 10 km |\n"
        f"| {race - timedelta(days=5):%b %-d} | {race - timedelta(days=5):%a} | "
        "Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog] |\n"
        f"| {race:%b %-d} | {race:%a} | 10k RACE | 4:06/km | max | go |\n",
        Path("plan.md"),
        began,
    )

    result = report.run(db_path, tmp_path / "out", schedule=plan, hr_max=190.0)

    assert result.plan_html is not None and result.report_html is not None
    embedded = result.plan_html.read_text().split('id="data">')[1]
    page = json.loads(embedded.split("</script>")[0])["page"]
    heart_rate = page["ladder"]["decision"]["heart_rate"]
    days = [day["session"] for week in page["weeks"] for day in week["days"] if day]
    assert (
        [day["reach_kmh"] for day in days if day["kind"] == "Threshold"],
        heart_rate["checks"]["faster_below"],
        heart_rate["hr_max"],
        heart_rate["earlier"]["what"],
        len(heart_rate["earlier"]["hr"]),
        "worth 5k 20:50 · 10k 43:12" in result.report_html.read_text(),
    ) == ([13.9], 177, 190, "5 km in 20:50", 50, True)


def test_report_run_shows_what_was_run_on_the_plans_page(tmp_path: Path) -> None:
    db_path = tmp_path / "runlog.db"
    conn = store.connect(db_path)
    store.init_db(conn)
    _add_continuous_run(conn, datetime(2026, 6, 9, 7, tzinfo=UTC))
    conn.close()
    plan = parse_schedule(
        "# Plan 2026-06-08\n"
        "| Jun 9 | Tue | Easy | 5:30-6:10/km | ≤150 | 12 min |\n"
        "| Jun 10 | Wed | Easy | 5:30-6:10/km | ≤150 | 12 min |\n",
        Path("plan.md"),
        date(2026, 6, 8),
    )

    result = report.run(db_path, tmp_path / "out", schedule=plan)

    assert result.plan_html is not None
    embedded = result.plan_html.read_text().split('id="data">')[1]
    data = json.loads(embedded.split("</script>")[0])
    _monday, tuesday, wednesday, *_rest = data["page"]["weeks"][0]["days"]
    assert (
        data["page"]["title"],
        (tuesday["status"], wednesday["status"], wednesday["run"]),
        [len(trace) for trace in data["traces"].values()],
    ) == ("Training plan", ("DONE", "OPEN", None), [70])


def test_ensemble_race_predictions_empty_without_efforts() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    assert report._ensemble_race_predictions(conn, []) == []


def test_ensemble_race_predictions_are_monotonic_in_distance() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    stream = tuple(
        StreamPoint(offset_s=i, distance_m=4.0 * i, velocity_mps=4.0)
        for i in range(1301)  # ~5.2 km at 4 m/s, so a 5k best effort exists
    )
    store.store_record(
        conn,
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId("fast"),
                sport_type="Run",
                start_time_utc=datetime(2026, 6, 1, 7, tzinfo=UTC),
                distance_m=5200.0,
                moving_s=1300,
                avg_pace_s_per_km=250.0,
            ),
            stream=stream,
        ),
    )
    runs = metrics.canonical_run_activities(conn)
    preds = {p.label: p.seconds for p in report._ensemble_race_predictions(conn, runs)}
    assert preds["5k"] < preds["10k"] < preds["Half"]


def test_vdot_race_context_prints_times_worth_the_headline_vdot() -> None:
    # Daniels' printed tables have 19:57 and 41:21 for VDOT 50.
    assert report._vdot_race_context(50.0) == "worth 5k 19:56 · 10k 41:20"


def test_today_plan_surfaces_guidance_without_a_plan() -> None:
    conn = store.connect(":memory:")  # type: ignore[arg-type]
    store.init_db(conn)
    plan = report._today_plan(
        conn, None, date(2026, 6, 1), hr_max=193.0, hr_rest=43.0, sex="male"
    )
    assert plan.action == "EASY" and plan.session == "" and plan.race == ""


def test_signed_has_no_negative_zero() -> None:
    assert [report._signed(v) for v in (-0.0004, 0.0, 0.005, -0.012)] == [
        "+0.000",
        "+0.000",
        "+0.005",
        "-0.012",
    ]


def test_efficiency_tone_is_neutral_unless_significant() -> None:
    from runlog.analyze.stats import TrendTest

    def _test(p: float) -> TrendTest:
        return TrendTest(
            slope_per_day=0.0002,
            se_per_day=0.0001,
            ci_low_per_day=-0.00001,
            ci_high_per_day=0.0004,
            p=p,
            n=160,
        )

    cases = [
        report._efficiency_tone(0.006, _test(0.057)),
        report._efficiency_tone(0.006, _test(0.01)),
        report._efficiency_tone(-0.006, _test(0.01)),
        report._efficiency_tone(0.006, None),
    ]
    assert cases == ["neutral", "good", "warn", "neutral"]


def test_drop_gap_days_removes_watch_off_floors() -> None:
    # Steps far below the median are watch-off gaps, not quiet days: the near-zero
    # floor days drop while the legitimate days stay.
    daily = [
        (date(2026, 5, 1), 12000.0),
        (date(2026, 5, 2), 11000.0),
        (date(2026, 5, 3), 50.0),
        (date(2026, 5, 4), 13000.0),
        (date(2026, 5, 5), 100.0),
    ]
    assert report._drop_gap_days(daily) == [
        (date(2026, 5, 1), 12000.0),
        (date(2026, 5, 2), 11000.0),
        (date(2026, 5, 4), 13000.0),
    ]
