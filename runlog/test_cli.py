"""End-to-end CLI test exercising the offline commands over a temp data dir."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from runlog.cli import main
from runlog.coach.test_weekly import _threshold_record
from runlog.db import store
from runlog.domain import Activity, ActivityRecord, SourceId, StreamPoint
from runlog.ingest.test_apple_ingest import _build_export
from runlog.ingest.test_strava_ingest import _build_archive


def test_cli_pipeline_imports_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(data_dir))
    bulk_zip = tmp_path / "strava.zip"
    apple_zip = tmp_path / "apple.zip"
    _build_archive(bulk_zip)
    _build_export(apple_zip)

    exit_codes = [
        main(["db", "init"]),
        main(["strava", "import-bulk", str(bulk_zip)]),
        main(["apple", "import", str(apple_zip)]),
        main(["link"]),
        main(["status"]),
    ]

    conn = store.connect(data_dir / "runlog.db")
    assert (exit_codes, store.table_counts(conn)) == (
        [0, 0, 0, 0, 0],
        {
            "activities": 3,
            "laps": 2,
            "stream_points": 4,
            "health_metrics": 3,
            "activity_links": 0,
            "runna_links": 0,
            "raw_files": 2,
            "activities:strava": 2,
            "activities:apple_health": 1,
        },
    )


def _record_report(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replace the slow report build; returns the arguments it is called with."""
    captured: dict[str, object] = {}

    def fake_run(db_path: Path, out_dir: Path, **kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            report_html=out_dir / "report.html",
            plan_html=out_dir / "plan.html" if kwargs["schedule"] else None,
            road_text="ROAD TO 41:00 — BEHIND",
        )

    monkeypatch.setattr("runlog.analyze.report.run", fake_run)
    return captured


def _no_strava_creds() -> None:
    raise RuntimeError("no credentials")


def test_cli_sync_imports_apple_and_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(data_dir))
    # Force the Strava-skip path so the test needs no credentials or network.
    monkeypatch.setattr("runlog.cli.load_strava_credentials", _no_strava_creds)
    bulk_zip = tmp_path / "strava.zip"
    apple_zip = tmp_path / "apple.zip"
    _build_archive(bulk_zip)
    _build_export(apple_zip)

    main(["db", "init"])
    main(["strava", "import-bulk", str(bulk_zip)])
    code = main(["sync", "--apple", str(apple_zip)])

    out = capsys.readouterr().out
    conn = store.connect(data_dir / "runlog.db")
    counts = store.table_counts(conn)
    assert (code, "no credentials configured" in out) == (0, True)
    # Apple import ran after Strava (2 strava + 1 apple), then link executed.
    assert (counts["activities:strava"], counts["activities:apple_health"]) == (2, 1)


def test_cli_sync_report_passes_athlete_hr_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(data_dir))
    monkeypatch.setattr("runlog.cli.load_strava_credentials", _no_strava_creds)
    (data_dir / "athlete.toml").write_text(
        'hr_max = 193\nhr_rest = 43\nsex = "male"\n'
        "height_cm = 178\nbirth_date = 1999-06-07\n"
    )
    captured = _record_report(monkeypatch)

    assert main(["db", "init"]) == 0
    code = main(["sync", "--report"])

    assert code == 0
    assert (
        captured["hr_max"],
        captured["hr_rest"],
        captured["sex"],
        captured["athlete"] is not None,
    ) == (193.0, 43.0, "male", True)


def test_cli_requires_a_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main([])


def test_cli_plan_ongoing_and_dated_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert main(["db", "init"]) == 0
    capsys.readouterr()

    # No --date -> ongoing 8-week block; the prompt shows a HORIZON, not a race.
    assert main(["plan", "--goal", "10k", "--days", "mon,tue,wed", "--dry-run"]) == 0
    ongoing = capsys.readouterr().out
    assert "HORIZON: rolling 8-week block" in ongoing and "RACE DATE:" not in ongoing

    # A --date still drives the dated race path.
    assert (
        main(
            [
                "plan",
                "--goal",
                "3k",
                "--date",
                "2026-12-01",
                "--days",
                "mon,wed",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "RACE DATE: 2026-12-01" in capsys.readouterr().out


def test_cli_weekly_imports_reviews_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    plans, folder = data_dir / "plans", tmp_path / "Downloads"
    plans.mkdir(parents=True)
    folder.mkdir()
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(data_dir))
    (data_dir / "athlete.toml").write_text("analysis_since = 2026-04-15\n")
    (plans / "plan.md").write_text(
        "# Plan 2026-06-01\n"
        "| Jun 2 | Tue | Easy | 3:55–4:05/km | ≤155 | 20 min |\n"
        "| Jun 3 | Wed | Easy | 3:55–4:05/km | ≤155 | 30 min |\n"
    )
    _build_archive(folder / "export_1.zip")
    _build_export(folder / "export.zip")
    captured = _record_report(monkeypatch)

    code = main(["weekly", "--downloads", str(folder)])

    out = capsys.readouterr().out
    conn = store.connect(data_dir / "runlog.db")
    counts = store.table_counts(conn)
    assert (
        code,
        counts["activities:strava"],
        counts["activities:apple_health"],
        captured["since"],
    ) == (0, 2, 1, date(2026, 4, 15))
    assert "Strava: importing export_1.zip, saved " in out
    assert "Apple: importing export.zip, saved " in out
    assert "Tue 2 Jun   Easy · DONE · 5.0 km · 20:00 (plan 20:00)" in out
    assert "Wed 3 Jun   Easy · TO DO · 30 min" in out
    assert out.endswith(
        "\nROAD TO 41:00 — BEHIND\n\n"
        f"Report: {data_dir / 'reports' / 'report.html'}\n"
        f"Plan: {data_dir / 'reports' / 'plan.html'}\n"
    )


def test_cli_weekly_without_exports_or_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    _record_report(monkeypatch)

    code = main(["weekly", "--downloads", str(tmp_path)])

    assert code == 0
    assert capsys.readouterr().out.splitlines()[:4] == [
        f"Strava: no export in {tmp_path}, using what is already imported.",
        f"Apple: no export in {tmp_path}, using what is already imported.",
        "",
        "No plan in data/plans to review the week against.",
    ]


def _store_time_trial(db_path: Path, day: date) -> None:
    """An even 5 km in 20:50."""
    store.store_record(
        store.connect(db_path),
        ActivityRecord(
            activity=Activity(
                source="strava",
                source_id=SourceId(day.isoformat()),
                sport_type="Run",
                start_time_utc=datetime.combine(day, time(9), UTC),
                distance_m=5000.0,
                moving_s=1250,
            ),
            stream=tuple(
                StreamPoint(offset_s=t, distance_m=4.0 * t) for t in range(1251)
            ),
        ),
    )


def test_cli_paces_changes_the_plan_only_when_told_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    today = date.today()
    began, trial, threshold, race = (today + timedelta(days=n) for n in (-9, -2, 3, 30))
    path = tmp_path / "data" / "plans" / "plan.md"
    path.parent.mkdir(parents=True)
    plan = (
        f"# Plan {began}\n\n"
        f"| {began:%b %-d} | Mon | Easy | 5:30–6:10/km | ≤150 | 40 min |\n"
        f"| {trial:%b %-d} | Sat | 5k TIME TRIAL | by feel | max | 5 km · ~45 min |\n"
        f"| {threshold:%b %-d} | Tue | Threshold | 4:40–4:50/km | ≤175 | 3×[8 min] |\n"
        f"| {race:%b %-d} | Sun | 10k RACE | 4:06/km | max | go |\n"
    )
    path.write_text(plan)
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert main(["db", "init"]) == 0
    _store_time_trial(tmp_path / "data" / "runlog.db", began - timedelta(days=1))
    capsys.readouterr()

    before_code = main(["paces"])
    before = capsys.readouterr().out
    _store_time_trial(tmp_path / "data" / "runlog.db", trial)
    shown_code = main(["paces"])
    shown = capsys.readouterr().out
    untouched = path.read_text()
    applied_code = main(["paces", "--apply"])
    applied = capsys.readouterr().out
    again_code = main(["paces", "--apply"])
    again = capsys.readouterr().out

    (backup,) = path.parent.glob("*.bak")
    assert (before_code, shown_code, applied_code, again_code) == (0, 0, 0, 0)
    assert before.startswith("No race or time trial since the plan began on ")
    assert shown.splitlines()[-1] == (
        f"Put them in the plan from {threshold:%a %-d %b} with: runlog paces --apply"
    )
    assert (untouched, backup.read_text()) == (plan, plan)
    assert applied.splitlines()[-1] == (
        f"Updated {path}. The version before is {backup.name}."
    )
    assert "| Threshold | 4:26–4:39/km | ≤175 |" in path.read_text()
    assert again.splitlines()[-1] == "Nothing to change in the plan."


def test_cli_paces_counts_a_moved_session_that_went_past_its_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first, moved, last, trial, race = (
        date.today() + timedelta(days=n) for n in (-16, -12, -8, -2, 30)
    )
    path = tmp_path / "data" / "plans" / "plan.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        f"# Plan {first}\n\n"
        + "".join(
            f"| {day:%b %-d} | Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min] |\n"
            for day in (first, moved, last, date.today())
        )
        + f"| {trial:%b %-d} | Sat | 5k TIME TRIAL | by feel | max | 5 km · ~45 min |\n"
        f"| {race:%b %-d} | Sun | 10k RACE | 4:06/km | max | go |\n"
    )
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert main(["db", "init"]) == 0
    db_path = tmp_path / "data" / "runlog.db"
    for day in (first - timedelta(days=1), trial):
        _store_time_trial(db_path, day)
    # The first is too slow, and at 13.7 km/h the moved one is far past its range.
    for day, kmh in ((first, 12.0), (moved + timedelta(days=1), 13.7), (last, 12.5)):
        store.store_record(store.connect(db_path), _threshold_record(day, kmh))
    capsys.readouterr()

    assert main(["paces"]) == 0
    assert "Threshold: 4:40–4:50 → 4:26–4:39/km" in capsys.readouterr().out


def test_cli_paces_without_a_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert (main(["paces"]), capsys.readouterr().out) == (
        1,
        "No plan with dated sessions in data/plans.\n",
    )


def test_cli_today_and_last_on_empty_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert main(["db", "init"]) == 0
    capsys.readouterr()  # drop the db-init output

    today_code = main(["today"])
    today_out = capsys.readouterr().out
    last_code = main(["last"])
    last_out = capsys.readouterr().out

    # today always renders; last exits 1 with a message when there are no runs.
    assert (today_code, last_code) == (0, 1)
    assert today_out.startswith("TODAY —")
    assert "no active plan schedule" in today_out
    assert "No runs in the database yet." in last_out


def test_cli_today_gives_the_speed_the_last_session_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    today = date.today()
    ran = today - timedelta(days=7)
    path = tmp_path / "data" / "plans" / "plan.md"
    path.parent.mkdir(parents=True)
    asked = "Tue | Threshold | 4:40–4:50/km | 165–175 | 3×[8 min T · 90 s jog]"
    path.write_text(
        f"# Plan {ran}\n| {ran:%b %-d} | {asked} |\n| {today:%b %-d} | {asked} |\n"
    )
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert main(["db", "init"]) == 0
    store.store_record(
        store.connect(tmp_path / "data" / "runlog.db"), _threshold_record(ran)
    )
    capsys.readouterr()

    assert main(["today"]) == 0
    assert (
        f"\nBelt        12.7 km/h, up from 12.5. Every rep on {ran:%-d %b} was "
        "finished with heart rate at 170 or lower, so there's room.\n"
    ) in capsys.readouterr().out


def test_cli_limiters_on_empty_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RUNLOG_DATA_DIR", str(tmp_path / "data"))
    assert main(["db", "init"]) == 0
    capsys.readouterr()

    code = main(["limiters"])
    out = capsys.readouterr().out

    assert code == 0
    assert out.startswith("LIMITERS —")
    assert "confidence low" in out
