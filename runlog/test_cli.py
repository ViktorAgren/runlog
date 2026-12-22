"""End-to-end CLI test exercising the offline commands over a temp data dir."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from runlog.cli import main
from runlog.db import store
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
            report_html=out_dir / "report.html", road_text="ROAD TO 41:00 — BEHIND"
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
