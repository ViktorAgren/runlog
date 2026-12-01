# runlog

`runlog` imports your runs from Strava and Apple Health into a local SQLite
database, computes training analytics over them, and generates training plans
with Claude. It runs offline; your data stays on your machine.

**Stored:** per-activity summaries, per-second streams (HR, GPS, elevation,
velocity), laps, running dynamics (power, stride length, vertical oscillation,
ground contact), and the health metrics Strava lacks (resting HR, HRV, VO2max,
SpO2, sleep, HR-recovery).

**Computed:** weekly volume, pace/HR trends, fitness–fatigue–form (CTL/ATL/TSB),
ACWR, intensity distribution, grade-adjusted pace, critical speed, daily
readiness, and anomaly flags against your rolling baseline.

---

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python ≥ 3.11. Run commands as `runlog <command>` (or `python3 -m runlog <command>`).

## Configuration

- **Data directory** — local state lives under `./data` (override with
  `RUNLOG_DATA_DIR`): `data/raw/` keeps every payload verbatim, `data/runlog.db`
  is the query layer, `data/reports/` and `data/plans/` hold output. `data/` and
  `.env` are git-ignored.
- **Secrets** — copy `.env.example` to `.env`:
  - `STRAVA_CLIENT_ID` / `STRAVA_CLIENT_SECRET` / `STRAVA_REFRESH_TOKEN` — Strava
    API (`strava auth` / `sync`); not needed for bulk import.
  - `ANTHROPIC_API_KEY` — `plan` and `plan-review` (unless `--dry-run`).
- **Athlete profile** (optional) — copy `athlete.toml.example` to
  `data/athlete.toml`. `hr_max` / `hr_rest` anchor the HR zones (overridable per
  run with `--hr-max`); `sex` / `height_cm` / `birth_date` feed the energy
  section (all three required, or it is omitted). The same keys also work as
  `RUNLOG_*` environment variables.

## Quick start

```bash
python3 -m runlog db init                                    # 1. create the DB
python3 -m runlog strava import-bulk ~/Downloads/export.zip  # 2. import Strava
python3 -m runlog apple import ~/Downloads/export.zip        # 2. import Apple
python3 -m runlog link                                       # 3. de-dupe across sources
python3 -m runlog status                                     # 4. verify
python3 -m runlog report                                     # 5. charts + HTML + analytics
python3 -m runlog plan --goal 5k --date 2026-09-01 \
        --days mon,wed,sat --dry-run                         # 6. training plan
python3 -m runlog plan-review --plan data/plans/plan-5k-2026-09-01.md \
        --start 2026-07-01 --dry-run                         # 7. follow up mid-block
```

Already set up? `runlog sync` refreshes all sources in order (Strava → Apple →
link); add `--report` to regenerate the report.

---

## CLI reference

Subcommands of `runlog`. Flags are optional unless marked **required**.

### `db init`

Create the SQLite schema (idempotent).

### `strava auth`

One-time OAuth to obtain a Strava refresh token for `.env`. Requires a Strava
subscription (API access included) and `STRAVA_CLIENT_ID` / `SECRET`.

### `strava sync`

Incrementally pull new activities (summaries, laps, streams) from the Strava API.

| Flag | Default | Description |
| --- | --- | --- |
| `--after DATE` | newest stored run | Only import activities after this ISO date |
| `--no-streams` | off | Summaries + laps only (skip per-point streams) |

### `strava import-bulk PATH`

Import a Strava "Download your data" archive — no API, no subscription. Request
it from *Settings → My Account → Download or Delete Your Account*.

| Argument | Description |
| --- | --- |
| `PATH` (**required**) | Strava export `.zip` |

### `apple import PATH`

Import an Apple Health export (workouts + GPX streams + interval laps, resting
HR / HRV / VO2max). On iPhone: *Health → profile → Export All Health Data*, then
AirDrop `export.zip`.

| Argument | Description |
| --- | --- |
| `PATH` (**required**) | Apple Health `export.zip` |

### `link`

Match the same run across Strava and Apple by start-time proximity, recording a
confidence-scored link. It never merges or deletes.

| Flag | Default | Description |
| --- | --- | --- |
| `--window SECONDS` | `180` | Max start-time gap to treat two activities as one run |

### `status`

Print per-table and per-source row counts.

### `sync`

Refresh all sources in order: Strava API (skipped without credentials) → Apple
import → link. Apple runs after Strava so per-second HR and running dynamics
(Apple-only) backfill onto Strava-logged runs.

| Flag | Default | Description |
| --- | --- | --- |
| `--apple PATH` | the archived export | Apple `.zip` to import (else re-imports the archived one) |
| `--report` | off | Also render the report afterwards |

### `report`

Compute analytics, render charts, and write `report.html` plus a terminal
summary. Training analysis is running-only (de-duplicated across sources);
separate sections cover the all-sport mix, passive recovery markers, lifestyle,
and load-vs-recovery response.

| Flag | Default | Description |
| --- | --- | --- |
| `--out DIR` | `data/reports` | Output directory for the PNGs and `report.html` |
| `--weeks N` | `6` | Recent weeks to list in the terminal summary |
| `--since DATE` | all history | Only analyze runs on/after this ISO date |
| `--min-distance KM` | `1.0` | Drop shorter runs (aborted starts) |
| `--hr-max BPM` | `athlete.toml`, else highest recorded | Max HR, for the HR zones |

### `today` / `last`

Daily cards over the same data (no API). `today` prints a morning card:
readiness and its drivers, yesterday's load (TRIMP percentile, TSB, ACWR),
today's planned session, a race forecast, and a go / easy / rest call. `last`
analyzes your most recent run — splits, HR-zone split, GAP, negative split — and
grades pace and HR against the planned bands, flagging records. Both take
`--plan PATH` (default: newest in `data/plans/`) and `--hr-max BPM`.

### `plan`

Generate a data-grounded training plan for a goal. Writes markdown to
`data/plans/`. Needs `ANTHROPIC_API_KEY` unless `--dry-run`.

| Flag | Default | Description |
| --- | --- | --- |
| `--goal G` (**required**) | — | Race distance, e.g. `3k`, `5k`, `10k`, `half` |
| `--date D` | — | Race date, `YYYY-MM-DD`. Omit for an ongoing block with no race |
| `--weeks N` | `8` | Block length when no `--date`, ending in a time-trial checkpoint |
| `--days DAYS` (**required**) | — | Training days, comma-separated, e.g. `mon,wed,sat` |
| `--target-time T` | — | Goal finish time, e.g. `12:00` |
| `--max-distance KM` | — | Cap on any single run |
| `--max-time MIN` | — | Cap on any single run's duration |
| `--hr-max BPM` | `athlete.toml`, else highest recorded | Max HR (anchors the Karvonen zones) |
| `--out PATH` | `data/plans/plan-<goal>-<date>.md` | Output markdown path |
| `--model NAME` | `claude-opus-4-8` | Claude model |
| `--dry-run` | off | Print the grounded prompt instead of calling the API |

### `plan-review`

Compare a plan you're partway through against every run since it started:
adherence, per-week adjustments, tips, and watch-outs. Tips only — it never
rewrites the plan.

| Flag | Default | Description |
| --- | --- | --- |
| `--plan PATH` (**required**) | — | The plan markdown to review against |
| `--start DATE` (**required**) | — | The date the block began, `YYYY-MM-DD` |
| `--hr-max BPM` | `athlete.toml`, else highest recorded | Max HR (anchors the HR zones) |
| `--out PATH` | `data/plans/review-<plan>-<today>.md` | Output markdown path |
| `--model NAME` | `claude-opus-4-8` | Claude model |
| `--dry-run` | off | Print the review prompt instead of calling the API |

### `serve`

Read-only JSON API over the analysis layer, for an interactive UI the static
report can't provide. Needs the `web` extra:

```bash
pip install -e '.[web]'
python3 -m runlog serve            # http://127.0.0.1:8000  (--host / --port)
```

Endpoints: `/api/activities`, `/api/activities/{id}`, `/api/weekly-volume`,
`/api/pmc`, `/api/readiness`; interactive docs at `/docs`. Reads only.

| Flag | Default | Description |
| --- | --- | --- |
| `--host HOST` | `127.0.0.1` | Bind address |
| `--port PORT` | `8000` | Bind port |

---

## How it works

### Importing

- **Strava API** (`strava sync`) — most detail, needs a Strava subscription
  (Standard-tier API access is included as of 30 June 2026). Without one,
  `strava import-bulk` captures the same activities from the account data
  download.
- **Apple Health** (`apple import`) — adds what Strava lacks (resting HR, HRV,
  VO2max, step cadence, interval segments) and covers Apple-Watch-only runs.
- **Idempotent ingest** keyed on `source` + `source_id`: re-running overwrites
  rather than duplicates. Raw payloads are archived under `data/raw/`, so the DB
  can always be rebuilt.

### Analyzing (`report`)

Writes a terminal summary and a single-file `report.html` (KPI cards + figures
embedded as base64), plus ~40 charts in four folders:

- **`training/`** — volume (weekly / monthly / cumulative), distance histogram,
  heatmap, pace and grade-adjusted pace, fastest-by-distance, race predictions,
  HR trends / zones / histogram, training load, cadence, elevation, running-form
  dynamics (power, stride, oscillation, ground contact, economy), and weekly
  hours by sport.
- **`recovery/`** — off-workout markers: VO2max, resting HR, HRV, sleep,
  HR-recovery, body mass, walking HR, respiratory rate.
- **`lifestyle/`** — passive patterns: steps, exercise minutes, active energy,
  physical effort, and a weekday rhythm profile.
- **`analytics/`** — derived models: Performance Management Chart (CTL / ATL /
  TSB from Banister TRIMP), ACWR (0.8–1.3 band), efficiency-factor trend,
  aerobic decoupling, best-effort progression (1k / 5k / 10k), critical speed
  (CS / D′), intensity distribution, anomaly timeline, and daily readiness.

Per-second streams drive the stream metrics: grade-adjusted pace (Minetti cost
model), per-run HR-zone splits, stream-integrated TRIMP, and cardiac drift.

**Energy** splits each day into resting and active kcal. BMR is estimated with
Mifflin-St Jeor from your body-mass series and demographics (a measured
`basal_energy` reading is preferred when present); Apple's active energy already
excludes resting, so `TDEE = BMR + active`. Per-run energy cost (kcal/km) is
reported for one calorie source at a time, since Strava and Apple estimate
calories with different models.

**Anomalies** flag days where resting HR, HRV, SpO2, sleep, or HR-recovery
deviate from their trailing ~42-day baseline (red-flag when ≥2 fire together),
plus runs whose efficiency drops below baseline.

**Data hygiene** — cross-source runs are de-duplicated (the Strava row kept,
Apple-only dynamics coalesced onto it); sub-`--min-distance` runs dropped;
implausible paces and out-of-range readings filtered; corrupted streams flagged
at ingest; intraday metrics shown as daily means; cumulative daily metrics
(steps, energy, flights) taken from the single largest-recording device rather
than summed across iPhone and Watch; off-workout data kept out of training
totals.

### Planning (`plan`)

Builds an athlete profile from your data (90-day volume/pace, all-time best
1k/5k/10k, current CTL/ATL/TSB and ACWR, VO2max/resting HR) and computes
training zones in code — VDOT paces (Daniels) from your best 5k, Karvonen HR
bands from `--hr-max` + resting HR. Claude then assigns each session a zone and
copies its pace/HR/RPE, tags venue, and emits Apple Watch custom workouts for
interval/tempo sessions. It respects your available days and caps, tapers into
race day, and cross-checks VDOT against a critical-speed model so it leans on
measured evidence when you run faster than the table implies.

`--dry-run` prints the grounded prompt instead of calling the API — paste it
into Claude Code or claude.ai (covered by a Pro/Max subscription; the Console
API is billed separately).

### Following up (`plan-review`)

Builds a progress report from your DB — per-week volume vs. plan, a per-workout
log (date, kind, distance, pace, HR, zone split, GAP, cadence, drift)
reconstructed from the streams, per-rep detail for structured sessions, an
advanced-fitness block, fitness trajectory, ACWR, and readiness flags — then
asks Claude to compare each performed session to the planned one and advise. The
plan markdown is passed verbatim, so it works with any generated plan.

---

## Data model (SQLite)

| Table | Contents |
|-------|----------|
| `activities` | one row per run/workout per source (summary + Strava extras + Apple running dynamics) |
| `laps` | splits / interval repeats / workout phases (warm-up, work, cool-down) |
| `stream_points` | tidy per-point time series (HR, GPS, altitude, velocity) |
| `health_metrics` | non-workout Apple metrics (resting HR, HRV, VO2max, SpO2, sleep, …) |
| `activity_links` | matched Strava↔Apple activity pairs with a confidence score |
| `raw_files` | manifest of archived raw payloads |

## Development

```bash
pytest -q          # tests
black --check .    # formatting
ruff check .       # lint
mypy               # strict type check
```
