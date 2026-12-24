"""Read queries over the runlog database, kept out of the analysis layer.

Pure data access: each function takes a connection and returns primitives, so
the analytics modules can stay free of embedded SQL.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import TYPE_CHECKING

from runlog.db import quality
from runlog.domain import ActivityId

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence


def in_placeholders(count: int) -> str:
    """A ``?,?,...`` list of ``count`` placeholders for a SQL ``IN`` clause."""
    return ",".join("?" for _ in range(count))


def linked_twin_ids(conn: sqlite3.Connection, activity_id: ActivityId) -> list[int]:
    """Activity ids linked to this one as the same physical run (both directions)."""
    lookups = (
        ("activity_links", "strava_activity_id", "apple_activity_id"),
        ("activity_links", "apple_activity_id", "strava_activity_id"),
        ("runna_links", "runna_activity_id", "twin_activity_id"),
        ("runna_links", "twin_activity_id", "runna_activity_id"),
    )
    twins: list[int] = []
    for table, key, other in lookups:
        twins += [
            int(row[0])
            for row in conn.execute(
                f"SELECT {other} FROM {table} WHERE {key} = ?", (int(activity_id),)
            )
        ]
    return twins


def _has_stream(conn: sqlite3.Connection, candidate: int) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM stream_points WHERE activity_id = ? LIMIT 1", (candidate,)
        ).fetchone()
        is not None
    )


def _has_laps(conn: sqlite3.Connection, candidate: int) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM laps WHERE activity_id = ? LIMIT 1", (candidate,)
        ).fetchone()
        is not None
    )


def _is_sound(conn: sqlite3.Connection, candidate: int) -> bool:
    row = conn.execute(
        "SELECT quality_flags FROM activities WHERE id = ?", (candidate,)
    ).fetchone()
    return row is not None and not quality.is_quarantined(row["quality_flags"])


def _cluster_order(conn: sqlite3.Connection, activity_id: ActivityId) -> list[int]:
    """Cluster members nearest-first (BFS over links from ``activity_id``).

    Twins link as a star through the Apple row (Strava-Apple and Runna-Apple are
    separate edges), so a Runna canonical reaches its Strava twin only two hops
    away; the walk covers the whole connected cluster, not just direct neighbours.
    """
    seen: set[int] = set()
    order: list[int] = []
    frontier = [int(activity_id)]
    while frontier:
        nxt: list[int] = []
        for node in frontier:
            if node in seen:
                continue
            seen.add(node)
            order.append(node)
            nxt.extend(linked_twin_ids(conn, ActivityId(node)))
        frontier = nxt
    return order


def stream_bearing_id(conn: sqlite3.Connection, activity_id: ActivityId) -> ActivityId:
    """The id, or a linked twin's, that carries the stream and its laps.

    A canonical row often lacks the per-second trace a dropped twin recorded; fall
    back to a twin that has one. When one twin holds the stream and another the lap
    structure (e.g. an Apple long run with the trace but no laps, and its Strava
    FIT twin with both), prefer the twin carrying both so the detail view's trace
    and interval overlay come from one recording. A corrupted twin never lends its
    stream. Returns a single id per physical run (the canonical row is already
    deduped), so no stream is counted twice.
    """
    order = [
        candidate
        for candidate in _cluster_order(conn, activity_id)
        if _is_sound(conn, candidate)
    ]
    for candidate in order:
        if _has_stream(conn, candidate) and _has_laps(conn, candidate):
            return ActivityId(candidate)
    for candidate in order:
        if _has_stream(conn, candidate):
            return ActivityId(candidate)
    return activity_id


def hr_samples(conn: sqlite3.Connection, run_ids: Sequence[ActivityId]) -> list[float]:
    """All per-point heart-rate samples for the given runs (for a histogram)."""
    if not run_ids:
        return []
    placeholders = in_placeholders(len(run_ids))
    return [
        float(row["hr"])
        for row in conn.execute(
            f"""
            SELECT hr FROM stream_points
            WHERE hr BETWEEN ? AND ? AND activity_id IN ({placeholders})
            """,
            (quality.MIN_RUN_HR, quality.MAX_RUN_HR, *(int(i) for i in run_ids)),
        )
    ]


def health_data_through(conn: sqlite3.Connection) -> date | None:
    """The last day known to be complete from health data, run or no run.

    The day of the latest reading is left out: the export may have been made before
    that day's run.
    """
    last = conn.execute("SELECT MAX(start_time_utc) FROM health_metrics").fetchone()[0]
    return date.fromisoformat(last[:10]) - timedelta(days=1) if last else None


# --- Derived analytics store (latest-wins) ----------------------------------


def replace_series(
    conn: sqlite3.Connection,
    name: str,
    lane: str,
    unit: str,
    rows: Sequence[tuple[str, float]],
    computed_at: str,
) -> None:
    """Replace a named series with ``rows`` of ``(iso_day, value)`` (latest-wins)."""
    conn.execute("DELETE FROM derived_series WHERE name = ?", (name,))
    conn.executemany(
        "INSERT INTO derived_series "
        "(name, seq, lane, unit, day, value, computed_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (name, seq, lane, unit, day, value, computed_at)
            for seq, (day, value) in enumerate(rows)
        ],
    )


def upsert_scalar(
    conn: sqlite3.Connection, name: str, value: float, unit: str, computed_at: str
) -> None:
    """Insert or replace a single named derived scalar."""
    conn.execute(
        "INSERT OR REPLACE INTO derived_scalars (name, value, unit, computed_at) "
        "VALUES (?, ?, ?, ?)",
        (name, value, unit, computed_at),
    )


def read_series(
    conn: sqlite3.Connection, name: str
) -> tuple[str, str, list[tuple[str, float]]] | None:
    """A stored series as ``(lane, unit, [(iso_day, value)])``, or None if absent."""
    rows = conn.execute(
        "SELECT lane, unit, day, value FROM derived_series WHERE name = ? ORDER BY seq",
        (name,),
    ).fetchall()
    if not rows:
        return None
    return (
        str(rows[0]["lane"]),
        str(rows[0]["unit"]),
        [(str(row["day"]), float(row["value"])) for row in rows],
    )


def all_series_rows(
    conn: sqlite3.Connection,
) -> list[tuple[str, str, str, str, float]]:
    """Every stored series row as ``(name, lane, unit, iso_day, value)``."""
    return [
        (
            str(row["name"]),
            str(row["lane"]),
            str(row["unit"]),
            str(row["day"]),
            float(row["value"]),
        )
        for row in conn.execute(
            "SELECT name, lane, unit, day, value FROM derived_series "
            "ORDER BY name, seq"
        )
    ]


def all_scalars(conn: sqlite3.Connection) -> list[tuple[str, float, str]]:
    """Every stored scalar as ``(name, value, unit)``."""
    return [
        (str(row["name"]), float(row["value"]), str(row["unit"]))
        for row in conn.execute(
            "SELECT name, value, unit FROM derived_scalars ORDER BY name"
        )
    ]
