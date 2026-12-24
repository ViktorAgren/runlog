"""Cross-source de-duplication of the same physical run.

The same run can land in Strava, Apple Health and Runna. This clusters a run's
rows across all three (union-find over the link tables) and picks one canonical
row per cluster, so run-level analytics never double-count. Pure graph logic and
data access returning primitives; ``metrics.canonical_run_activities`` builds the
typed rows from the result.
"""

from __future__ import annotations

import functools
import logging
from collections import defaultdict
from typing import TYPE_CHECKING

from runlog.db import quality, queries

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from datetime import datetime

logger = logging.getLogger(__name__)

# Preferred canonical source for an outdoor cluster: Strava (GPS) over Apple over
# Runna. Indoor clusters override this to prefer Runna's manual treadmill distance.
_SOURCE_PRIORITY: dict[str, int] = {"strava": 0, "apple_health": 1, "runna": 2}

# Fields a canonical row takes from its dropped twins when it lacks them. Running
# dynamics exist only on the Apple side; cadence is often on one twin only (a
# Runna treadmill run carries none while its Apple twin counted the steps).
_TWIN_FIELDS = (
    "avg_power_w",
    "avg_stride_length_m",
    "avg_vertical_oscillation_cm",
    "avg_ground_contact_ms",
    "avg_cadence",
)


def coalesce(row: sqlite3.Row, twin: dict[str, float], field: str) -> float | None:
    """Row's own value for ``field``, else the one inherited from its twins."""
    value: float | None = row[field]
    return value if value is not None else twin.get(field)


def _twin_values(
    conn: sqlite3.Connection, ids: set[int]
) -> dict[int, dict[str, float]]:
    """Map each clustered activity id to its non-null inheritable field values."""
    if not ids:
        return {}
    placeholders = queries.in_placeholders(len(ids))
    fields = ", ".join(_TWIN_FIELDS)
    return {
        int(row["id"]): {
            field: row[field] for field in _TWIN_FIELDS if row[field] is not None
        }
        for row in conn.execute(
            f"SELECT id, {fields} FROM activities WHERE id IN ({placeholders})",
            tuple(ids),
        )
    }


def dedup_clusters(
    conn: sqlite3.Connection,
) -> tuple[set[int], dict[int, dict[str, float]]]:
    """Cluster the same physical run across sources and pick one canonical row.

    A corrupted recording is only picked when the run has no other.

    Returns the ids to drop (every non-canonical cluster member) and, per kept
    canonical id, the running-dynamics and cadence values inherited from its
    dropped twins.
    """
    edges = [
        (int(row["strava_activity_id"]), int(row["apple_activity_id"]))
        for row in conn.execute(
            "SELECT strava_activity_id, apple_activity_id FROM activity_links"
        )
    ]
    edges += [
        (int(row["runna_activity_id"]), int(row["twin_activity_id"]))
        for row in conn.execute(
            "SELECT runna_activity_id, twin_activity_id FROM runna_links"
        )
    ]
    if not edges:
        return set(), {}
    clusters = _connected_components(edges)
    nodes = {node for cluster in clusters for node in cluster}
    placeholders = queries.in_placeholders(len(nodes))
    rows = conn.execute(
        f"SELECT id, source, is_indoor, quality_flags FROM activities "
        f"WHERE id IN ({placeholders})",
        tuple(nodes),
    ).fetchall()
    meta = {
        int(row["id"]): (str(row["source"]), bool(row["is_indoor"])) for row in rows
    }
    corrupted = {
        int(row["id"]) for row in rows if quality.is_quarantined(row["quality_flags"])
    }
    inheritable = _twin_values(conn, nodes)
    superseded: set[int] = set()
    inherited: dict[int, dict[str, float]] = {}
    for cluster in clusters:
        sound = [node for node in cluster if node not in corrupted]
        canonical = _pick_canonical(sound or cluster, meta)
        twins = [node for node in cluster if node != canonical]
        superseded.update(twins)
        merged: dict[str, float] = {}
        for twin in twins:
            for field, value in inheritable.get(twin, {}).items():
                merged.setdefault(field, value)
        if merged:
            inherited[canonical] = merged
    return superseded, inherited


def _connected_components(edges: list[tuple[int, int]]) -> list[list[int]]:
    """Union-find over link edges: each component is one physical run."""
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in edges:
        parent[find(left)] = find(right)
    groups: dict[int, list[int]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    return list(groups.values())


def _pick_canonical(cluster: list[int], meta: dict[int, tuple[str, bool]]) -> int:
    """Canonical row for a cluster: an indoor Runna row wins, else by source."""
    indoor_runna = [i for i in cluster if meta[i][0] == "runna" and meta[i][1]]
    if indoor_runna:
        return min(indoor_runna)
    return min(cluster, key=lambda i: (_SOURCE_PRIORITY.get(meta[i][0], 9), i))


# Two runs this close in start and distance are the same physical run whose link
# was missed, or a re-upload; tight enough that two genuinely distinct runs never
# match. The link-based clustering above only sees rows joined by a link row, so
# an unlinked duplicate survives and double-counts into every load metric.
_DUP_WINDOW_S = 300.0
_DUP_DIST_TOL = 0.05


@functools.cache  # one command loads the runs many times over
def _warn_dropped(run_id: int, day: str, twin_id: int) -> None:
    logger.warning(
        "unlinked duplicate run %d (%s) dropped as a twin of %d", run_id, day, twin_id
    )


def unlinked_duplicate_ids(
    rows: Sequence[tuple[int, str, bool, datetime, float | None]],
) -> set[int]:
    """Ids of near-duplicate runs that no link edge caught, to drop.

    Pair the already-deduplicated survivors within ``_DUP_WINDOW_S`` and
    ``_DUP_DIST_TOL``, keep the canonical one (the same rule as a linked cluster)
    and return the rest, logging each drop so the missing link stays visible.
    """
    ordered = sorted(rows, key=lambda r: r[3])
    edges: list[tuple[int, int]] = []
    for i, left in enumerate(ordered):
        for right in ordered[i + 1 :]:
            if (right[3] - left[3]).total_seconds() > _DUP_WINDOW_S:
                break
            if not left[4] or not right[4]:
                continue
            if abs(left[4] - right[4]) / max(left[4], right[4]) <= _DUP_DIST_TOL:
                edges.append((left[0], right[0]))
    if not edges:
        return set()
    meta = {r[0]: (r[1], r[2]) for r in rows}
    when = {r[0]: r[3] for r in rows}
    drop: set[int] = set()
    for cluster in _connected_components(edges):
        keep = _pick_canonical(cluster, meta)
        for node in cluster:
            if node != keep:
                drop.add(node)
                _warn_dropped(node, when[node].date().isoformat(), keep)
    return drop
