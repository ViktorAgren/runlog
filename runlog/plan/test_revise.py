"""Unit tests for putting new pace bands into a plan."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from runlog.plan import schedule
from runlog.plan.revise import Band, BandChange, PlanRevisionError, revise, zone_of

PLAN = """# 5k plan 2026-07-06

Buttons: easy **10.0** · threshold **12.6** · VO2 **14.1** km/h.

| Zone | Pace | Treadmill | HR |
|---|---|---|---|
| Easy | 5:30–6:10/km | 9.7–10.9 km/h · **set 10.0** | ≤150 |
| Threshold | 4:40–4:50/km | 12.4–12.9 km/h · **set 12.6** | 165–175 |
| Interval (VO2) | 4:10–4:20/km | 13.8–14.4 km/h · **set 14.1** | 175–185 |

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jul 7 | Tue | Threshold | 4:40–4:50/km (12.4–12.9 km/h) | 165–175 | 3×[8 min T] |
| Jul 9 | Thu | VO2 | 4:10–4:20/km (13.8–14.4 km/h) | 175–185 | 5×[4 min VO2] |
| Jul 14 | Tue | Threshold | 4:40–4:50/km (12.4–12.9 km/h) | 165–175 | 3×[8 min T] |
| Jul 16 | Thu | VO2 | 4:10–4:20/km (13.8–14.4 km/h) | 175–185 | 5×[4 min VO2] |
| Jul 18 | Sat | 5k TIME TRIAL | by feel | max | WU 12 min → 5 km · ~45 min |

Held 4:40–4:50 twice, so a test comes next.

| Date | Day | Type | Pace | HR | Session |
|---|---|---|---|---|---|
| Jul 21 | Tue | **Threshold** | 4:40–4:50/km (12.4–12.9 km/h) | 165–175 | 4×[8 min T] |
| Jul 23 | Thu | VO2 + speed | 4:10-4:20/km (13.8-14.4 km/h) | 175–185 | 6×[4 min VO2] |

Watch: 4× [8 min @ 4:40–4:50 (12.4–12.9 km/h)], then 14:40–4:50.

| Wk | Focus |
|---|---|
| 4 | Tue 6×5 min T (12.4–12.9 km/h), Thu 6×2 min (13.8–14.4 km/h) |
"""
_THRESHOLD = BandChange(
    zone="Threshold",
    old=Band(fast_s=280, slow_s=290),
    new=Band(fast_s=268, slow_s=281),
    first_day=date(2026, 7, 21),
)
_VO2 = BandChange(
    zone="VO2",
    old=Band(fast_s=250, slow_s=260),
    new=Band(fast_s=242, slow_s=252),
    first_day=date(2026, 7, 23),
)


def _schedule(text: str = PLAN) -> schedule.PlanSchedule:
    return schedule.parse_schedule(text, Path("p.md"), date(2026, 7, 6))


def test_band_reads_as_a_plan_writes_it() -> None:
    band = Band(fast_s=280, slow_s=290)
    assert (band.paces, band.speeds, band.belt) == (
        ("4:40", "4:50"),
        ("12.4", "12.9"),
        "12.6",
    )


@pytest.mark.parametrize(
    ("label", "zone"),
    [
        ("Threshold (sharpen)", "Threshold"),
        ("VO2 + flat speed", "VO2"),
        ("Intervals (VO2)", "VO2"),
        ("Goal-pace", None),
        ("5k TIME TRIAL", None),
    ],
)
def test_zone_of(label: str, zone: str | None) -> None:
    assert zone_of(label) == zone


def test_revise_changes_what_is_still_to_run() -> None:
    revised = revise(
        PLAN, _schedule(), [_THRESHOLD, _VO2], date(2026, 7, 19), "the 5k on 18 Jul"
    )
    before, after = PLAN.splitlines(), revised.splitlines()
    assert [line for line in after if line not in before] == [
        "> **Revised 2026-07-19** after the 5k on 18 Jul: Threshold 4:40–4:50 → "
        "4:28–4:41/km, belt 13.1 km/h; VO2 4:10–4:20 → 4:02–4:12/km, belt 14.6 km/h. "
        "Sessions before 21 Jul keep the bands they were run to.",
        "Buttons: easy **10.0** · threshold **13.1** · VO2 **14.6** km/h.",
        "| Threshold | 4:28–4:41/km | 12.8–13.4 km/h · **set 13.1** | 165–175 |",
        "| Interval (VO2) | 4:02–4:12/km | 14.3–14.9 km/h · **set 14.6** | 175–185 |",
        "| Jul 21 | Tue | **Threshold** | 4:28–4:41/km (12.8–13.4 km/h) | 165–175 | "
        "4×[8 min T] |",
        "| Jul 23 | Thu | VO2 + speed | 4:02-4:12/km (14.3-14.9 km/h) | 175–185 | "
        "6×[4 min VO2] |",
        "Watch: 4× [8 min @ 4:28–4:41 (12.8–13.4 km/h)], then 14:40–4:50.",
        "| 4 | Tue 6×5 min T (12.8–13.4 km/h), Thu 6×2 min (14.3–14.9 km/h) |",
    ]
    assert len(after) == len(before) + 2  # the note and the blank line around it


def test_revise_leaves_the_other_zone_alone() -> None:
    revised = revise(PLAN, _schedule(), [_VO2], date(2026, 7, 19), "the 5k on 18 Jul")
    bands = {
        s.day.day: (s.pace_low_s, s.pace_high_s)
        for s in _schedule(revised).sessions
        if zone_of(s.kind)
    }
    assert bands == {
        7: (280.0, 290.0),
        9: (250.0, 260.0),
        14: (280.0, 290.0),
        16: (250.0, 260.0),
        21: (280.0, 290.0),
        23: (242.0, 252.0),
    }


def test_revise_refuses_when_the_plan_would_read_differently() -> None:
    # Dated from a note this late, the plan's first sessions would be next year's.
    with pytest.raises(PlanRevisionError, match="p.md"):
        revise(PLAN, _schedule(), [_VO2], date(2027, 1, 19), "the 5k on 18 Jul")
