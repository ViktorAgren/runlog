"""Unit tests for prompt assembly and markdown rendering."""

from __future__ import annotations

from datetime import date

from runlog.plan.profile import AthleteProfile, PlanRequest
from runlog.plan.prompt import build_user_message, dry_run_text
from runlog.plan.render import to_markdown
from runlog.plan.schema import (
    AppleWorkout,
    IntervalSet,
    Session,
    TrainingPlan,
    Week,
    WorkoutStep,
)
from runlog.plan.targets import build_training_zones


def _profile() -> AthleteProfile:
    return AthleteProfile(
        run_count=270,
        total_km=1920.0,
        avg_weekly_km=34.0,
        recent_weekly_km=[38.0, 37.0, 45.0, 21.0],
        runs_per_week=4.5,
        longest_run_km=17.0,
        longest_layoff_days=14,
        typical_pace_s_per_km=330.0,
        best_efforts={"1k": 221.0, "5k": 1495.0},
        predicted_races={"5k": 1415.0},
        fitness_ctl=58.7,
        fatigue_atl=72.1,
        form_tsb=-11.5,
        acwr=1.06,
        efficiency_trend_per_month=0.013,
        vo2max=56.7,
        resting_hr=54.0,
        hr_max=190.0,
        hr_rest=54.0,
        vdot=42.0,
        zones=build_training_zones(42.0, hr_max=190, hr_rest=54),
    )


def _request() -> PlanRequest:
    return PlanRequest(
        goal="3k",
        race_date=date(2026, 9, 1),
        training_days=("Mon", "Wed", "Sat"),
        weeks_to_goal=8,
        target_time="12:00",
        max_distance_km=8.0,
        max_time_min=60,
    )


def test_user_message_includes_goal_constraints_and_data() -> None:
    message = build_user_message(_profile(), _request())
    assert "GOAL: 3k (target time 12:00)" in message
    assert "AVAILABLE TRAINING DAYS: Mon, Wed, Sat" in message
    assert "max 8 km per run; max 60 min per run" in message
    assert "Form(TSB) -11.5" in message
    assert "5k 24:55" in message  # 1495 s formatted as a best effort
    assert "TRAINING ZONES (use these EXACT targets" in message
    assert "- Threshold:" in message  # zone table with exact pace/HR/RPE


def test_dry_run_text_is_self_contained() -> None:
    text = dry_run_text(_profile(), _request())
    assert "=== SYSTEM (coach instructions) ===" in text
    assert "GOAL: 3k (target time 12:00)" in text
    assert "=== OUTPUT FORMAT ===" in text  # so a chat produces usable markdown


def test_user_message_embeds_the_limiter_note_only_when_given() -> None:
    note = "PRIMARY LIMITER: speed (severity 2.0/3, confidence high) — fix it."
    assert note in build_user_message(_profile(), _request(), note)
    assert "PRIMARY LIMITER" not in build_user_message(_profile(), _request())


def test_coach_system_directs_the_plan_at_the_limiter() -> None:
    text = dry_run_text(_profile(), _request(), "PRIMARY LIMITER: durability — fix it.")
    assert "PRIMARY LIMITER line" in text  # the coach rule references it
    assert "PRIMARY LIMITER: durability" in text  # the note itself is embedded


def test_user_message_includes_intensity_mix_only_when_present() -> None:
    import dataclasses

    from runlog.analyze.physiology import IntensityDistribution

    assert "Training-intensity mix" not in build_user_message(_profile(), _request())

    with_mix = dataclasses.replace(
        _profile(),
        intensity=IntensityDistribution(
            easy_pct=78.0, moderate_pct=14.0, hard_pct=8.0, easy_to_hard=9.75
        ),
        polarization_index=2.1,
        intensity_by_pace=IntensityDistribution(
            easy_pct=85.0, moderate_pct=10.0, hard_pct=5.0, easy_to_hard=17.0
        ),
        intensity_window_days=56,
    )
    expected = (
        "- Training-intensity mix (last 8 weeks): by HR easy 78.0%, moderate 14.0%, "
        "hard 8.0% (polarization index 2.1); by pace easy 85.0%, moderate 10.0%, "
        "hard 5.0%"
    )
    assert expected in build_user_message(with_mix, _request())


def test_intensity_line_omits_pace_split_and_labels_window_when_absent() -> None:
    import dataclasses

    from runlog.analyze.physiology import IntensityDistribution

    hr_only = dataclasses.replace(
        _profile(),
        intensity=IntensityDistribution(
            easy_pct=70.0, moderate_pct=20.0, hard_pct=10.0, easy_to_hard=7.0
        ),
        polarization_index=1.5,
    )
    message = build_user_message(hr_only, _request())

    assert "- Training-intensity mix (recent): by HR easy 70.0%" in message
    assert "by pace" not in message


def test_coach_system_mentions_intensity_mix() -> None:
    text = dry_run_text(_profile(), _request())
    assert "TRAINING-INTENSITY MIX" in text
    assert "polarization index" in text


def test_user_message_includes_advanced_fitness_and_cs_anchoring() -> None:
    import dataclasses

    from runlog.analyze.cs import CsModel, CsPoint
    from runlog.plan.profile import AdvancedFitness

    advanced = AdvancedFitness(
        critical_speed=CsModel(
            cs_mps=3.9, d_prime_m=200.0, r=0.99, points=[CsPoint(1000.0, 250.0)]
        ),
        best_effort_records=[],
        aerobic_decoupling=[],
        avg_cadence=170.0,
    )
    profile = dataclasses.replace(_profile(), advanced=advanced)

    message = build_user_message(profile, _request())
    text = dry_run_text(profile, _request())

    assert "ADVANCED FITNESS" in message and "Critical speed 3.90 m/s" in message
    # The coach system prompt tells the planner to reconcile VDOT zones with it.
    assert "cross-check" in text and "critical-speed model" in text


def _ongoing_request() -> PlanRequest:
    return PlanRequest(
        goal="10k",
        race_date=None,
        training_days=("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
        weeks_to_goal=8,
    )


def test_user_message_uses_ongoing_horizon_when_no_race() -> None:
    message = build_user_message(_profile(), _ongoing_request())
    assert "HORIZON: rolling 8-week block" in message and "NO race" in message
    assert "RACE DATE" not in message
    assert "raise 10k fitness" in message


def test_coach_system_has_ongoing_checkpoint_guidance() -> None:
    text = dry_run_text(_profile(), _ongoing_request())
    # The system prompt must tell the model not to taper and to end on a check.
    assert "ONGOING block" in text and "do NOT taper" in text
    assert "checkpoint" in text and "time-trial or parkrun" in text


def test_to_markdown_renders_targets_and_apple_workout() -> None:
    plan = TrainingPlan(
        goal="3k",
        race_date="2026-09-01",
        weeks_to_goal=1,
        summary="A short sharpening block.",
        weeks=[
            Week(
                week_number=1,
                focus="Sharpen",
                total_km=18.0,
                sessions=[
                    Session(
                        day="Wednesday",
                        kind="Intervals",
                        venue="Track (optional)",
                        distance_km=6.0,
                        target_pace="4:00-4:10/km",
                        target_hr="168-176",
                        target_rpe=8,
                        description="6x400m @ 3k pace",
                        apple_workout=AppleWorkout(
                            warm_up=WorkoutStep(label="Warm Up", goal="1.5 km"),
                            sets=[
                                IntervalSet(
                                    repeat=6,
                                    work=WorkoutStep(
                                        label="Work",
                                        goal="400 m",
                                        pace_target="4:00-4:10/km",
                                        hr_target="168-176",
                                    ),
                                    recovery=WorkoutStep(
                                        label="Recovery", goal="200 m"
                                    ),
                                )
                            ],
                            cool_down=WorkoutStep(label="Cool Down", goal="1.5 km"),
                        ),
                    ),
                ],
                notes="Quality over volume this week.",
            )
        ],
        key_advice=["Sleep well"],
    )
    md = to_markdown(plan)
    row = "| Wednesday | Intervals | Track (optional) | 6 km | 4:00-4:10/km"
    assert row in md
    assert "| 168-176 | 8 |" in md
    assert "⌚ Wednesday Intervals — Apple Watch custom workout" in md
    assert "- Repeat 6×:" in md
    assert "- Work: 400 m @ 4:00-4:10/km / 168-176" in md
    assert "- Cool Down: 1.5 km" in md


def test_to_markdown_renders_ongoing_block_header() -> None:
    plan = TrainingPlan(
        goal="10k",
        race_date=None,
        weeks_to_goal=8,
        summary="Rolling base block.",
        weeks=[],
        key_advice=[],
    )
    md = to_markdown(plan)
    assert "**Ongoing block**  ·  **8 weeks** (review and extend)" in md
    assert "Race date" not in md


def test_to_markdown_includes_zone_table() -> None:
    from runlog.plan.targets import build_training_zones

    plan = TrainingPlan(
        goal="3k",
        race_date="2026-09-01",
        weeks_to_goal=1,
        summary="s",
        weeks=[],
        key_advice=[],
    )
    zones = build_training_zones(50.0, hr_max=190, hr_rest=50)
    md = to_markdown(plan, zones)
    assert "## Your training zones" in md
    assert "| Threshold |" in md
