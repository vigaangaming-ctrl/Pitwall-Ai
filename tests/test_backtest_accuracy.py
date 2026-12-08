from __future__ import annotations

import json

import pytest

from scripts.backtest_accuracy import (
    QUICK_SUITE,
    RaceSpec,
    _aggregate_lodo_metrics,
    _actual_stops_and_stints,
    _estimate_driver_base_pace,
    _field_shock_by_lap,
    _first_five_clean_laps,
    _format_metric,
    _format_metric_with_unit,
    _huber_location,
    _predict_driver_race_time,
    build_parser,
    build_scorecard,
    parse_race_specs,
    run_physical_guardrails,
    write_scorecard,
)
from engine.simulator import predict_base_lap
from engine.tyre_config import get_tyre_windows

import pandas as pd


def test_quick_suite_has_three_diverse_sessions() -> None:
    assert len(QUICK_SUITE) == 3
    profiles = {race.profile for race in QUICK_SUITE}
    assert any("high-degradation" in profile for profile in profiles)
    assert any("safety car" in profile for profile in profiles)
    assert any("wet" in profile for profile in profiles)
    assert QUICK_SUITE == (
        RaceSpec(2024, 1, "Bahrain Grand Prix", "dry high-degradation"),
        RaceSpec(2025, 8, "Monaco Grand Prix", "street circuit / safety car"),
        RaceSpec(2025, 12, "British Grand Prix", "wet / mixed"),
    )


def test_lodo_base_pace_uses_a_robust_opening_residual_location() -> None:
    total_laps = 12
    windows = get_tyre_windows(total_laps, 5.4)
    physics = {
        "beta_fuel": 0.033,
        "beta_evo": 0.02,
        "compound_offsets": {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.6},
        "k1": {"SOFT": 0.08, "MEDIUM": 0.06, "HARD": 0.04},
        "k2": {"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
    }
    clean_laps = [
        {
            "lap": lap,
            "lap_time": predict_base_lap(
                lap,
                total_laps,
                "MEDIUM",
                lap - 1,
                "DRY",
                {
                    "base_lap_time": 0.0,
                    **physics,
                    "cliff_laps": {
                        name: int(window["cliff_lap"])
                        for name, window in windows.items()
                    },
                },
            ) + residual,
            "compound": "MEDIUM",
            "tyre_age": lap - 1,
        }
        for lap, residual in zip(range(2, 7), (91.0, 91.2, 90.9, 91.1, 91.0))
    ]

    estimate = _estimate_driver_base_pace(
        clean_laps,
        physics,
        windows,
        ["DRY"] * total_laps,
        total_laps,
    )

    assert estimate == pytest.approx(91.04, abs=0.01)


def test_field_shock_uses_other_drivers_and_includes_lap_one() -> None:
    total_laps = 6
    windows = get_tyre_windows(total_laps, 5.4)
    physics = {
        "beta_fuel": 0.033,
        "beta_evo": 0.02,
        "compound_offsets": {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.6},
        "k1": {"SOFT": 0.08, "MEDIUM": 0.06, "HARD": 0.04},
        "k2": {"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
    }
    rows = []
    for driver in ("11", "22", "33", "44"):
        for lap in range(1, total_laps + 1):
            age = lap - 1
            base = predict_base_lap(
                lap,
                total_laps,
                "MEDIUM",
                age,
                "DRY",
                {
                    "base_lap_time": 90.0,
                    **physics,
                    "cliff_laps": {
                        name: int(window["cliff_lap"])
                        for name, window in windows.items()
                    },
                },
            )
            shared_shock = 8.0 if lap == 1 else 0.0
            personal_offset = 100.0 if driver == "44" else 2.0
            rows.append(
                {
                    "DriverNumber": driver,
                    "LapNumber": lap,
                    "LapTime": pd.to_timedelta(
                        base
                        + shared_shock
                        + personal_offset
                        + (100.0 if driver == "11" and lap == 4 else 0.0),
                        unit="s",
                    ),
                    "Compound": "MEDIUM",
                    "TyreLife": lap,
                    "PitInTime": (
                        pd.Timedelta(seconds=1)
                        if driver == "11" and lap == 4
                        else pd.NaT
                    ),
                    "PitOutTime": pd.NaT,
                }
            )

    session_laps = pd.DataFrame(rows)
    baselines = {
        driver: [
            {
                "lap": int(row["LapNumber"]),
                "actual_lap_time": row["LapTime"].total_seconds(),
                "actual_compound": row["Compound"],
                "actual_tyre_age": int(row["TyreLife"]) - 1,
                "is_pit_in": pd.notna(row["PitInTime"]),
                "is_pit_out": False,
            }
            for row in rows
            if row["DriverNumber"] == driver
        ]
        for driver in ("11", "22", "33", "44")
    }
    for driver in ("11", "22", "33"):
        baselines[driver][-1]["actual_lap_time"] += 50.0

    field_shock = _field_shock_by_lap(
        session_laps,
        baselines,
        "44",
        {"11": 5, "22": 5, "33": 5, "44": 6},
        physics,
        windows,
        ["DRY"] * total_laps,
        ["GREEN"] * total_laps,
        total_laps,
    )

    assert field_shock[1] == pytest.approx(8.0)
    assert field_shock[2] == pytest.approx(0.0)
    assert field_shock[4] == pytest.approx(0.0)
    assert 6 not in field_shock


def test_lodo_opening_lap_filter_skips_lap_one_and_uses_only_five_clean_laps() -> None:
    laps = pd.DataFrame([
        {
            "DriverNumber": "44",
            "LapNumber": lap,
            "LapTime": pd.to_timedelta(90 + lap, unit="s"),
            "Compound": "MEDIUM",
            "TyreLife": lap,
            "PitInTime": pd.NaT,
            "PitOutTime": pd.NaT,
        }
        for lap in range(1, 10)
    ])

    clean = _first_five_clean_laps(laps, "44", ["GREEN"] * 9)

    assert [row["lap"] for row in clean] == [2, 3, 4, 5, 6]


def test_lodo_opening_anchor_uses_first_five_clean_laps_across_short_stint() -> None:
    laps = pd.DataFrame(
        [
            {
                "DriverNumber": "44",
                "LapNumber": lap,
                "LapTime": pd.to_timedelta(90 + lap, unit="s"),
                "Compound": "MEDIUM",
                "TyreLife": lap,
                "Stint": 1 if lap <= 5 else 2,
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
            }
            for lap in range(1, 10)
        ]
    )

    clean = _first_five_clean_laps(laps, "44", ["GREEN"] * 9)

    assert [row["lap"] for row in clean] == [2, 3, 4, 5, 6]
    assert [row["stint"] for row in clean] == [1, 1, 1, 1, 2]


def test_huber_pace_anchor_limits_single_lap_bottleneck_influence() -> None:
    assert _huber_location([90.0, 90.0, 90.1, 90.2, 110.0]) == pytest.approx(
        90.075, abs=0.1
    )


def test_terminal_metrics_render_missing_values_as_na() -> None:
    assert _format_metric(None) == "N/A"
    assert _format_metric(float("nan")) == "N/A"
    assert _format_metric(1.234) == "1.23"
    assert _format_metric_with_unit(None, "s") == "N/A"
    assert _format_metric_with_unit(1.234, "s") == "1.23s"


def test_executed_strategy_uses_lap_markers_for_same_compound_stops() -> None:
    stops, stints = _actual_stops_and_stints(
        {"strategy": {"pit_stops": [], "stints": []}},
        [
            {"lap": 1, "actual_compound": "HARD", "is_pit_in": False},
            {"lap": 2, "actual_compound": "HARD", "is_pit_in": True},
            {"lap": 3, "actual_compound": "HARD", "is_pit_in": False},
            {"lap": 4, "actual_compound": "MEDIUM", "is_pit_in": True},
            {"lap": 5, "actual_compound": "SOFT", "is_pit_in": False},
            {"lap": 6, "actual_compound": "SOFT", "is_pit_in": False},
        ],
        laps_completed=5,
    )

    assert stops == [
        {"lap": 2, "compound": "HARD"},
        {"lap": 4, "compound": "SOFT"},
    ]
    assert [(stint["start_lap"], stint["end_lap"], stint["compound"]) for stint in stints] == [
        (1, 2, "HARD"),
        (3, 4, "HARD"),
        (5, 5, "SOFT"),
    ]


def test_lodo_simulation_stops_at_completed_laps(monkeypatch) -> None:
    import scripts.backtest_accuracy as backtest

    captured: dict[str, object] = {}

    def fake_simulate(**kwargs):
        captured.update(kwargs)
        return {"simulated_time_seconds": kwargs["driver_actual_time_s"]}

    monkeypatch.setattr(backtest, "simulate_race_strategy", fake_simulate)
    total_laps = 6
    windows = get_tyre_windows(total_laps, 5.4)
    physics = {
        "beta_fuel": 0.033,
        "beta_evo": 0.015,
        "compound_offsets": {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.6},
        "k1": {"SOFT": 0.08, "MEDIUM": 0.06, "HARD": 0.04},
        "k2": {"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
    }
    clean_laps = [
        {
            "lap": lap,
            "lap_time": predict_base_lap(
                lap,
                total_laps,
                "MEDIUM",
                lap - 1,
                "DRY",
                {
                    "base_lap_time": 90.0,
                    **physics,
                    "cliff_laps": {
                        name: int(window["cliff_lap"])
                        for name, window in windows.items()
                    },
                },
            ),
            "compound": "MEDIUM",
            "tyre_age": lap - 1,
        }
        for lap in range(1, 6)
    ]

    result = _predict_driver_race_time(
        grand_prix="Test Grand Prix",
        clean_laps=clean_laps,
        physics=physics,
        lap_baseline=[
            {
                "lap": lap,
                "actual_lap_time": 90.0,
                "actual_compound": "MEDIUM",
                "actual_tyre_age": lap,
            }
            for lap in range(1, 4)
        ],
        pit_stops=[],
        stints=[{"start_lap": 1, "end_lap": 3, "compound": "MEDIUM"}],
        surfaces=["DRY"] * total_laps,
        statuses=["GREEN"] * total_laps,
        race_flags=[],
        lap_length_km=5.4,
        green_pit_loss=22.0,
        track_temp_c=None,
        total_laps=total_laps,
        laps_completed=3,
    )

    assert result is not None
    assert captured["total_laps_override"] == 3
    assert len(captured["driver_lap_baseline"]) == 3


def test_custom_race_selection_and_parser_defaults() -> None:
    assert parse_race_specs("2025:4,2024:17") == (
        RaceSpec(2025, 4, "Round 4", "custom"),
        RaceSpec(2024, 17, "Round 17", "custom"),
    )
    assert build_parser().parse_args([]).quick is False


def test_lodo_metrics_calculate_mae_rmse_positions_and_direction() -> None:
    races = [
        {
            "lodo": [
                {
                    "absolute_error_seconds": 2.0,
                    "signed_error_seconds": 2.0,
                    "race_category": "dry",
                    "position_error": 1,
                    "actual_time_seconds": 100.0,
                    "predicted_time_seconds": 102.0,
                },
                {
                    "absolute_error_seconds": 4.0,
                    "signed_error_seconds": -4.0,
                    "race_category": "dry",
                    "position_error": 2,
                    "actual_time_seconds": 110.0,
                    "predicted_time_seconds": 106.0,
                },
                {
                    "absolute_error_seconds": 1.0,
                    "signed_error_seconds": 1.0,
                    "race_category": "mixed_sc",
                    "position_error": 0,
                    "actual_time_seconds": 200.0,
                    "predicted_time_seconds": 201.0,
                },
            ]
        }
    ]
    metrics = _aggregate_lodo_metrics(races)
    assert metrics["dry"]["mae_seconds"] == 3.0
    assert metrics["dry"]["rmse_seconds"] == (10.0**0.5)
    assert metrics["mixed_sc"]["mae_seconds"] == 1.0
    assert metrics["position_accuracy_percent"] == pytest.approx(66.66666666666666)
    assert metrics["directional_accuracy_percent"] is not None


def test_lodo_metrics_report_clean_pace_and_incident_clean_dry_mae() -> None:
    metrics = _aggregate_lodo_metrics(
        [
            {
                "lodo": [
                    {
                        "absolute_error_seconds": 4.0,
                        "signed_error_seconds": 4.0,
                        "race_category": "dry",
                        "position_error": 0,
                        "actual_time_seconds": 100.0,
                        "predicted_time_seconds": 104.0,
                        "clean_pace_lap_count": 2,
                        "clean_pace_absolute_error_sum_seconds": 1.0,
                    },
                    {
                        "absolute_error_seconds": 10.0,
                        "signed_error_seconds": 10.0,
                        "race_category": "dry",
                        "position_error": 1,
                        "actual_time_seconds": 110.0,
                        "predicted_time_seconds": 120.0,
                        "clean_pace_lap_count": 1,
                        "clean_pace_absolute_error_sum_seconds": 2.0,
                        "incident_clean_excluded": True,
                    },
                ]
            }
        ]
    )

    assert metrics["per_lap_clean_pace"]["mae_seconds_per_lap"] == pytest.approx(1.0)
    assert metrics["incident_clean_dry"]["mae_seconds"] == pytest.approx(4.0)
    assert metrics["incident_clean_dry"]["excluded_incident_count"] == 1


def test_scorecard_reports_failures_and_writes_both_formats(tmp_path) -> None:
    scorecard = build_scorecard(
        [
            {
                "race": "Test GP",
                "profile": "test",
                "status": "completed",
                "zero_delta": [{"delta_seconds": 0.0, "passed": True}],
                "lodo": [],
                "guardrails": [
                    {"name": "test guard", "passed": True, "observed": 0, "requirement": "0"}
                ],
            }
        ]
    )
    assert scorecard["passed"] is False
    json_path, markdown_path = write_scorecard(scorecard, tmp_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["passed"] is False
    assert "Worst-performing drivers" in markdown_path.read_text(encoding="utf-8")


def test_all_physical_guardrails_execute_against_simulator() -> None:
    results = run_physical_guardrails("Bahrain Grand Prix", 5.412, 24.5)
    assert len(results) == 3
    assert all(result["passed"] for result in results)
    assert results[0]["observed"] > 60.0
