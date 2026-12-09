import asyncio
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

from backend import live_ingestion, main as backend_main
from backend.radio_synthesizer import generate_radio_message
from engine.post_race_pipeline import (
    _build_driver_map,
    _build_driver_race_summary,
    _build_race_classification,
    _build_track_status_by_lap,
    _compute_compound_sector_profiles,
    _extract_driver_actual_strategy,
    _extract_driver_lap_baseline,
    _extract_flag_events,
    _extract_race_event_ranges,
    _derive_lap_length_km,
    _derive_empirical_pit_lane_loss_seconds,
    _derive_green_flag_pit_loss_seconds,
    _fallback_circuit_length_km,
    _fallback_green_flag_pit_loss_seconds,
    _fit_compound_model,
    process_completed_race,
)
from engine.calibration import calibrate_session_physics
from engine.simulator import (
    _cliff_penalty_seconds,
    _dirty_air_exposure,
    _out_lap_warmup_penalty,
    _pit_loss_for_lap,
    build_field_cum_times_by_lap,
    build_rival_traffic_data,
    get_circuit_metadata,
    simulate_race_strategy,
)
from engine.tyre_config import get_tyre_windows


@pytest.fixture(autouse=True)
def disable_supabase_session_cache_in_unit_tests(monkeypatch) -> None:
    monkeypatch.setattr(backend_main, "_load_supabase_session_model", lambda *_args, **_kwargs: None)


def test_build_driver_map_uses_result_rows_for_each_driver() -> None:
    results = pd.DataFrame(
        [
            {"DriverNumber": 16, "Position": 1, "TotalTime": "0:58:12.000", "Abbreviation": "LEC"},
            {"DriverNumber": 1, "Position": 2, "TotalTime": "0:58:18.500", "Abbreviation": "VER"},
        ]
    )

    driver_map = _build_driver_map(results)

    assert driver_map["16"]["finish_position"] == 1
    assert driver_map["16"]["total_time_seconds"] == 3492.0
    assert driver_map["1"]["finish_position"] == 2
    assert driver_map["1"]["total_time_seconds"] == 3498.5


@pytest.mark.parametrize(
    ("name", "expected_km"),
    [
        ("British Grand Prix", 5.891),
        ("Silverstone", 5.891),
        ("Albert Park", 5.278),
        ("Australian Grand Prix", 5.278),
        ("Monaco", 3.337),
        ("Suzuka", 5.807),
        ("unknown venue", 5.0),
    ],
)
def test_fallback_circuit_length_resolves_aliases_and_safe_default(name: str, expected_km: float) -> None:
    assert _fallback_circuit_length_km(name) == expected_km


def test_dirty_air_exposure_tapers_to_zero_at_following_limit() -> None:
    assert _dirty_air_exposure(0.0) == 1.0
    assert _dirty_air_exposure(0.75) == pytest.approx(0.5)
    assert _dirty_air_exposure(1.5) == 0.0
    assert _dirty_air_exposure(2.0) == 0.0
    assert _dirty_air_exposure(None) == 0.0


def test_track_status_vector_uses_fia_priority_for_compound_codes() -> None:
    laps = pd.DataFrame([
        {"LapNumber": 1, "TrackStatus": "12"},
        {"LapNumber": 2, "TrackStatus": "14"},
        {"LapNumber": 2, "TrackStatus": "67"},
        {"LapNumber": 3, "TrackStatus": "67"},
        {"LapNumber": 4, "TrackStatus": "45"},
        {"LapNumber": 5, "TrackStatus": "1"},
    ])

    assert _build_track_status_by_lap(laps, 6) == [
        "YELLOW", "SC", "VSC", "RED_FLAG", "GREEN", "GREEN"
    ]


def test_green_pit_loss_requires_three_valid_stops_and_uses_lap_time_excess() -> None:
    rows = []
    for driver_number in range(1, 4):
        for lap in range(1, 6):
            is_pit_in = lap == 2
            is_pit_out = lap == 3
            rows.append({
                "DriverNumber": driver_number,
                "LapNumber": lap,
                "TrackStatus": "1",
                "LapTime": pd.Timedelta(seconds=100 if lap in {2, 3} else 90),
                "PitInTime": pd.Timedelta(seconds=1) if is_pit_in else pd.NaT,
                "PitOutTime": pd.Timedelta(seconds=2) if is_pit_out else pd.NaT,
            })

    laps = pd.DataFrame(rows)
    assert _derive_green_flag_pit_loss_seconds(laps) == pytest.approx(20.0)
    assert _derive_green_flag_pit_loss_seconds(laps[laps["DriverNumber"] < 3], 20.5) == pytest.approx(20.5)
    assert _derive_green_flag_pit_loss_seconds(pd.DataFrame(), 21.0) == pytest.approx(21.0)


def test_empirical_pit_lane_baseline_uses_normal_non_neutralized_intervals() -> None:
    rows = []
    for driver_number, duration in enumerate((28.0, 29.0, 30.0, 75.0), start=1):
        rows.append(
            {
                "DriverNumber": driver_number,
                "LapNumber": 3,
                "TrackStatus": "1",
                "LapTime": pd.Timedelta(seconds=100),
                "PitInTime": pd.Timedelta(seconds=1000),
                "PitOutTime": pd.Timedelta(seconds=1000 + duration),
            }
        )

    laps = pd.DataFrame(rows)

    assert _derive_empirical_pit_lane_loss_seconds(laps) == pytest.approx(29.0)
    assert _derive_green_flag_pit_loss_seconds(laps, 21.0) == pytest.approx(29.0)


def test_empirical_pit_lane_baseline_ignores_neutralized_stops() -> None:
    rows = [
        {
            "DriverNumber": driver_number,
            "LapNumber": 3,
            "TrackStatus": status,
            "PitInTime": pd.Timedelta(seconds=1000),
            "PitOutTime": pd.Timedelta(seconds=1000 + duration),
        }
        for driver_number, duration, status in (
            (1, 28.0, "1"),
            (2, 29.0, "1"),
            (3, 30.0, "1"),
            (4, 50.0, "4"),
        )
    ]

    assert _derive_empirical_pit_lane_loss_seconds(pd.DataFrame(rows)) == pytest.approx(29.0)


@pytest.mark.parametrize(
    ("circuit_name", "expected_seconds"),
    [("Monaco Grand Prix", 21.0), ("Australian Grand Prix", 20.5), ("Unknown venue", 21.0)],
)
def test_fallback_pit_loss_is_numeric_for_known_and_unknown_circuits(
    circuit_name: str,
    expected_seconds: float,
) -> None:
    assert _fallback_green_flag_pit_loss_seconds(circuit_name) == pytest.approx(expected_seconds)


def test_dynamic_pit_loss_multipliers_and_temperature_warmup() -> None:
    assert _pit_loss_for_lap(1, [], 30.0, ["GREEN"]) == pytest.approx(30.0)
    assert _pit_loss_for_lap(1, [], 30.0, ["YELLOW"]) == pytest.approx(30.0)
    assert _pit_loss_for_lap(1, [], 30.0, ["VSC"]) == pytest.approx(18.6)
    assert _pit_loss_for_lap(1, [], 30.0, ["SC"]) == pytest.approx(15.6)
    assert _pit_loss_for_lap(1, [], 30.0, ["RED_FLAG"]) == 0.0
    assert _out_lap_warmup_penalty("HARD", 20.0) == pytest.approx(1.105)
    assert _out_lap_warmup_penalty("HARD", 45.0) == pytest.approx(0.68)


def test_vsc_neutralizes_physics_and_sc_red_flag_compress_spacing() -> None:
    total_laps = 57
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "SOFT",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    green_status = ["GREEN"] * total_laps
    vsc_status = list(green_status)
    vsc_status[0] = "VSC"

    def run(
        starting_compound: str,
        statuses: list[str],
        field_baselines: dict[str, list[dict]] | None = None,
    ):
        competitor_field = []
        if field_baselines:
            competitor_field = [
                {
                    "driver_number": int(driver_number),
                    "actual_time": sum(row["actual_lap_time"] for row in rows),
                    "status": "Finished",
                }
                for driver_number, rows in field_baselines.items()
            ]
        return simulate_race_strategy(
            grand_prix="Bahrain Grand Prix",
            driver_actual_time_s=90.0 * total_laps,
            starting_compound=starting_compound,
            pit_stops=[],
            driver_actual_stops=0,
            driver_lap_baseline=baseline,
            total_laps_override=total_laps,
            track_status_by_lap=statuses,
            field_lap_baselines=field_baselines,
            competitor_field=competitor_field,
        )

    green = run("MEDIUM", green_status)
    vsc = run("MEDIUM", vsc_status)
    green_physics_delta = green["lap_breakdown"][0]["strategy_physics_delta_seconds"]
    vsc_physics_delta = vsc["lap_breakdown"][0]["strategy_physics_delta_seconds"]
    assert vsc_physics_delta == pytest.approx(green_physics_delta * 0.62, abs=0.0001)
    assert vsc["lap_breakdown"][0]["vsc_neutralized"] is True

    neutralized = list(green_status)
    neutralized[9:12] = ["SC"] * 3
    neutralized[14] = "RED_FLAG"
    without_field_data = run("HARD", neutralized)
    assert without_field_data["lap_breakdown"][11]["safety_car_spacing_adjustment_seconds"] == 0.0
    assert without_field_data["lap_breakdown"][14]["safety_car_spacing_adjustment_seconds"] == 0.0

    field_baselines = {
        "1": [{**row, "actual_lap_time": 89.8} for row in baseline],
        "2": [{**row, "actual_lap_time": 90.2} for row in baseline],
    }
    field_compressed = run("HARD", neutralized, field_baselines)
    sc_target_time = 90.0 * 12 + field_compressed["lap_breakdown"][11]["cum_delta"]
    red_target_time = 90.0 * 15 + field_compressed["lap_breakdown"][14]["cum_delta"]
    assert 89.8 * 12 < sc_target_time <= 90.2 * 12 + 0.8
    assert 89.8 * 15 < red_target_time <= 90.2 * 15 + 0.3


def test_derive_lap_length_uses_fallback_when_fastf1_has_no_distance() -> None:
    class EmptyLaps:
        empty = True

    class Session:
        event = {"EventName": "Albert Park"}
        laps = EmptyLaps()

    assert _derive_lap_length_km(Session()) == 5.278


def test_completed_race_loader_reports_missing_telemetry(monkeypatch) -> None:
    load_options = {}

    class Session:
        laps = pd.DataFrame()
        results = pd.DataFrame()

        def load(self, **kwargs) -> None:
            load_options.update(kwargs)

    monkeypatch.setattr("engine.post_race_pipeline._enable_fastf1_cache", lambda: None)
    monkeypatch.setattr("engine.post_race_pipeline.fastf1.get_session", lambda *args: Session())

    with pytest.raises(ValueError, match="No completed race telemetry found for this session"):
        process_completed_race(2026, "Monaco", load_telemetry=False)
    assert load_options == {
        "telemetry": False,
        "laps": True,
        "weather": True,
        "messages": False,
    }


def test_build_race_classification_normalizes_official_result_rows() -> None:
    results = pd.DataFrame(
        [
            {"Position": 1, "DriverNumber": 1, "Abbreviation": "VER", "TeamName": "Red Bull", "TotalTime": pd.Timedelta(seconds=1000)},
            {"Position": 2, "DriverNumber": 16, "Abbreviation": "LEC", "TeamName": "Ferrari", "TotalTime": pd.NaT, "Time": pd.Timedelta(seconds=1.25)},
        ]
    )

    classification = _build_race_classification(results)

    assert classification == [
            {"position": 1, "actual_pos": 1, "official_position": 1, "driver_number": 1, "code": "VER", "name": "VER", "team": "Red Bull", "actual_time": 1000.0, "total_time": 1000.0, "total_time_s": 1000.0, "gap": "LEADER", "status": "Finished", "is_dnf": False, "dnf_lap": None, "laps_completed": 0},
            {"position": 2, "actual_pos": 2, "official_position": 2, "driver_number": 16, "code": "LEC", "name": "LEC", "team": "Ferrari", "actual_time": 1001.25, "total_time": 1001.25, "total_time_s": 1001.25, "gap": "+1.250s", "status": "Finished", "is_dnf": False, "dnf_lap": None, "laps_completed": 0},
    ]

    gap_results = pd.DataFrame(
        [
            {"Position": 1, "DriverNumber": 1, "Abbreviation": "VER", "TeamName": "Red Bull", "TotalTime": pd.Timedelta(seconds=4400)},
            {"Position": 2, "DriverNumber": 44, "Abbreviation": "HAM", "TeamName": "Mercedes", "TotalTime": pd.Timedelta(seconds=37.449), "Time": pd.Timedelta(seconds=37.449)},
        ]
    )
    gap_classification = _build_race_classification(gap_results)

    assert gap_classification[1]["total_time"] == 4437.449

    suspicious_gap_results = pd.DataFrame(
        [
            {"Position": 1, "DriverNumber": 1, "Abbreviation": "ANT", "TeamName": "Mercedes", "TotalTime": pd.Timedelta(seconds=5400)},
            {"Position": 2, "DriverNumber": 33, "Abbreviation": "VER", "TeamName": "Red Bull", "TotalTime": pd.Timedelta(seconds=1783.799), "Time": pd.Timedelta(seconds=1783.799)},
        ]
    )
    race_laps = pd.DataFrame(
        [
            {"DriverNumber": str(driver_number), "LapNumber": lap, "LapTime": pd.Timedelta(seconds=lap_time)}
            for driver_number, lap_time in ((1, 94.8), (33, 95.0))
            for lap in range(1, 58)
        ]
    )
    suspicious_gap_classification = _build_race_classification(suspicious_gap_results, race_laps)

    assert suspicious_gap_classification[1]["total_time"] == 5415.0
    assert suspicious_gap_classification[1]["gap"] == "+15.000s"


def test_lapped_result_intervals_cannot_rank_a_lapped_driver_ahead_of_finishers() -> None:
    results = pd.DataFrame(
        [
            {"Position": 1, "DriverNumber": 81, "Abbreviation": "PIA", "FullName": "Oscar Piastri", "TeamName": "McLaren", "Laps": 50, "Time": pd.Timedelta(seconds=4866.758), "Status": "Finished"},
            {"Position": 2, "DriverNumber": 1, "Abbreviation": "VER", "FullName": "Max Verstappen", "TeamName": "Red Bull Racing", "Laps": 50, "Time": pd.Timedelta(seconds=2.843), "Status": "Finished"},
            {"Position": 3, "DriverNumber": 16, "Abbreviation": "LEC", "FullName": "Charles Leclerc", "TeamName": "Ferrari", "Laps": 50, "Time": pd.Timedelta(seconds=8.104), "Status": "Finished"},
            {"Position": 14, "DriverNumber": 31, "Abbreviation": "OCO", "TeamName": "Haas", "Laps": 50, "Time": pd.Timedelta(seconds=99.0), "Status": "Finished"},
            {"Position": 15, "DriverNumber": 27, "Abbreviation": "HUL", "TeamName": "Sauber", "Laps": 49, "Time": pd.Timedelta(seconds=4.609), "Status": "Lapped"},
            {"Position": 16, "DriverNumber": 18, "Abbreviation": "STR", "TeamName": "Aston Martin", "Laps": 49, "Time": pd.Timedelta(seconds=5.527), "Status": "Lapped"},
            {"Position": 17, "DriverNumber": 7, "Abbreviation": "DOO", "TeamName": "Alpine", "Laps": 49, "Time": pd.Timedelta(seconds=19.264), "Status": "Lapped"},
        ]
    )
    laps = pd.DataFrame(
        [
            {"DriverNumber": str(number), "LapNumber": lap, "LapTime": pd.Timedelta(seconds=90)}
            for number, lap_count in ((81, 50), (1, 50), (16, 50), (31, 50), (27, 49), (18, 49), (7, 49))
            for lap in range(1, lap_count + 1)
        ]
    )

    classification = _build_race_classification(results, laps, total_race_laps=50)
    normalized_times = {entry["code"]: entry["total_time"] for entry in classification}

    assert normalized_times["PIA"] == 4866.758
    assert normalized_times["VER"] == pytest.approx(4869.601)
    assert normalized_times["LEC"] == pytest.approx(4874.862)
    assert normalized_times["HUL"] > normalized_times["OCO"]
    assert normalized_times["STR"] > normalized_times["HUL"]
    assert normalized_times["DOO"] > normalized_times["STR"]
    assert next(entry for entry in classification if entry["code"] == "HUL")["status"] == "Lapped"


def test_lap_one_retirement_is_kept_as_dnf_after_classified_finishers() -> None:
    results = pd.DataFrame(
        [
            {"Position": 1, "DriverNumber": 1, "Abbreviation": "NOR", "TeamName": "McLaren", "Status": "Finished", "Laps": 71, "TotalTime": pd.Timedelta(seconds=5400)},
            {"Position": 18, "DriverNumber": 3, "Abbreviation": "VER", "TeamName": "Red Bull", "Status": "Retired", "Laps": 1, "TotalTime": pd.Timedelta(seconds=4888.512)},
        ]
    )
    laps = pd.DataFrame(
        [
            {"DriverNumber": "1", "LapNumber": lap, "LapTime": pd.Timedelta(seconds=90)}
            for lap in range(1, 72)
        ] + [
            {"DriverNumber": "3", "LapNumber": 1, "LapTime": pd.Timedelta(seconds=94)}
        ]
    )

    drivers = _build_driver_map(results, total_race_laps=71)
    classification = _build_race_classification(results, laps, total_race_laps=71)

    assert drivers["3"]["is_dnf"] is True
    assert drivers["3"]["status"] == "Retired"
    assert [entry["code"] for entry in classification] == ["NOR", "VER"]
    assert classification[1]["is_dnf"] is True
    assert classification[1]["gap"] == "DNF"
    assert classification[1]["total_time"] == 94.0

def test_lap_one_dnf_summary_uses_classified_teammate_or_winner_benchmark() -> None:
    results = pd.DataFrame(
        [
            {"Position": 1, "DriverNumber": 4, "Abbreviation": "NOR", "TeamName": "McLaren", "Status": "Finished", "Laps": 71, "Time": pd.Timedelta(seconds=6390), "TotalTime": pd.Timedelta(seconds=6390)},
            {"Position": 2, "DriverNumber": 81, "Abbreviation": "PIA", "TeamName": "McLaren", "Status": "Finished", "Laps": 71, "Time": pd.Timedelta(seconds=2), "TotalTime": pd.NaT},
            {"Position": pd.NA, "DriverNumber": 1, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Status": "Retired", "Laps": 1, "Time": pd.Timedelta(seconds=4888.512), "TotalTime": pd.Timedelta(seconds=4888.512)},
        ]
    )
    lap_rows = []
    for driver_number, count in (("4", 71), ("81", 71), ("1", 1)):
        for lap in range(1, count + 1):
            lap_rows.append({
                "DriverNumber": driver_number,
                "Stint": 1,
                "Compound": "MEDIUM",
                "LapNumber": lap,
                "LapTime": pd.Timedelta(seconds=90),
                "TrackStatus": "GREEN",
            })
    laps = pd.DataFrame(lap_rows)

    summary = _build_driver_race_summary(results, laps, total_race_laps=71)
    verstappen = next(driver for driver in summary if driver["driver_number"] == 1)

    assert verstappen["is_dnf"] is True
    assert verstappen["status"] == "DNF"
    assert verstappen["dnf_lap"] == 1
    assert verstappen["total_time_seconds"] == 90.0
    assert verstappen["driver_clean_race_time_seconds"] == 6390.0

def test_compound_allocation_rules_keep_fia_rule_and_warn_on_extra_hard_stints() -> None:
    backend_main._validate_strategy_compound_rules("INTERMEDIATE", [], is_wet_track=True)

    with pytest.raises(ValueError, match="At least two distinct dry compounds"):
        backend_main._validate_strategy_compound_rules("MEDIUM", [], is_wet_track=False)

    warnings = backend_main._validate_strategy_compound_rules(
        "MEDIUM",
        [{"lap": 20, "compound": "HARD"}, {"lap": 40, "compound": "HARD"}, {"lap": 60, "compound": "HARD"}],
        is_wet_track=False,
    )
    assert warnings == [
        "Uses >2 HARD stints (3 total; requires scrubbed set or pit-lane drive-through)."
    ]

    strategy = backend_main.StrategySubmission(
        driver_number=1,
        starting_compound="MEDIUM",
        pit_stops=[
            {"lap": 20, "compound": "HARD"},
            {"lap": 40, "compound": "HARD"},
            {"lap": 60, "compound": "HARD"},
        ],
    )
    assert len(strategy.pit_stops) == 3


def test_wet_compound_strategy_waives_dry_compound_minimum() -> None:
    strategy = backend_main.StrategySubmission(
        driver_number=1,
        starting_compound="INTERMEDIATE",
        pit_stops=[
            {"lap": 15, "compound": "INTERMEDIATE"},
            {"lap": 32, "compound": "MEDIUM"},
        ],
    )
    assert strategy.starting_compound == "INTERMEDIATE"

    with pytest.raises(ValueError, match="At least two distinct dry compounds"):
        backend_main.StrategySubmission(
            driver_number=1,
            starting_compound="MEDIUM",
            pit_stops=[{"lap": 20, "compound": "MEDIUM"}],
        )


def test_driver_lap_baseline_covers_missing_laps_and_marks_pit_events() -> None:
    laps = pd.DataFrame([
        {
            "LapNumber": 1,
            "LapTime": pd.Timedelta(seconds=91),
            "Compound": "INTERMEDIATE",
            "TyreLife": 1,
            "PitInTime": pd.NaT,
            "PitOutTime": pd.NaT,
            "Stint": 1,
        },
        {
            "LapNumber": 3,
            "LapTime": pd.NaT,
            "Compound": "MEDIUM",
            "TyreLife": 1,
            "PitInTime": pd.Timedelta(seconds=200),
            "PitOutTime": pd.NaT,
            "Stint": 2,
        },
    ])
    baseline = _extract_driver_lap_baseline(laps, total_laps=4)

    assert [row["lap"] for row in baseline] == [1, 2, 3, 4]
    assert baseline[1]["actual_lap_time"] == 91
    assert baseline[2]["is_pit_in"] is True
    assert baseline[2]["actual_compound"] == "MEDIUM"
    assert baseline[3]["actual_lap_time"] == 91


def test_driver_lap_baseline_uses_lap_start_intervals_for_missing_lap_times() -> None:
    laps = pd.DataFrame([
        {
            "LapNumber": 1,
            "LapTime": pd.Timedelta("90s"),
            "LapStartTime": pd.Timedelta("0s"),
            "Compound": "MEDIUM",
            "TyreLife": 1,
        },
        {
            "LapNumber": 2,
            "LapTime": pd.NaT,
            "LapStartTime": pd.Timedelta("90s"),
            "Compound": "MEDIUM",
            "TyreLife": 2,
        },
        {
            "LapNumber": 3,
            "LapTime": pd.Timedelta("90s"),
            "LapStartTime": pd.Timedelta("240s"),
            "Compound": "MEDIUM",
            "TyreLife": 3,
        },
    ])

    baseline = _extract_driver_lap_baseline(laps, total_laps=3)

    assert baseline[1]["actual_lap_time"] == pytest.approx(150.0)


def test_field_and_rival_clocks_share_lap_time_imputation() -> None:
    baselines = {
        "1": [
            {"actual_lap_time": 90.0},
            {"actual_lap_time": float("nan")},
            {"actual_lap_time": 90.0},
        ],
        "2": [
            {"actual_lap_time": 95.0},
            {"actual_lap_time": 150.0},
            {"actual_lap_time": 95.0},
        ],
    }

    field_times = build_field_cum_times_by_lap(
        baselines,
        total_laps=3,
        field_actual_times={"1": 330.0, "2": 340.0},
        target_driver_number=1,
    )
    rival_data = build_rival_traffic_data(
        baselines,
        {"1": "TGT", "2": "RIV"},
        total_laps=3,
        field_actual_times={"1": 330.0, "2": 340.0},
        target_driver_number=1,
    )

    assert [times[0] for times in field_times] == pytest.approx([95.0, 245.0, 340.0])
    assert rival_data["RIV"]["rival_cum_time"] == pytest.approx([95.0, 245.0, 340.0])


def test_lapped_rivals_stop_accumulating_after_their_completed_laps() -> None:
    baselines = {
        "1": [{"actual_lap_time": 90.0} for _ in range(4)],
        "2": [{"actual_lap_time": 91.0} for _ in range(4)],
    }
    completed_laps = {"1": 4, "2": 2}

    field_times = build_field_cum_times_by_lap(
        baselines,
        total_laps=4,
        field_actual_times={"1": 360.0, "2": 182.0},
        target_driver_number=1,
        driver_laps_completed=completed_laps,
    )
    rival_data = build_rival_traffic_data(
        baselines,
        {"1": "TGT", "2": "LAP"},
        total_laps=4,
        field_actual_times={"1": 360.0, "2": 182.0},
        target_driver_number=1,
        driver_laps_completed=completed_laps,
    )

    assert [len(times) for times in field_times] == [1, 1, 0, 0]
    assert rival_data["LAP"]["active_laps"] == 2
    assert rival_data["LAP"]["rival_cum_time"] == pytest.approx([91.0, 182.0, 182.0, 182.0])


@pytest.mark.parametrize(
    ("circuit", "total_laps"),
    [
        ("Bahrain Grand Prix", 57),
        ("Monaco Grand Prix", 78),
        ("Belgian Grand Prix", 44),
    ],
)
def test_exact_lap_strategy_reconstructs_benchmark(circuit: str, total_laps: int) -> None:
    first_stop = max(10, total_laps // 3)
    second_stop = max(first_stop + 5, (total_laps * 2) // 3)
    stops = [
        {"lap": first_stop, "compound": "MEDIUM"},
        {"lap": second_stop, "compound": "HARD"},
    ]
    baseline = []
    actual_compound = "SOFT"
    stint_age = 0
    for lap in range(1, total_laps + 1):
        if lap == first_stop + 1:
            actual_compound = "MEDIUM"
            stint_age = 0
        elif lap == second_stop + 1:
            actual_compound = "HARD"
            stint_age = 0
        stint_age += 1
        baseline.append({
            "lap": lap,
            "actual_lap_time": 90.0 + ((lap % 5) * 0.1),
            "actual_compound": actual_compound,
            "actual_tyre_age": stint_age,
            "is_pit_in": lap in {first_stop, second_stop},
            "is_pit_out": lap in {first_stop + 1, second_stop + 1},
            "actual_stint_id": 1 if lap <= first_stop else 2 if lap <= second_stop else 3,
        })
    benchmark = sum(row["actual_lap_time"] for row in baseline) + 35.0
    track_status_by_lap = ["GREEN"] * total_laps
    track_status_by_lap[0] = "RED_FLAG"
    track_status_by_lap[first_stop - 1] = "SC"
    track_status_by_lap[second_stop - 1] = "VSC"
    result = simulate_race_strategy(
        grand_prix=circuit,
        driver_actual_time_s=benchmark,
        starting_compound="SOFT",
        pit_stops=stops,
        driver_actual_stops=2,
        driver_actual_pit_stops=stops,
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        green_flag_pit_loss_seconds=30.0,
        track_status_by_lap=track_status_by_lap,
    )

    assert result["exact_strategy_match"] is True
    assert abs(result["total_net_delta"]) < 0.05
    assert len(result["lap_breakdown"]) == total_laps
    assert result["track_status_by_lap"] == track_status_by_lap
    assert result["pit_loss_applied"] == [
        {
            "lap": first_stop,
            "track_status": "SC",
            "green_flag_pit_loss_seconds": 30.0,
            "pit_loss_seconds": 15.6,
        },
        {
            "lap": second_stop,
            "track_status": "VSC",
            "green_flag_pit_loss_seconds": 30.0,
            "pit_loss_seconds": 18.6,
        },
    ]
    assert {"sim_time", "actual_time", "cum_delta", "compound", "tyre_age", "cliff_penalty", "surface_penalty"} <= result["lap_breakdown"][0].keys()


def test_sc_restart_bunches_shifted_stop_and_exact_strategy_stays_zero() -> None:
    total_laps = 57
    actual_stop_lap = 32
    baseline = []
    for lap in range(1, total_laps + 1):
        on_hard = lap > actual_stop_lap
        baseline.append({
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "HARD" if on_hard else "SOFT",
            "actual_tyre_age": lap - actual_stop_lap if on_hard else lap,
            "is_pit_in": lap == actual_stop_lap,
            "is_pit_out": lap == actual_stop_lap + 1,
            "actual_stint_id": 2 if on_hard else 1,
        })

    field_cum_times = [
        sorted([89.7 * lap, 89.95 * lap, 91.4 * lap])
        for lap in range(1, total_laps + 1)
    ]
    assert all(times == sorted(times) for times in field_cum_times)
    statuses = ["GREEN"] * total_laps
    statuses[31:35] = ["SC"] * 4
    common = {
        "grand_prix": "Bahrain Grand Prix",
        "driver_actual_time_s": 78.0 * total_laps,
        "starting_compound": "SOFT",
        "driver_actual_stops": 1,
        "driver_actual_pit_stops": [{"lap": actual_stop_lap, "compound": "HARD"}],
        "driver_lap_baseline": baseline,
        "total_laps_override": total_laps,
        "green_flag_pit_loss_seconds": 24.5,
        "track_status_by_lap": statuses,
        "field_cum_times_by_lap": field_cum_times,
    }

    exact = simulate_race_strategy(
        **common,
        pit_stops=[{"lap": actual_stop_lap, "compound": "HARD"}],
    )
    shifted = simulate_race_strategy(
        **common,
        pit_stops=[{"lap": actual_stop_lap - 1, "compound": "HARD"}],
    )

    assert abs(exact["delta_seconds"]) < 0.05
    assert shifted["lap_breakdown"][34]["track_status"] == "SC"
    assert abs(shifted["lap_breakdown"][34]["safety_car_spacing_adjustment_seconds"]) > 0.0
    bunched_cumulative_time = (
        90.0 * 35 + shifted["lap_breakdown"][34]["cum_delta"]
    )
    assert bunched_cumulative_time == pytest.approx(field_cum_times[34][1] + 0.8)
    raw_pit_loss_difference = 24.5 * (1.0 - 0.52)
    assert abs(shifted["delta_seconds"]) < raw_pit_loss_difference
    assert shifted["delta_seconds"] < raw_pit_loss_difference - 4.0


@pytest.mark.parametrize(
    ("neutralization", "expected_spacing"),
    [("SC", 0.8), ("RED_FLAG", 0.3)],
)
def test_neutralization_restart_compresses_leader_gap_to_p2(
    neutralization: str,
    expected_spacing: float,
) -> None:
    total_laps = 12
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "SOFT",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    field_cum_times = [[100.0 * lap, 110.0 * lap] for lap in range(1, total_laps + 1)]
    statuses = ["GREEN"] * total_laps
    statuses[4:6] = [neutralization] * 2
    result = simulate_race_strategy(
        grand_prix="Monaco Grand Prix",
        driver_actual_time_s=90.0 * total_laps,
        starting_compound="SOFT",
        pit_stops=[{"lap": 3, "compound": "MEDIUM"}],
        driver_actual_stops=0,
        driver_actual_pit_stops=[],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        green_flag_pit_loss_seconds=21.0,
        track_status_by_lap=statuses,
        field_cum_times_by_lap=field_cum_times,
    )

    restart = result["lap_breakdown"][5]
    simulated_cumulative_time = sum(row["sim_time"] for row in result["lap_breakdown"][:6])

    assert restart["track_status"] == neutralization
    assert restart["safety_car_spacing_adjustment_seconds"] > 0
    assert simulated_cumulative_time == pytest.approx(field_cum_times[5][0] - expected_spacing)


def test_sc_restart_cannot_exceed_pre_neutralization_gap_to_car_ahead() -> None:
    total_laps = 20
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 150.0 if lap == 8 else 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    rival_data = {
        "AHEAD": {
            "driver_number": 2,
            "rival_lap_time": [90.0] * total_laps,
            "rival_cum_time": [90.0 * lap - 5.0 for lap in range(1, total_laps + 1)],
            "is_pitting": [False] * total_laps,
            "active_laps": total_laps,
        }
    }
    statuses = ["GREEN"] * total_laps
    statuses[4:10] = ["SC"] * 6
    result = simulate_race_strategy(
        grand_prix="Japanese Grand Prix",
        driver_actual_time_s=1860.0,
        starting_compound="HARD",
        pit_stops=[],
        driver_actual_stops=0,
        driver_actual_pit_stops=[],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        green_flag_pit_loss_seconds=28.0,
        track_status_by_lap=statuses,
        rival_traffic_data=rival_data,
    )

    start_clock = sum(row["actual_time"] for row in result["lap_breakdown"][:4])
    start_simulated_clock = start_clock + sum(
        row["sim_time"] - row["actual_time"]
        for row in result["lap_breakdown"][:4]
    )
    pre_sc_gap = start_simulated_clock - rival_data["AHEAD"]["rival_cum_time"][3]
    restart = result["lap_breakdown"][9]
    end_simulated_clock = sum(row["sim_time"] for row in result["lap_breakdown"][:10])

    assert restart["safety_car_spacing_adjustment_seconds"] >= -(pre_sc_gap - 0.8) - 0.001
    assert end_simulated_clock >= rival_data["AHEAD"]["rival_cum_time"][9]


@pytest.mark.parametrize(
    "neutralization",
    ["SC", "RED_FLAG"],
)
def test_neutralization_restart_keeps_lapped_driver_at_back_after_multiple_pit_stops(
    neutralization: str,
) -> None:
    total_laps = 30
    baseline = []
    for lap in range(1, total_laps + 1):
        if lap <= 8:
            compound, tyre_age, stint_id = "SOFT", lap, 1
        elif lap <= 16:
            compound, tyre_age, stint_id = "MEDIUM", lap - 8, 2
        else:
            compound, tyre_age, stint_id = "HARD", lap - 16, 3
        baseline.append({
            "lap": lap,
            "actual_lap_time": 78.0,
            "actual_compound": compound,
            "actual_tyre_age": tyre_age,
            "is_pit_in": lap in {8, 16},
            "is_pit_out": lap in {9, 17},
            "actual_stint_id": stint_id,
        })
    rival_data = {
        f"R{position}": {
            "driver_number": position,
            "rival_lap_time": [78.0] * total_laps,
            "rival_cum_time": [
                78.0 * lap + position * 0.5
                for lap in range(1, total_laps + 1)
            ],
            "is_pitting": [False] * total_laps,
            "active_laps": total_laps,
        }
        for position in range(1, 20)
    }
    statuses = ["GREEN"] * total_laps
    statuses[19:23] = [neutralization] * 4
    common = {
        "grand_prix": "Bahrain Grand Prix",
        "driver_actual_time_s": sum(row["actual_lap_time"] for row in baseline),
        "starting_compound": "SOFT",
        "driver_actual_stops": 2,
        "driver_actual_stints": [
            {"start_lap": 1, "end_lap": 8, "compound": "SOFT"},
            {"start_lap": 9, "end_lap": 16, "compound": "MEDIUM"},
            {"start_lap": 17, "end_lap": 30, "compound": "HARD"},
        ],
        "driver_actual_pit_stops": [
            {"lap": 8, "compound": "MEDIUM"},
            {"lap": 16, "compound": "HARD"},
        ],
        "driver_lap_baseline": baseline,
        "total_laps_override": total_laps,
        "green_flag_pit_loss_seconds": 24.5,
        "track_status_by_lap": statuses,
        "rival_traffic_data": rival_data,
    }

    actual_stops = [
        {"lap": 8, "compound": "MEDIUM"},
        {"lap": 16, "compound": "HARD"},
    ]
    exact = simulate_race_strategy(**common, pit_stops=actual_stops)
    rival_times_at_restart = [
        rival["rival_cum_time"][22] for rival in rival_data.values()
    ]
    assert abs(exact["delta_seconds"]) < 0.05
    stop_scenarios = [
        [
            {"lap": 3, "compound": "SOFT"},
            {"lap": 6, "compound": "SOFT"},
            {"lap": 8, "compound": "MEDIUM"},
            {"lap": 11, "compound": "MEDIUM"},
            {"lap": 14, "compound": "MEDIUM"},
            {"lap": 16, "compound": "HARD"},
        ],
        [
            {"lap": 3, "compound": "SOFT"},
            {"lap": 5, "compound": "SOFT"},
            {"lap": 6, "compound": "SOFT"},
            {"lap": 8, "compound": "MEDIUM"},
            {"lap": 11, "compound": "MEDIUM"},
            {"lap": 13, "compound": "MEDIUM"},
            {"lap": 14, "compound": "MEDIUM"},
            {"lap": 16, "compound": "HARD"},
        ],
    ]
    for pit_stops in stop_scenarios:
        result = simulate_race_strategy(**common, pit_stops=pit_stops)
        restart = result["lap_breakdown"][22]
        simulated_time_at_restart = 78.0 * 23 + restart["cum_delta"]
        simulated_position = 1 + sum(
            rival_time < simulated_time_at_restart
            for rival_time in rival_times_at_restart
        )

        assert result["median_green_lap_time_seconds"] == pytest.approx(78.0)
        assert result["delta_seconds"] > 75.0
        assert simulated_position == 20
        assert simulated_time_at_restart - min(rival_times_at_restart) >= 0.95 * 78.0
        assert result["lap_breakdown"][19]["lap_down_at_neutralization_start"] is True
        assert restart["lap_down_at_neutralization_end"] is True
        assert restart["safety_car_spacing_adjustment_seconds"] == 0.0


def test_green_lap_median_excludes_lap_one_pit_and_neutralized_laps() -> None:
    lap_times = [120.0, 90.0, 90.0, 130.0, 130.0, 80.0, 100.0, 80.0]
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": lap_time,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "is_pit_in": lap == 2,
            "is_pit_out": lap == 3,
            "actual_stint_id": 1 if lap <= 2 else 2,
        }
        for lap, lap_time in enumerate(lap_times, start=1)
    ]
    statuses = ["GREEN"] * len(baseline)
    statuses[3:5] = ["SC", "SC"]

    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=sum(lap_times),
        starting_compound="MEDIUM",
        pit_stops=[{"lap": 2, "compound": "MEDIUM"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": 2, "compound": "MEDIUM"}],
        driver_lap_baseline=baseline,
        total_laps_override=len(baseline),
        track_status_by_lap=statuses,
    )

    assert result["median_green_lap_time_seconds"] == pytest.approx(80.0)
    assert abs(result["delta_seconds"]) < 0.05


@pytest.mark.parametrize(
    ("neutralization", "spacing"),
    [("SC", 0.8), ("RED_FLAG", 0.3)],
)
def test_neutralization_catchup_is_capped_by_block_length(
    neutralization: str,
    spacing: float,
) -> None:
    total_laps = 12
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    rival_data = {
        f"R{position}": {
            "driver_number": position,
            "rival_lap_time": [90.0] * total_laps,
            "rival_cum_time": [
                90.0 * lap + position * 0.5
                for lap in range(1, total_laps + 1)
            ],
            "is_pitting": [False] * total_laps,
            "active_laps": total_laps,
        }
        for position in range(1, 20)
    }
    statuses = ["GREEN"] * total_laps
    statuses[4:6] = [neutralization] * 2
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=90.0 * total_laps,
        starting_compound="MEDIUM",
        pit_stops=[
            {"lap": 2, "compound": "MEDIUM"},
            {"lap": 3, "compound": "MEDIUM"},
        ],
        driver_actual_stops=0,
        driver_actual_pit_stops=[],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        green_flag_pit_loss_seconds=24.5,
        track_status_by_lap=statuses,
        rival_traffic_data=rival_data,
    )

    restart = result["lap_breakdown"][5]
    assert result["median_green_lap_time_seconds"] == pytest.approx(90.0)
    assert abs(restart["safety_car_spacing_adjustment_seconds"]) <= 2 * 12.0
    assert restart["safety_car_spacing_adjustment_seconds"] == pytest.approx(-24.0)


def test_field_cumulative_times_are_sorted_and_exclude_target_driver() -> None:
    baselines = {
        "1": [{"actual_lap_time": 92.0}, {"actual_lap_time": 92.0}],
        "2": [{"actual_lap_time": 90.0}, {"actual_lap_time": 90.0}],
        "3": [{"actual_lap_time": 91.0}, {"actual_lap_time": 91.0}],
        "4": [{"actual_lap_time": 88.0}, {"actual_lap_time": 88.0}],
    }

    field_times = build_field_cum_times_by_lap(
        baselines,
        total_laps=2,
        field_actual_times={"1": 184.0, "2": 180.0, "3": 182.0},
        target_driver_number=2,
    )

    assert field_times == [[91.0, 92.0], [182.0, 184.0]]


def test_cached_session_backfills_field_cumulative_times() -> None:
    cached_model = {
        "total_laps": 2,
        "target_driver_number": 2,
        "driver_lap_baselines": {
            "1": [{"actual_lap_time": 92.0}, {"actual_lap_time": 92.0}],
            "2": [{"actual_lap_time": 90.0}, {"actual_lap_time": 90.0}],
            "3": [{"actual_lap_time": 91.0}, {"actual_lap_time": 91.0}],
        },
        "race_summary": [
            {"driver_number": 1, "total_time_seconds": 184.0, "is_dnf": False},
            {"driver_number": 2, "total_time_seconds": 180.0, "is_dnf": False},
            {"driver_number": 3, "total_time_seconds": 182.0, "is_dnf": False},
        ],
    }

    backend_main._ensure_field_cum_times_by_lap(cached_model)

    assert cached_model["field_cum_times_by_lap"] == [[91.0, 92.0], [182.0, 184.0]]
    assert cached_model["field_cum_times_target_driver_number"] == 2


def test_rival_traffic_matrix_has_lap_times_cumulative_times_and_pit_flags() -> None:
    baselines = {
        str(number): [
            {
                "actual_lap_time": 90.0 + number / 100,
                "is_pit_in": lap == 2 and number == 3,
                "is_pit_out": lap == 3 and number == 3,
            }
            for lap in range(1, 4)
        ]
        for number in range(1, 21)
    }
    actual_times = {number: sum(row["actual_lap_time"] for row in rows) for number, rows in baselines.items() if number != "20"}
    codes = {str(number): f"D{number}" for number in range(1, 21)}

    rivals = build_rival_traffic_data(
        baselines,
        codes,
        3,
        actual_times,
        target_driver_number=1,
        driver_laps_completed={"20": 2},
    )

    assert len(rivals) == 19
    assert "D1" not in rivals
    assert rivals["D20"]["active_laps"] == 2
    assert rivals["D20"]["rival_cum_time"][2] == pytest.approx(rivals["D20"]["rival_cum_time"][1])
    assert rivals["D3"]["rival_lap_time"] == pytest.approx([90.03, 90.03, 90.03])
    assert rivals["D3"]["rival_cum_time"] == pytest.approx([90.03, 180.06, 270.09])
    assert rivals["D3"]["is_pitting"] == [False, True, True]


def test_session_physics_calibration_fits_bounded_dry_tyre_parameters() -> None:
    total_laps = 60
    sequence = ("SOFT", "MEDIUM", "HARD")
    offsets = {"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.8}
    slopes = {"SOFT": 0.12, "MEDIUM": 0.08, "HARD": 0.05}
    rows = []
    for driver_index in range(4):
        for lap in range(1, total_laps + 1):
            stint_index = (lap - 1) // 15
            compound = sequence[(stint_index + driver_index) % len(sequence)]
            age = (lap - 1) % 15
            driver_intercept = driver_index * 5.0
            cliff = max(0.0, age - 8)
            lap_time = (
                90.0
                + driver_intercept
                - 0.02 * lap
                + offsets[compound]
                + slopes[compound] * age
                + 0.02 * cliff**2
                + 0.033 * (total_laps - lap)
            )
            rows.append({
                "DriverNumber": str(driver_index + 1),
                "LapNumber": lap,
                "LapTime": pd.to_timedelta(lap_time, unit="s"),
                "Compound": compound,
                "TyreLife": age + 1,
                "Stint": stint_index + 1,
                "TrackStatus": "1",
                "PitInTime": pd.NaT,
                "PitOutTime": pd.NaT,
            })
    session = SimpleNamespace(
        event={"EventName": "Synthetic Grand Prix"},
        total_laps=total_laps,
        laps=pd.DataFrame(rows),
    )
    compound_config = {
        compound: {"max_useful_life": 8, "cliff_lap": 8}
        for compound in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
    }

    calibration = calibrate_session_physics(
        session,
        {
            "year": 2099,
            "grand_prix": "Synthetic Grand Prix",
            "lap_length_km": 5.4,
            "total_laps": total_laps,
        },
        compound_config,
    )
    cached = calibrate_session_physics(
        session,
        {
            "year": 2099,
            "grand_prix": "Synthetic Grand Prix",
            "lap_length_km": 5.4,
            "total_laps": total_laps,
        },
        compound_config,
    )

    assert calibration["quality"] == "HIGH"
    assert calibration["sample_count"] > 150
    assert all(calibration["clean_lap_counts"][compound] >= 25 for compound in ("SOFT", "MEDIUM", "HARD"))
    assert calibration["compound_offsets"]["SOFT"] <= calibration["compound_offsets"]["MEDIUM"]
    assert calibration["compound_offsets"]["MEDIUM"] <= calibration["compound_offsets"]["HARD"]
    assert -2.5 <= calibration["compound_offsets"]["SOFT"] <= 0.0
    assert calibration["compound_offsets"]["MEDIUM"] == 0.0
    assert 0.0 <= calibration["compound_offsets"]["HARD"] <= 2.5
    assert all(0.015 <= calibration["k1"][compound] <= 0.25 for compound in ("SOFT", "MEDIUM", "HARD"))
    assert all(0.010 <= calibration["k2"][compound] <= 0.15 for compound in ("SOFT", "MEDIUM", "HARD"))
    assert 0.0 <= calibration["beta_evo"] <= 0.045
    calibration["compound_offsets"]["SOFT"] = 999.0
    assert cached["compound_offsets"]["SOFT"] != 999.0


def test_calibration_centers_compound_offsets_when_medium_has_no_samples(monkeypatch) -> None:
    total_laps = 61
    rows = []
    for lap in range(1, total_laps + 1):
        compound = "SOFT" if lap <= 31 else "HARD"
        rows.append({
            "DriverNumber": "1",
            "LapNumber": lap,
            "LapTime": pd.to_timedelta(90.0 + lap / 100, unit="s"),
            "Compound": compound,
            "TyreLife": lap if compound == "SOFT" else lap - 31,
            "Stint": 1 if compound == "SOFT" else 2,
            "TrackStatus": "1",
            "PitInTime": pd.NaT,
            "PitOutTime": pd.NaT,
        })
    session = SimpleNamespace(
        event={"EventName": "No Medium Grand Prix"},
        total_laps=total_laps,
        laps=pd.DataFrame(rows),
    )
    compound_config = {
        compound: {"max_useful_life": 25, "cliff_lap": 25}
        for compound in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
    }

    def fitted_parameters(*args):
        return (
            {"SOFT": 48.0, "MEDIUM": 0.0, "HARD": 49.0},
            {"SOFT": 0.08, "MEDIUM": 0.06, "HARD": 0.04},
            {"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
            0.02,
            0.2,
        )

    monkeypatch.setattr("engine.calibration._fit_joint_model", fitted_parameters)
    calibrated = calibrate_session_physics(
        session,
        {
            "year": 2098,
            "grand_prix": "No Medium Grand Prix",
            "lap_length_km": 5.4,
            "total_laps": total_laps,
        },
        compound_config,
    )

    offsets = calibrated["compound_offsets"]
    assert calibrated["clean_lap_counts"]["MEDIUM"] == 0
    assert offsets["SOFT"] == pytest.approx(-0.5)
    assert offsets["MEDIUM"] == 0.0
    assert offsets["HARD"] == pytest.approx(0.5)


def test_calibrated_physics_are_used_by_active_residual_simulator() -> None:
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "actual_stint_id": 1,
            "is_pit_in": False,
            "is_pit_out": False,
        }
        for lap in range(1, 4)
    ]
    arguments = {
        "grand_prix": "Monaco Grand Prix",
        "driver_actual_time_s": 270.0,
        "starting_compound": "SOFT",
        "pit_stops": [],
        "driver_actual_stints": [{"start_lap": 1, "end_lap": 3, "compound": "MEDIUM"}],
        "driver_actual_pit_stops": [],
        "driver_actual_stops": 0,
        "driver_lap_baseline": baseline,
        "total_laps_override": 3,
    }

    default_result = simulate_race_strategy(**arguments)
    calibrated_result = simulate_race_strategy(
        **arguments,
        calibrated_physics={
            "compound_offsets": {
                "SOFT": -2.0,
                "MEDIUM": 0.0,
                "HARD": 0.55,
                "INTERMEDIATE": 4.0,
                "WET": 9.0,
            },
            "k1": {"SOFT": 0.1, "MEDIUM": 0.08, "HARD": 0.05},
            "k2": {"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
            "beta_evo": 0.02,
            "beta_fuel": 0.033,
        },
    )

    assert calibrated_result["lap_breakdown"][0]["strategy_physics_delta_seconds"] < (
        default_result["lap_breakdown"][0]["strategy_physics_delta_seconds"] - 1.0
    )


def test_cached_session_backfills_rival_traffic_and_preserves_retirement_lap() -> None:
    cached_model = {
        "total_laps": 3,
        "target_driver_number": 1,
        "driver_lap_baselines": {
            "1": [{"actual_lap_time": 90.0}] * 3,
            "2": [{"actual_lap_time": 91.0}] * 3,
            "3": [{"actual_lap_time": 92.0} for _ in range(3)],
            "4": [{"actual_lap_time": 93.0} for _ in range(3)],
        },
        "race_summary": [
            {"driver_number": 1, "total_time_seconds": 270.0, "laps_completed": 3, "is_dnf": False},
            {"driver_number": 2, "total_time_seconds": 182.0, "dnf_lap": 2, "is_dnf": True},
            {"driver_number": 3, "total_time_seconds": 276.0, "laps_completed": 3, "is_dnf": False},
            {"driver_number": 4, "total_time_seconds": 186.0, "status": "Lapped", "is_dnf": False},
        ],
        "baseline_classification": [
            {"driver_number": 1, "laps_completed": 3},
            {"driver_number": 2, "laps_completed": 2},
            {"driver_number": 3, "laps_completed": 3},
            {"driver_number": 4, "laps_completed": 2},
        ],
        "drivers": {
            "1": {"driver_name": "TGT"},
            "2": {"driver_name": "RET"},
            "3": {"driver_name": "RIV"},
            "4": {"driver_name": "LAP"},
        },
        "rival_traffic_data": {},
        "rival_traffic_target_driver_number": 1,
    }

    backend_main._ensure_rival_traffic_data(cached_model, 1)

    assert set(cached_model["rival_traffic_data"]) == {"RET", "RIV", "LAP"}
    assert cached_model["rival_traffic_data"]["RET"]["active_laps"] == 2
    assert cached_model["rival_traffic_data"]["LAP"]["active_laps"] == 2
    assert cached_model["rival_traffic_data"]["LAP"]["rival_cum_time"][2] == pytest.approx(
        cached_model["rival_traffic_data"]["LAP"]["rival_cum_time"][1]
    )
    assert cached_model["rival_traffic_data"]["RET"]["rival_cum_time"][2] == pytest.approx(
        cached_model["rival_traffic_data"]["RET"]["rival_cum_time"][1]
    )

    cached_model["driver_lap_baselines"]["3"][1]["is_pit_out"] = True
    cached_model["rival_traffic_data"]["RIV"]["is_pitting"] = [False, False, False]
    backend_main._ensure_rival_traffic_data(cached_model, 1)
    assert cached_model["rival_traffic_data"]["RIV"]["is_pitting"] == [False, True, False]


def test_residual_traffic_state_machine_detects_dirty_air_and_drs_eligibility() -> None:
    total_laps = 5
    baseline = []
    for lap in range(1, total_laps + 1):
        baseline.append({
            "lap": lap,
            "actual_lap_time": [90.5, 89.5, 90.0, 90.0, 90.0][lap - 1],
            "actual_compound": "SOFT" if lap <= 4 else "HARD",
            "actual_tyre_age": lap if lap <= 4 else 1,
            "is_pit_in": lap == 4,
            "is_pit_out": lap == 5,
            "actual_stint_id": 1 if lap <= 4 else 2,
        })
    rival_laps = [89.5, 89.9, 91.0, 89.5, 89.5]
    rival_cumulative = []
    running = 0.0
    for lap_time in rival_laps:
        running += lap_time
        rival_cumulative.append(running)

    exact = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=sum(row["actual_lap_time"] for row in baseline),
        starting_compound="SOFT",
        pit_stops=[{"lap": 4, "compound": "HARD"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": 4, "compound": "HARD"}],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        rival_traffic_data={
            "RIV": {
                "driver_number": 2,
                "rival_lap_time": rival_laps,
                "rival_cum_time": rival_cumulative,
                "is_pitting": [False, False, False, False, False],
            }
        },
    )
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=sum(row["actual_lap_time"] for row in baseline),
        starting_compound="SOFT",
        pit_stops=[{"lap": 4, "compound": "MEDIUM"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": 4, "compound": "HARD"}],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        rival_traffic_data={
            "RIV": {
                "driver_number": 2,
                "rival_lap_time": rival_laps,
                "rival_cum_time": rival_cumulative,
                "is_pitting": [False, False, False, False, False],
            }
        },
    )

    assert exact["exact_strategy_match"] is True
    assert abs(exact["delta_seconds"]) < 0.05
    assert exact["laps_in_traffic"] >= 1
    assert exact["overtakes_completed"] == 0
    assert exact["dirty_air_loss_seconds"] >= 0.3
    assert result["exact_strategy_match"] is False
    assert result["lap_breakdown"][1]["gap_start_seconds"] == pytest.approx(1.0)
    assert result["lap_breakdown"][1]["dirty_air_loss_seconds"] == pytest.approx(0.3)
    assert result["lap_breakdown"][2]["drs_eligible"] is True, result["lap_breakdown"][2]
    assert result["lap_breakdown"][2]["traffic_blocked"] is False
    assert result["lap_breakdown"][2]["overtake_completed"] is False
    assert result["laps_in_traffic"] >= 1
    assert result["time_lost_in_traffic"] >= 0.3


def test_street_circuit_p_pass_gate_blocks_insufficient_pace_advantage() -> None:
    total_laps = 3
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    rival_laps = [89.5, 91.0, 90.0]
    rival_cumulative = [sum(rival_laps[:lap]) for lap in range(1, total_laps + 1)]

    result = simulate_race_strategy(
        grand_prix="Monaco Grand Prix",
        driver_actual_time_s=270.0,
        starting_compound="SOFT",
        pit_stops=[],
        driver_actual_stops=0,
        driver_actual_pit_stops=[],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        rival_traffic_data={
            "RIV": {
                "driver_number": 2,
                "rival_lap_time": rival_laps,
                "rival_cum_time": rival_cumulative,
                "is_pitting": [False] * total_laps,
            }
        },
    )

    assert result["overtakes_blocked"] >= 1
    assert result["lap_breakdown"][1]["traffic_blocked"] is True
    assert result["lap_breakdown"][1]["blocked_by"] == "RIV"
    assert (
        sum(row["actual_time"] for row in result["lap_breakdown"][:2])
        + result["lap_breakdown"][1]["cum_delta"]
        == pytest.approx(rival_cumulative[1] + 0.45)
    )


def test_traffic_overtake_passes_at_most_one_car_from_a_bunched_train_per_lap() -> None:
    total_laps = 3
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    rival_data = {
        f"R{position}": {
            "driver_number": position,
            "rival_lap_time": [100.0] * total_laps,
            "rival_cum_time": [
                89.5 - 0.5 * (position - 1) + 100.0 * lap_index
                for lap_index in range(total_laps)
            ],
            "is_pitting": [False] * total_laps,
            "active_laps": total_laps,
        }
        for position in range(1, 6)
    }

    result = simulate_race_strategy(
        grand_prix="Monaco Grand Prix",
        driver_actual_time_s=90.0 * total_laps,
        starting_compound="SOFT",
        pit_stops=[],
        driver_actual_stops=0,
        driver_actual_pit_stops=[],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        rival_traffic_data=rival_data,
    )

    lap_two = result["lap_breakdown"][1]
    target_finish_time = 180.0 + lap_two["cum_delta"]
    rival_finish_times = [
        rival["rival_cum_time"][1]
        for rival in rival_data.values()
    ]
    cars_ahead_at_lap_two_end = sum(
        rival_time < target_finish_time
        for rival_time in rival_finish_times
    )

    assert lap_two["traffic_blocked"] is True
    assert lap_two["blocked_by"] == "R2"
    assert cars_ahead_at_lap_two_end == 4
    assert target_finish_time == pytest.approx(
        rival_data["R2"]["rival_cum_time"][1] + 0.45
    )


def test_one_lap_pit_shift_has_continuous_delta() -> None:
    total_laps = 57
    pit_lap = 20
    baseline = []
    for lap in range(1, total_laps + 1):
        compound = "MEDIUM" if lap <= pit_lap else "HARD"
        baseline.append({
            "lap": lap,
            "actual_lap_time": 91.0,
            "actual_compound": compound,
            "actual_tyre_age": lap if lap <= pit_lap else lap - pit_lap,
            "is_pit_in": lap == pit_lap,
            "is_pit_out": lap == pit_lap + 1,
            "actual_stint_id": 1 if lap <= pit_lap else 2,
        })
    benchmark = sum(row["actual_lap_time"] for row in baseline)

    exact = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=benchmark,
        starting_compound="MEDIUM",
        pit_stops=[{"lap": pit_lap, "compound": "HARD"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": pit_lap, "compound": "HARD"}],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        flag_windows=[{"type": "VSC", "start_lap": pit_lap, "end_lap": pit_lap + 1}],
    )
    shifted = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=benchmark,
        starting_compound="MEDIUM",
        pit_stops=[{"lap": pit_lap + 1, "compound": "HARD"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": pit_lap, "compound": "HARD"}],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        flag_windows=[{"type": "VSC", "start_lap": pit_lap, "end_lap": pit_lap + 1}],
    )

    assert abs(exact["total_net_delta"]) < 0.05
    assert shifted["net_pit_delta"] == 0.0
    for lap_index in range(pit_lap - 1):
        assert shifted["lap_breakdown"][lap_index]["sim_time"] == pytest.approx(
            exact["lap_breakdown"][lap_index]["sim_time"],
            abs=0.0001,
        )

    pit_deltas = {pit_lap: -14.0, pit_lap + 1: 14.0}
    physics_deltas = [
        row["sim_time"] - row["actual_time"] - pit_deltas.get(row["lap"], 0.0)
        for row in shifted["lap_breakdown"]
    ]
    assert max(abs(delta) for delta in physics_deltas) <= 6.0
    assert abs(shifted["total_net_delta"] - exact["total_net_delta"]) < 6.0


@pytest.mark.parametrize(
    ("circuit", "total_laps"),
    [
        ("Bahrain Grand Prix", 57),
        ("Monaco Grand Prix", 78),
        ("Belgian Grand Prix", 44),
    ],
)
def test_green_stop_shift_is_bounded_across_circuits(circuit: str, total_laps: int) -> None:
    first_stop = max(10, total_laps // 4)
    second_stop = (total_laps * 2) // 3
    actual_stints = [
        {"start_lap": 1, "end_lap": first_stop, "compound": "SOFT"},
        {"start_lap": first_stop + 1, "end_lap": second_stop, "compound": "MEDIUM"},
        {"start_lap": second_stop + 1, "end_lap": total_laps, "compound": "HARD"},
    ]
    actual_stops = [
        {"lap": first_stop, "compound": "MEDIUM"},
        {"lap": second_stop, "compound": "HARD"},
    ]
    baseline = []
    for lap in range(1, total_laps + 1):
        if lap <= first_stop:
            compound, age, stint_id = "SOFT", lap, 1
        elif lap <= second_stop:
            compound, age, stint_id = "MEDIUM", lap - first_stop, 2
        else:
            compound, age, stint_id = "HARD", lap - second_stop, 3
        baseline.append({
            "lap": lap,
            "actual_lap_time": 90.0 + (lap % 4) * 0.1,
            "actual_compound": compound,
            "actual_tyre_age": age,
            "actual_stint_id": stint_id,
            "is_pit_in": lap in {first_stop, second_stop},
            "is_pit_out": lap in {first_stop + 1, second_stop + 1},
        })
    common = {
        "grand_prix": circuit,
        "driver_actual_time_s": sum(row["actual_lap_time"] for row in baseline),
        "starting_compound": "SOFT",
        "driver_actual_stops": 2,
        "driver_actual_stints": actual_stints,
        "driver_actual_pit_stops": actual_stops,
        "driver_lap_baseline": baseline,
        "total_laps_override": total_laps,
        "track_status_by_lap": ["GREEN"] * total_laps,
    }

    exact = simulate_race_strategy(
        **common,
        pit_stops=actual_stops,
    )
    shifted = [
        simulate_race_strategy(
            **common,
            pit_stops=[
                {"lap": first_stop + shift, "compound": "MEDIUM"},
                actual_stops[1],
            ],
        )
        for shift in (-2, -1, 1, 2)
    ]

    assert abs(exact["delta_seconds"]) < 0.05
    for result in shifted:
        assert result["exact_strategy_match"] is False
        assert abs(result["delta_seconds"]) < 10.0
        assert result["overtakes_completed"] == 0


def test_rival_pit_out_lap_cannot_create_phantom_pass_or_lap_spike() -> None:
    total_laps = 8
    target_baseline = []
    for lap in range(1, total_laps + 1):
        compound, age, stint_id = ("SOFT", lap, 1) if lap <= 3 else ("MEDIUM", lap - 3, 2)
        target_baseline.append({
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": compound,
            "actual_tyre_age": age,
            "actual_stint_id": stint_id,
            "is_pit_in": lap == 3,
            "is_pit_out": lap == 4,
        })
    rival_lap_times = [89.0, 90.0, 90.0, 118.0, 90.0, 90.0, 90.0, 90.0]
    rival_cumulative = [sum(rival_lap_times[:lap]) for lap in range(1, total_laps + 1)]
    rival_data = {
        "PITOUT": {
            "driver_number": 2,
            "rival_lap_time": rival_lap_times,
            "rival_cum_time": rival_cumulative,
            "is_pitting": [False, False, False, True, False, False, False, False],
        }
    }
    common = {
        "grand_prix": "Bahrain Grand Prix",
        "driver_actual_time_s": 90.0 * total_laps,
        "starting_compound": "SOFT",
        "driver_actual_stops": 1,
        "driver_actual_stints": [
            {"start_lap": 1, "end_lap": 3, "compound": "SOFT"},
            {"start_lap": 4, "end_lap": total_laps, "compound": "MEDIUM"},
        ],
        "driver_actual_pit_stops": [{"lap": 3, "compound": "MEDIUM"}],
        "driver_lap_baseline": target_baseline,
        "total_laps_override": total_laps,
        "rival_traffic_data": rival_data,
    }

    result = simulate_race_strategy(
        **common,
        pit_stops=[{"lap": 2, "compound": "MEDIUM"}],
    )

    out_lap = result["lap_breakdown"][3]
    assert out_lap["closest_rival"] != "PITOUT"
    assert out_lap["overtake_rival"] is None
    assert result["overtakes_completed"] <= 1
    assert max(
        row["simulated_lap_time_seconds"]
        for row in result["lap_breakdown"]
        if row["lap"] not in {2, 3}
    ) < 110.0
    assert abs(result["delta_seconds"]) < 10.0


@pytest.mark.parametrize(("status", "discount"), [("SC", 0.52), ("VSC", 0.62)])
def test_moving_green_stop_into_neutralized_lap_applies_pit_loss_discount(
    status: str,
    discount: float,
) -> None:
    total_laps = 30
    actual_stop_lap = 10
    baseline = []
    for lap in range(1, total_laps + 1):
        on_soft = lap <= actual_stop_lap
        baseline.append({
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "SOFT" if on_soft else "MEDIUM",
            "actual_tyre_age": lap if on_soft else lap - actual_stop_lap,
            "actual_stint_id": 1 if on_soft else 2,
            "is_pit_in": lap == actual_stop_lap,
            "is_pit_out": lap == actual_stop_lap + 1,
        })
    statuses = ["GREEN"] * total_laps
    statuses[actual_stop_lap] = status
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=90.0 * total_laps,
        starting_compound="SOFT",
        pit_stops=[{"lap": actual_stop_lap + 1, "compound": "MEDIUM"}],
        driver_actual_stops=1,
        driver_actual_stints=[
            {"start_lap": 1, "end_lap": actual_stop_lap, "compound": "SOFT"},
            {"start_lap": actual_stop_lap + 1, "end_lap": total_laps, "compound": "MEDIUM"},
        ],
        driver_actual_pit_stops=[{"lap": actual_stop_lap, "compound": "MEDIUM"}],
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
        green_flag_pit_loss_seconds=24.5,
        track_status_by_lap=statuses,
    )

    expected_pit_delta = 24.5 * (discount - 1.0)
    assert result["net_pit_delta"] == pytest.approx(expected_pit_delta)
    modeled_stint_delta = sum(
        row["strategy_physics_delta_seconds"]
        + row["warmup_penalty_seconds"]
        + row["dirty_air_loss_seconds"]
        + row["safety_car_spacing_adjustment_seconds"]
        for row in result["lap_breakdown"]
    )
    assert result["total_net_delta"] == pytest.approx(expected_pit_delta + modeled_stint_delta, abs=0.05)
    assert -15.0 < result["total_net_delta"] < 2.0
    assert result["pit_loss_applied"][0]["track_status"] == status
    assert result["pit_loss_applied"][0]["pit_loss_seconds"] == pytest.approx(24.5 * discount)


def test_quadratic_cliff_penalty_is_calibrated_and_capped() -> None:
    assert _cliff_penalty_seconds(10.0, 0.0, 0.02) == pytest.approx(2.0)
    assert _cliff_penalty_seconds(100.0, 0.0, 0.02) == 4.0


def test_counterfactual_reports_quadratic_penalty_for_overlong_soft_stint() -> None:
    total_laps = 57
    windows = get_tyre_windows(total_laps, 5.412, "Bahrain Grand Prix")
    stint_laps = windows["SOFT"]["max_useful_life"] + 12
    baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "is_pit_in": False,
            "is_pit_out": False,
            "actual_stint_id": 1,
        }
        for lap in range(1, total_laps + 1)
    ]
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=90.0 * total_laps,
        starting_compound="SOFT",
        pit_stops=[{"lap": stint_laps, "compound": "HARD"}],
        driver_actual_stops=0,
        driver_lap_baseline=baseline,
        total_laps_override=total_laps,
    )

    post_cliff_laps = result["lap_breakdown"][windows["SOFT"]["max_useful_life"]:stint_laps]
    assert len(post_cliff_laps) == 12
    assert sum(row["cliff_penalty"] for row in post_cliff_laps) > 10.0
    assert sum(row["sim_time"] - row["actual_time"] for row in post_cliff_laps) > 0


def test_simulation_endpoint_returns_reranked_classification(monkeypatch) -> None:
    baseline = [
        {"position": 1, "driver_number": 1, "code": "VER", "team": "Red Bull", "total_time_s": 1000.0, "gap": "LEADER"},
        {"position": 2, "driver_number": 4, "code": "NOR", "team": "McLaren", "total_time_s": 1010.0, "gap": "+10.000s"},
        {"position": 3, "driver_number": 16, "code": "LEC", "team": "Ferrari", "total_time_s": 1020.0, "gap": "+20.000s", "laps_completed": 55},
    ]
    baseline.extend(
        {
            "position": position,
            "driver_number": position + 20,
            "code": f"D{position}",
            "team": f"Team {position}",
            "total_time_s": 1010.0 + (position - 2) * 10.0,
            "gap": f"+{(position - 1) * 10.0:.3f}s",
        }
        for position in range(4, 21)
    )
    model = {
        "circuit": "Bahrain Grand Prix",
        "total_laps": 57,
        "green_flag_pit_loss_seconds": 30.0,
        "track_status_by_lap": ["GREEN"] * 19 + ["VSC"] + ["GREEN"] * 37,
        "actual_total_time_seconds": 1020.0,
        "target_driver_total_time_seconds": 1020.0,
        "baseline_classification": baseline,
        "race_flags": [],
        "driver_lap_baselines": {
            "16": [{"actual_lap_time": 90.0, "is_pit_in": False}] * 57,
            "1": [{"actual_lap_time": 91.0, "is_pit_in": False}] * 57,
        },
        "weather_summary": {"track_temp_c": 33.0, "rainfall": True},
        "race_summary": [
            {
                "driver_number": 16,
                "driver_name": "LEC",
                "position": 3,
                "total_time_seconds": 1020.0,
                "laps_completed": 57,
                "incident_adjustment_seconds": 4.0,
                "strategy": {
                    "stints": [
                        {"start_lap": 1, "end_lap": 30, "compound": "MEDIUM"},
                        {"start_lap": 31, "end_lap": 57, "compound": "HARD"},
                    ],
                    "pit_stops": [{"lap": 30, "compound": "HARD"}],
                },
                "race_flags": [],
            }
        ],
    }
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)
    monkeypatch.setattr(backend_main, "SUPABASE_URL", "https://supabase.example")
    monkeypatch.setattr(
        backend_main,
        "_load_supabase_session_model",
        lambda year, grand_prix: model if (year, grand_prix) == (2024, "Bahrain Grand Prix") else None,
    )
    monkeypatch.setattr(backend_main, "_persist_strategy_and_result", lambda *args, **kwargs: None)
    simulator_arguments: dict[str, object] = {}

    def simulate(**kwargs):
        simulator_arguments.update(kwargs)
        return {
            "simulated_time_seconds": 1005.0,
            "delta_seconds": -15.0,
            "lap_length_km": 5.412,
            "total_distance_km": 308.484,
            "total_laps": 57,
            "time_lost_in_traffic": 2.4,
            "dirty_air_loss_seconds": 2.4,
            "laps_in_traffic": 8,
            "overtakes_completed": 1,
            "overtakes_blocked": 2,
            "pit_rejoin_traffic_cars": 3,
            "tyre_cliff_laps_hit": 3,
            "pit_loss_applied": [{
                "lap": 20,
                "track_status": "VSC",
                "green_flag_pit_loss_seconds": 30.0,
                "pit_loss_seconds": 18.6,
            }],
        }

    monkeypatch.setattr(backend_main, "simulate_race_strategy", simulate)

    response = backend_main.simulate_strategy(
        backend_main.StrategySubmission(
            driver_number=16,
            starting_compound="MEDIUM",
            pit_stops=[{"lap": 20, "compound": "HARD"}],
            year=2024,
            grand_prix="Bahrain Grand Prix",
        )
    )

    simulated_order = response["simulated_classification"]
    baseline_order = response["baseline_classification"]
    assert len(baseline_order) == len(simulated_order) == 20
    assert [driver["actual_pos"] for driver in baseline_order] == list(range(1, 21))
    assert [driver["driver_number"] for driver in simulated_order[:3]] == [1, 16, 4]
    assert simulated_order[1]["actual_pos"] == 3
    assert simulated_order[1]["new_pos"] == 2
    assert simulated_order[1]["position"] == 2
    assert simulated_order[1]["pos_change"] == 1
    assert simulated_order[2]["pos_change"] == -1
    assert response["total_net_delta"] == -15.0
    assert response["track_status_by_lap"] == ["GREEN"] * 19 + ["VSC"] + ["GREEN"] * 37
    assert response["pit_loss_applied"] == [{
        "lap": 20,
        "track_status": "VSC",
        "green_flag_pit_loss_seconds": 30.0,
        "pit_loss_seconds": 18.6,
    }]
    assert response["net_pit_loss_diff_seconds"] == pytest.approx(-11.4)
    assert response["net_sc_vsc_pit_loss_diff_seconds"] == pytest.approx(18.6)
    assert response["time_delta_seconds"] == response["total_net_delta"]
    assert simulator_arguments["driver_actual_time_s"] == 1020.0
    assert simulator_arguments["total_laps_override"] == 55
    assert len(simulator_arguments["driver_lap_baseline"]) == 55
    assert simulator_arguments["served_incident_time_penalty"] == 4.0
    assert simulator_arguments["track_temp_c"] == 33.0
    assert simulator_arguments["green_flag_pit_loss_seconds"] == 30.0
    assert simulator_arguments["track_status_by_lap"] == ["GREEN"] * 19 + ["VSC"] + ["GREEN"] * 37
    assert simulator_arguments["is_wet_track"] is True
    assert len(simulator_arguments["competitor_field"]) == 19
    assert len(simulator_arguments["rival_traffic_data"]["1"]["rival_cum_time"]) == 57
    assert len(simulator_arguments["rival_traffic_data"]["1"]["rival_lap_time"]) == 57
    assert response["time_lost_in_traffic"] == 2.4
    assert response["dirty_air_loss_seconds"] == 2.4
    assert response["laps_in_traffic"] == 8
    assert response["overtakes_completed"] == 1
    assert response["overtakes_blocked"] == 2
    assert response["pit_rejoin_traffic_cars"] == 3
    assert response["tyre_cliff_laps_hit"] == 3
    assert simulated_order[1]["gap_to_leader"] - baseline_order[2]["gap_to_leader"] == response["total_net_delta"]
    official_times = {entry["driver_number"]: entry["actual_time"] for entry in baseline_order}
    assert all(
        entry["total_time"] == official_times[entry["driver_number"]]
        for entry in simulated_order
        if entry["driver_number"] != 16
    )
    assert simulated_order[1]["total_time"] == official_times[16] + response["total_net_delta"]
    assert model["baseline_classification"] == baseline


def test_simulate_http_json_includes_live_traffic_metrics(monkeypatch) -> None:
    total_laps = 5
    target_baseline = [
        {
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "actual_stint_id": 1,
            "is_pit_in": False,
            "is_pit_out": False,
        }
        for lap in range(1, total_laps + 1)
    ]
    rival_lap_times = [89.0, 91.5, 91.5, 91.5, 91.5]
    rival_baseline = [
        {
            "lap": lap,
            "actual_lap_time": lap_time,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "actual_stint_id": 1,
            "is_pit_in": False,
            "is_pit_out": False,
        }
        for lap, lap_time in enumerate(rival_lap_times, start=1)
    ]
    rejoin_lap_times = [100.0] * total_laps
    rejoin_baseline = [
        {
            "lap": lap,
            "actual_lap_time": lap_time,
            "actual_compound": "MEDIUM",
            "actual_tyre_age": lap,
            "actual_stint_id": 1,
            "is_pit_in": False,
            "is_pit_out": False,
        }
        for lap, lap_time in enumerate(rejoin_lap_times, start=1)
    ]
    baseline_classification = [
        {
            "position": 1,
            "actual_pos": 1,
            "driver_number": 1,
            "code": "TGT",
            "team": "Team A",
            "actual_time": 450.0,
            "total_time": 450.0,
            "total_time_s": 450.0,
            "laps_completed": total_laps,
            "status": "Finished",
            "is_dnf": False,
        },
        {
            "position": 2,
            "actual_pos": 2,
            "driver_number": 2,
            "code": "RIV",
            "team": "Team B",
            "actual_time": sum(rival_lap_times),
            "total_time": sum(rival_lap_times),
            "total_time_s": sum(rival_lap_times),
            "laps_completed": total_laps,
            "status": "Finished",
            "is_dnf": False,
        },
        {
            "position": 3,
            "actual_pos": 3,
            "driver_number": 3,
            "code": "REJ",
            "team": "Team C",
            "actual_time": sum(rejoin_lap_times),
            "total_time": sum(rejoin_lap_times),
            "total_time_s": sum(rejoin_lap_times),
            "laps_completed": total_laps,
            "status": "Finished",
            "is_dnf": False,
        },
    ]
    model = {
        "circuit": "Monaco Grand Prix",
        "total_laps": total_laps,
        "target_driver_number": 1,
        "green_flag_pit_loss_seconds": 21.0,
        "surface_state": ["DRY"] * total_laps,
        "track_status_by_lap": ["GREEN"] * total_laps,
        "race_flags": [],
        "weather_summary": {"track_temp_c": 32.0, "rainfall": False},
        "baseline_classification": baseline_classification,
        "driver_lap_baselines": {
            "1": target_baseline,
            "2": rival_baseline,
            "3": rejoin_baseline,
        },
        "drivers": {
            "1": {"driver_name": "TGT", "team_name": "Team A"},
            "2": {"driver_name": "RIV", "team_name": "Team B"},
            "3": {"driver_name": "REJ", "team_name": "Team C"},
        },
        "race_summary": [
            {
                "driver_number": 1,
                "driver_name": "TGT",
                "position": 1,
                "total_time_seconds": 450.0,
                "driver_clean_race_time_seconds": 450.0,
                "laps_completed": total_laps,
                "is_dnf": False,
                "incident_adjustment_seconds": 0.0,
                "strategy": {"stints": [], "pit_stops": []},
            },
            {
                "driver_number": 2,
                "driver_name": "RIV",
                "position": 2,
                "total_time_seconds": sum(rival_lap_times),
                "laps_completed": total_laps,
                "is_dnf": False,
                "strategy": {"stints": [], "pit_stops": []},
            },
            {
                "driver_number": 3,
                "driver_name": "REJ",
                "position": 3,
                "total_time_seconds": sum(rejoin_lap_times),
                "laps_completed": total_laps,
                "is_dnf": False,
                "strategy": {"stints": [], "pit_stops": []},
            },
        ],
    }
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", model)
    monkeypatch.setattr(backend_main, "_persist_strategy_and_result", lambda *args, **kwargs: None)

    async def post_strategy() -> httpx.Response:
        transport = httpx.ASGITransport(app=backend_main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(
                "/api/simulate",
                json={
                    "driver_number": 1,
                    "starting_compound": "SOFT",
                    "pit_stops": [{"lap": 2, "compound": "HARD"}],
                },
            )

    response = asyncio.run(post_strategy())
    assert response.status_code == 200, response.text
    payload = response.json()
    print({field: payload[field] for field in (
        "laps_in_traffic",
        "overtakes_completed",
        "overtakes_blocked",
        "pit_rejoin_traffic_cars",
        "dirty_air_loss_seconds",
    )})
    assert all(field in payload for field in (
        "laps_in_traffic",
        "overtakes_completed",
        "overtakes_blocked",
        "pit_rejoin_traffic_cars",
        "dirty_air_loss_seconds",
    ))
    assert payload["laps_in_traffic"] > 0
    assert payload["overtakes_blocked"] >= 0
    assert payload["overtakes_completed"] >= 0
    assert payload["pit_rejoin_traffic_cars"] > 0
    assert payload["dirty_air_loss_seconds"] > 0
    assert payload["dirty_air_loss_seconds"] == payload["time_lost_in_traffic"]


def test_simulation_endpoint_keeps_actual_classification_when_delta_is_zero(monkeypatch) -> None:
    baseline = [
        {"position": 1, "actual_pos": 1, "driver_number": 1, "code": "VER", "team": "Red Bull", "total_time_s": 1000.0, "gap": "LEADER"},
        {"position": 2, "actual_pos": 2, "driver_number": 4, "code": "NOR", "team": "McLaren", "total_time_s": 1010.0, "gap": "+10.000s"},
        {"position": 3, "actual_pos": 3, "driver_number": 16, "code": "LEC", "team": "Ferrari", "total_time_s": 1020.0, "gap": "+20.000s"},
    ]
    model = {
        "circuit": "Saudi Arabian Grand Prix",
        "actual_total_time_seconds": 1020.0,
        "target_driver_total_time_seconds": 1020.0,
        "baseline_classification": baseline,
        "race_flags": [],
        "race_summary": [
            {
                "driver_number": 16,
                "driver_name": "LEC",
                "position": 3,
                "total_time_seconds": 1020.0,
                "strategy": {"stints": [], "pit_stops": []},
                "race_flags": [],
            }
        ],
    }
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", model)
    monkeypatch.setattr(backend_main, "_persist_strategy_and_result", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        backend_main,
        "simulate_race_strategy",
        lambda **kwargs: {
            "simulated_time_seconds": 1020.0,
            "delta_seconds": 0.0,
            "lap_length_km": 6.174,
            "total_distance_km": 308.7,
            "total_laps": 50,
        },
    )

    response = backend_main.simulate_strategy(
        backend_main.StrategySubmission(
            driver_number=16,
            starting_compound="MEDIUM",
            pit_stops=[{"lap": 20, "compound": "HARD"}],
        )
    )

    simulated_order = response["simulated_classification"]
    assert [driver["driver_number"] for driver in simulated_order] == [1, 4, 16]
    assert [driver["new_pos"] for driver in simulated_order] == [1, 2, 3]
    assert [driver["pos_change"] for driver in simulated_order] == [0, 0, 0]
    assert simulated_order[0]["gap"] == "LEADER"
    assert simulated_order[1]["gap"] == "+10.000s"
    assert simulated_order[2]["gap"] == "+20.000s"


def test_exact_real_strategy_keeps_actual_winner_position(monkeypatch) -> None:
    total_laps = 57
    target_baseline = []
    for lap in range(1, total_laps + 1):
        if lap <= 14:
            compound, age, stint_id = "SOFT", lap, 1
        elif lap <= 32:
            compound, age, stint_id = "MEDIUM", lap - 14, 2
        else:
            compound, age, stint_id = "MEDIUM", lap - 32, 3
        target_baseline.append({
            "lap": lap,
            "actual_lap_time": 90.0,
            "actual_compound": compound,
            "actual_tyre_age": age,
            "actual_stint_id": stint_id,
            "is_pit_in": lap in {14, 32},
            "is_pit_out": lap in {15, 33},
        })
    rival_baselines = {
        str(number): [
            {"lap": lap, "actual_lap_time": 90.0 + number / 100, "is_pit_in": False, "is_pit_out": False}
            for lap in range(1, total_laps + 1)
        ]
        for number in (44, 63)
    }
    stints = [
        {"stint": 1, "compound": "SOFT", "start_lap": 1, "end_lap": 14, "total_laps": 14},
        {"stint": 2, "compound": "MEDIUM", "start_lap": 15, "end_lap": 32, "total_laps": 18},
        {"stint": 3, "compound": "MEDIUM", "start_lap": 33, "end_lap": 57, "total_laps": 25},
    ]
    stops = [{"lap": 14, "compound": "MEDIUM"}, {"lap": 32, "compound": "MEDIUM"}]
    model = {
        "circuit": "Bahrain Grand Prix",
        "total_laps": total_laps,
        "target_driver_number": 81,
        "green_flag_pit_loss_seconds": 24.5,
        "surface_state": ["DRY"] * total_laps,
        "track_status_by_lap": ["GREEN"] * total_laps,
        "race_flags": [],
        "weather_summary": {"track_temp_c": 32.0, "rainfall": False},
        "baseline_classification": [
            {"position": 1, "actual_pos": 1, "driver_number": 81, "code": "PIA", "team": "McLaren", "actual_time": 5130.0, "total_time": 5130.0, "total_time_s": 5130.0, "status": "Finished", "is_dnf": False},
            {"position": 2, "actual_pos": 2, "driver_number": 44, "code": "HAM", "team": "Ferrari", "actual_time": 5140.0, "total_time": 5140.0, "total_time_s": 5140.0, "status": "Finished", "is_dnf": False},
            {"position": 3, "actual_pos": 3, "driver_number": 63, "code": "RUS", "team": "Mercedes", "actual_time": 5150.0, "total_time": 5150.0, "total_time_s": 5150.0, "status": "Finished", "is_dnf": False},
        ],
        "driver_lap_baselines": {"81": target_baseline, **rival_baselines},
        "drivers": {
            "81": {"driver_name": "PIA", "team_name": "McLaren"},
            "44": {"driver_name": "HAM", "team_name": "Ferrari"},
            "63": {"driver_name": "RUS", "team_name": "Mercedes"},
        },
        "race_summary": [
            {
                "driver_number": 81,
                "driver_name": "PIA",
                "position": 1,
                "total_time_seconds": 5130.0,
                "driver_clean_race_time_seconds": 5130.0,
                "laps_completed": total_laps,
                "is_dnf": False,
                "incident_adjustment_seconds": 0.0,
                "strategy": {"stints": stints, "pit_stops": stops},
            },
            {"driver_number": 44, "driver_name": "HAM", "position": 2, "total_time_seconds": 5140.0, "laps_completed": total_laps, "is_dnf": False, "strategy": {}},
            {"driver_number": 63, "driver_name": "RUS", "position": 3, "total_time_seconds": 5150.0, "laps_completed": total_laps, "is_dnf": False, "strategy": {}},
        ],
    }
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", model)
    monkeypatch.setattr(backend_main, "_persist_strategy_and_result", lambda *args, **kwargs: None)

    response = backend_main.simulate_strategy(
        backend_main.StrategySubmission(
            driver_number=81,
            starting_compound="SOFT",
            pit_stops=stops,
        )
    )

    assert response["delta_seconds"] == 0.0
    target_result = next(
        entry for entry in response["simulated_classification"]
        if entry["driver_number"] == 81
    )
    assert target_result["new_pos"] == target_result["actual_pos"] == 1


def test_simulation_endpoint_rejects_dnf_target(monkeypatch) -> None:
    model = {
        "circuit": "Austrian Grand Prix",
        "race_summary": [
            {
                "driver_number": 1,
                "driver_name": "VER",
                "position": 20,
                "total_time_seconds": 94.0,
                "driver_clean_race_time_seconds": 5540.0,
                "is_dnf": True,
                "dnf_lap": 1,
                "strategy": {"stints": [], "pit_stops": []},
            }
        ],
    }
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", model)
    monkeypatch.setattr(
        backend_main,
        "simulate_race_strategy",
        lambda **kwargs: pytest.fail("DNF targets must not be simulated"),
    )

    with pytest.raises(backend_main.HTTPException) as error:
        backend_main.simulate_strategy(
            backend_main.StrategySubmission(
                driver_number=1,
                starting_compound="MEDIUM",
                pit_stops=[{"lap": 20, "compound": "HARD"}],
            )
        )

    assert error.value.status_code == 400
    assert "retired on Lap 1" in error.value.detail


def test_extra_green_flag_stop_is_penalized() -> None:
    baseline = simulate_race_strategy(
        grand_prix="British Grand Prix",
        driver_actual_time_s=5535.0,
        starting_compound="MEDIUM",
        pit_stops=[{"lap": 21, "compound": "HARD"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": 21, "compound": "HARD"}],
    )
    extra_stop = simulate_race_strategy(
        grand_prix="British Grand Prix",
        driver_actual_time_s=5535.0,
        starting_compound="MEDIUM",
        pit_stops=[{"lap": 21, "compound": "HARD"}, {"lap": 35, "compound": "SOFT"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": 21, "compound": "HARD"}],
    )

    assert extra_stop["net_pit_delta"] > 0
    assert extra_stop["total_delta"] > 0
    assert extra_stop["simulated_time_seconds"] > baseline["simulated_time_seconds"]


def test_simulator_subtracts_served_incident_penalty_once() -> None:
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=1000.0,
        starting_compound="MEDIUM",
        pit_stops=[{"lap": 20, "compound": "HARD"}],
        driver_actual_stops=1,
        driver_actual_pit_stops=[{"lap": 20, "compound": "HARD"}],
        served_incident_time_penalty=5.0,
    )

    assert result["simulated_time_seconds"] == 995.0
    assert result["total_net_delta"] == -5.0


def test_simulator_reports_non_linear_tire_cliffs() -> None:
    result = simulate_race_strategy(
        grand_prix="Monaco Grand Prix",
        driver_actual_time_s=6000.0,
        starting_compound="SOFT",
        pit_stops=[],
        driver_actual_stops=0,
        driver_actual_pit_stops=[],
    )

    assert result["tyre_cliff_laps_hit"] == 60
    assert result["lap_breakdown"][-1]["tyre_cliff_hit"] is True
    assert result["lap_breakdown"][-1]["simulated_lap_time_seconds"] > result["lap_breakdown"][17]["simulated_lap_time_seconds"]


def test_simulator_models_wet_slick_penalty_and_dry_intermediate_overheating() -> None:
    actual_stint = [{"start_lap": 1, "end_lap": 78, "compound": "SOFT"}]
    common = {
        "grand_prix": "Monaco Grand Prix",
        "driver_actual_time_s": 6000.0,
        "pit_stops": [],
        "driver_actual_stops": 0,
        "driver_actual_stints": actual_stint,
        "driver_actual_pit_stops": [],
    }
    wet_slick = simulate_race_strategy(starting_compound="SOFT", is_wet_track=True, **common)
    wet_intermediate = simulate_race_strategy(starting_compound="INTERMEDIATE", is_wet_track=True, **common)
    dry_intermediate = simulate_race_strategy(starting_compound="INTERMEDIATE", is_wet_track=False, **common)

    assert wet_intermediate["total_net_delta"] < wet_slick["total_net_delta"]
    assert dry_intermediate["total_net_delta"] > 0


def test_simulator_reports_traffic_trapping_and_overtakes() -> None:
    common = {
        "grand_prix": "Monaco Grand Prix",
        "driver_actual_time_s": 6000.0,
        "starting_compound": "MEDIUM",
        "pit_stops": [{"lap": 1, "compound": "HARD"}],
        "driver_actual_stops": 0,
        "driver_actual_pit_stops": [],
    }
    pace = simulate_race_strategy(**common)["base_lap_time_seconds"]
    trapped = simulate_race_strategy(
        **common,
        competitor_field=[{"driver_number": 44, "code": "RIV", "status": "Finished", "actual_time": (pace + 1.0) * 78, "laps_completed": 78}],
    )
    passing = simulate_race_strategy(
        **common,
        competitor_field=[{"driver_number": 44, "code": "RIV", "status": "Finished", "actual_time": (pace + 3.0) * 78, "laps_completed": 78}],
    )

    assert trapped["time_lost_in_traffic"] > 0
    assert passing["overtakes_completed"] == 1
    assert passing["time_lost_in_traffic"] == 0


def test_session_load_returns_official_classification_with_session_context(monkeypatch) -> None:
    classification = [
        {"position": 1, "actual_pos": 1, "driver_number": 16, "code": "LEC", "team": "Ferrari", "total_time": 5544.4, "total_time_s": 5544.4, "gap": "LEADER"}
    ]
    model = {
        "circuit": "Bahrain Grand Prix",
        "lap_length_km": 5.401,
        "total_laps": 57,
        "total_distance_km": 307.857,
        "target_driver": "LEC",
        "actual_total_time_seconds": 5544.4,
        "target_driver_total_time_seconds": 5544.4,
        "compound_models": {},
        "calibrated_physics": {
            "compound_offsets": {"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.5},
            "k1": {"SOFT": 0.1, "MEDIUM": 0.08, "HARD": 0.05},
            "clean_lap_counts": {"SOFT": 20, "MEDIUM": 30, "HARD": 25},
            "quality": "HIGH",
        },
        "baseline_classification": classification,
        "drivers": {},
        "race_summary": [],
        "weather_summary": {"air_temp_c": 28.0},
    }
    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main, "process_completed_race", lambda **kwargs: model)
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)

    response = backend_main.load_session_model(
        backend_main.SessionLoadRequest(year=2024, grand_prix="Bahrain Grand Prix", target_driver_number=16)
    )

    assert response["race_name"] == "Bahrain Grand Prix"
    assert response["lap_length_km"] == 5.401
    assert response["total_laps"] == 57
    assert response["total_distance_km"] == 307.857
    assert response["weather_summary"] == {"air_temp_c": 28.0}
    assert response["baseline_classification"] == classification
    assert response["calibrated_physics"]["quality"] == "HIGH"


def test_session_drivers_returns_fastf1_roster_in_result_order(monkeypatch) -> None:
    results = pd.DataFrame(
        [
            {"Position": 2, "Abbreviation": "LEC", "FullName": "Charles Leclerc", "TeamName": "Ferrari", "DriverNumber": 16},
            {"Position": 1, "Abbreviation": "NOR", "FullName": "Lando Norris", "TeamName": "McLaren", "DriverNumber": 4},
        ]
    )

    class FakeSession:
        event = {"EventName": "Austrian Grand Prix"}

        def __init__(self):
            self.results = results

        def load(self, **kwargs):
            assert kwargs == {"laps": False, "telemetry": False, "weather": False, "messages": False}

    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main.fastf1, "get_session", lambda *args: FakeSession())

    response = backend_main.session_drivers(2025, "Austrian Grand Prix")

    assert response["grand_prix"] == "Austrian Grand Prix"
    assert response["drivers"] == [
        {"code": "NOR", "name": "Lando Norris", "team": "McLaren", "number": "4"},
        {"code": "LEC", "name": "Charles Leclerc", "team": "Ferrari", "number": "16"},
    ]


def test_session_drivers_maps_fastf1_failure_to_http_error(monkeypatch) -> None:
    def fail_to_load(*args):
        raise RuntimeError("upstream unavailable")

    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main.fastf1, "get_session", fail_to_load)

    with pytest.raises(backend_main.HTTPException) as error:
        backend_main.session_drivers(2025, "Austrian Grand Prix")

    assert error.value.status_code == 502
    assert "Unable to load drivers" in error.value.detail


def test_code_targeted_session_endpoint_returns_full_model(monkeypatch) -> None:
    model = {
        "circuit": "Austrian Grand Prix",
        "lap_length_km": 4.318,
        "total_laps": 70,
        "total_distance_km": 302.26,
        "target_driver": "NOR",
        "target_driver_number": 4,
        "team_name": "McLaren",
        "compound_models": {},
        "drivers": {"4": {"driver_number": 4, "driver_name": "NOR", "team_name": "McLaren"}},
        "race_summary": [{"driver_number": 4, "total_time_seconds": 5000, "driver_clean_race_time_seconds": 5000}],
        "baseline_classification": [{"driver_number": 4, "code": "NOR", "position": 1, "total_time": 5000}],
        "weather_summary": {"air_temp_c": 22.0, "track_temp_c": 31.0, "humidity_pct": 50.0},
    }
    received: dict[str, object] = {}

    def process_race(**kwargs):
        received.update(kwargs)
        return model

    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main, "process_completed_race", process_race)
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)

    response = backend_main.load_session_by_code(2025, "Austrian Grand Prix", "NOR")

    assert received["target_driver_code"] == "NOR"
    assert response["target_driver_number"] == 4
    assert response["circuit"] == "Austrian Grand Prix"
    assert response["lap_length_km"] == 4.318
    assert response["total_laps"] == 70
    assert response["driver_actual_time_seconds"] == 5000
    assert response["weather_summary"]["track_temp_c"] == 31.0


def test_session_load_rejects_a_different_fastf1_event(monkeypatch) -> None:
    model = {
        "circuit": "Spanish Grand Prix",
        "total_laps": 66,
        "target_driver": "VER",
    }
    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main, "process_completed_race", lambda **kwargs: model)
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)

    with pytest.raises(backend_main.HTTPException) as error:
        backend_main.load_session_model(
            backend_main.SessionLoadRequest(year=2024, grand_prix="Belgian Grand Prix")
        )

    assert error.value.status_code == 502
    assert backend_main.ACTIVE_RACE_MODEL is None


def test_session_load_returns_spa_constants_for_belgian_grand_prix(monkeypatch) -> None:
    model = {
        "circuit": "Belgian Grand Prix",
        "lap_length_km": 7.001,
        "total_laps": 44,
        "total_distance_km": 308.044,
        "target_driver": "VER",
        "compound_models": {},
        "drivers": {},
        "race_summary": [],
        "weather_summary": {},
        "baseline_classification": [],
    }
    received: dict[str, object] = {}

    def load_race(**kwargs):
        received.update(kwargs)
        return model

    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main, "process_completed_race", load_race)
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)

    response = backend_main.load_session_model(
        backend_main.SessionLoadRequest(year=2024, grand_prix="Belgian Grand Prix")
    )

    assert received["round_or_gp"] == "Belgian Grand Prix"
    assert response["circuit"] == "Belgian Grand Prix"
    assert response["lap_length_km"] == 7.001
    assert response["total_laps"] == 44
    assert response["total_distance_km"] == 308.044


def test_extract_race_event_ranges_groups_contiguous_status_laps() -> None:
    laps = pd.DataFrame(
        [
            {"LapNumber": 1, "TrackStatus": "GREEN"},
            {"LapNumber": 2, "TrackStatus": "VSC"},
            {"LapNumber": 3, "TrackStatus": "VSC"},
            {"LapNumber": 4, "TrackStatus": "GREEN"},
            {"LapNumber": 5, "TrackStatus": "SC"},
            {"LapNumber": 6, "TrackStatus": "SC"},
            {"LapNumber": 7, "TrackStatus": "GREEN"},
        ]
    )

    ranges = _extract_race_event_ranges(laps)

    assert ranges["vsc_laps"] == [[2, 3]]
    assert ranges["safety_car_laps"] == [[5, 6]]


def test_track_status_event_ranges_and_flag_events_share_compound_code_precedence() -> None:
    laps = pd.DataFrame([
        {"LapNumber": 1, "TrackStatus": "12"},
        {"LapNumber": 2, "TrackStatus": "14"},
        {"LapNumber": 3, "TrackStatus": "24"},
        {"LapNumber": 4, "TrackStatus": "67"},
        {"LapNumber": 5, "TrackStatus": "45"},
        {"LapNumber": 6, "TrackStatus": "1"},
    ])

    ranges = _extract_race_event_ranges(laps)
    events = _extract_flag_events(laps)

    assert ranges == {
        "safety_car_laps": [[2, 3]],
        "yellow_flag_laps": [[1, 1]],
        "vsc_laps": [[4, 4]],
        "red_flag_laps": [[5, 5]],
    }
    assert [(event["lap"], event["type"]) for event in events] == [
        (1, "YELLOW_FLAG"),
        (2, "SAFETY_CAR"),
        (3, "SAFETY_CAR"),
        (4, "VSC"),
        (5, "RED_FLAG"),
    ]


def test_total_time_uses_actual_race_time_and_trackstatus_codes_are_detected() -> None:
    results = pd.DataFrame(
        [
            {"DriverNumber": 63, "Position": 1, "Time": pd.Timedelta("1:31:52.700"), "Abbreviation": "RUS"},
            {"DriverNumber": 1, "Position": 2, "Time": pd.Timedelta("0:00:00.200"), "Abbreviation": "VER"},
        ]
    )
    laps = pd.DataFrame(
        [
            {"LapNumber": 1, "TrackStatus": "GREEN"},
            {"LapNumber": 2, "TrackStatus": 4},
            {"LapNumber": 3, "TrackStatus": 4},
            {"LapNumber": 4, "TrackStatus": 6},
            {"LapNumber": 5, "TrackStatus": 6},
        ]
    )

    summary = _build_driver_race_summary(results, laps)
    ranges = _extract_race_event_ranges(laps)

    assert summary[1]["total_time_seconds"] == 5512.9
    assert ranges["safety_car_laps"] == [[2, 3]]
    assert ranges["vsc_laps"] == [[4, 5]]


def test_build_driver_race_summary_includes_position_strategy_and_flags() -> None:
    results = pd.DataFrame(
        [
            {"DriverNumber": 1, "Position": 1, "TotalTime": "0:00:30.000", "Abbreviation": "VER"},
            {"DriverNumber": 16, "Position": 2, "TotalTime": "0:00:35.000", "Abbreviation": "LEC"},
        ]
    )
    laps = pd.DataFrame(
        [
            {"DriverNumber": 1, "LapNumber": 1, "Compound": "MEDIUM", "TrackStatus": "GREEN", "Stint": 1},
            {"DriverNumber": 1, "LapNumber": 9, "Compound": "MEDIUM", "TrackStatus": "GREEN", "Stint": 1},
            {"DriverNumber": 1, "LapNumber": 10, "Compound": "SOFT", "TrackStatus": "VSC", "Stint": 2},
            {"DriverNumber": 1, "LapNumber": 20, "Compound": "SOFT", "TrackStatus": "GREEN", "Stint": 2},
            {"DriverNumber": 16, "LapNumber": 1, "Compound": "SOFT", "TrackStatus": "GREEN", "Stint": 1},
            {"DriverNumber": 16, "LapNumber": 12, "Compound": "SOFT", "TrackStatus": "SC", "Stint": 1},
            {"DriverNumber": 16, "LapNumber": 14, "Compound": "HARD", "TrackStatus": "GREEN", "Stint": 2},
        ]
    )

    summary = _build_driver_race_summary(results, laps)

    assert summary[0]["position"] == 1
    assert summary[0]["driver_name"] == "VER"
    assert summary[0]["strategy"]["compound_sequence"] == ["MEDIUM", "SOFT"]
    assert summary[0]["strategy"]["pit_stops"] == [{"lap": 9, "compound": "SOFT"}]
    assert summary[1]["strategy"]["stints"][0]["compound"] == "SOFT"
    assert summary[1]["race_flags"]
    assert summary[0]["laps_completed"] == 20
    assert summary[1]["laps_completed"] == 14


def test_race_summary_pit_stops_follow_stint_transitions_not_orphan_markers() -> None:
    results = pd.DataFrame([
        {
            "DriverNumber": 1,
            "Position": 1,
            "TotalTime": "0:20:00.000",
            "Abbreviation": "VER",
        },
    ])
    laps = pd.DataFrame([
        {
            "DriverNumber": 1,
            "LapNumber": lap,
            "Compound": "HARD",
            "Stint": 1,
            "TyreLife": lap,
            "PitInTime": pd.Timedelta(seconds=lap * 90) if lap == 5 else pd.NaT,
            "PitOutTime": pd.Timedelta(seconds=lap * 90) if lap == 4 else pd.NaT,
            "TrackStatus": "GREEN",
        }
        for lap in range(1, 6)
    ] + [
        {
            "DriverNumber": 1,
            "LapNumber": lap,
            "Compound": "HARD",
            "Stint": 2,
            "TyreLife": lap - 5,
            "PitInTime": pd.Timedelta(seconds=lap * 90) if lap == 8 else pd.NaT,
            "PitOutTime": pd.Timedelta(seconds=lap * 90) if lap == 6 else pd.NaT,
            "TrackStatus": "GREEN",
        }
        for lap in range(6, 9)
    ] + [
        {
            "DriverNumber": 1,
            "LapNumber": lap,
            "Compound": "MEDIUM",
            "Stint": 3,
            "TyreLife": lap - 8,
            "PitInTime": pd.Timedelta(seconds=lap * 90) if lap == 11 else pd.NaT,
            "PitOutTime": pd.Timedelta(seconds=lap * 90) if lap == 12 else pd.NaT,
            "TrackStatus": "GREEN",
        }
        for lap in range(9, 13)
    ])

    summary = _build_driver_race_summary(results, laps, total_race_laps=12)
    strategy = summary[0]["strategy"]

    assert [stint["compound"] for stint in strategy["stints"]] == ["HARD", "HARD", "MEDIUM"]
    assert strategy["pit_stops"] == [
        {"lap": 5, "compound": "HARD"},
        {"lap": 8, "compound": "MEDIUM"},
    ]


def test_fetch_live_laps_returns_empty_on_openf1_auth_failure(monkeypatch) -> None:
    class UnauthorizedResponse:
        status_code = 401

        def raise_for_status(self) -> None:
            raise httpx.HTTPStatusError(
                "401 Unauthorized",
                request=httpx.Request("GET", live_ingestion.OPENF1_LAPS_URL),
                response=httpx.Response(401, request=httpx.Request("GET", live_ingestion.OPENF1_LAPS_URL)),
            )

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
            return False

        async def get(self, url: str) -> UnauthorizedResponse:
            return UnauthorizedResponse()

    monkeypatch.setattr(live_ingestion.httpx, "AsyncClient", FakeClient)

    assert asyncio.run(live_ingestion.fetch_live_laps()) == []


def test_extract_flag_events_maps_trackstatus_codes() -> None:
    laps = pd.DataFrame(
        [
            {"LapNumber": 1, "TrackStatus": 0},
            {"LapNumber": 2, "TrackStatus": 4},
            {"LapNumber": 3, "TrackStatus": "14"},
            {"LapNumber": 4, "TrackStatus": "67"},
            {"LapNumber": 5, "TrackStatus": "67"},
            {"LapNumber": 6, "TrackStatus": "45"},
        ]
    )

    events = _extract_flag_events(laps)

    assert events == [
        {"lap": 2, "type": "SAFETY_CAR", "pit_loss": 12.5},
        {"lap": 3, "type": "SAFETY_CAR", "pit_loss": 12.5},
        {"lap": 4, "type": "VSC", "pit_loss": 12.5},
        {"lap": 5, "type": "VSC", "pit_loss": 12.5},
        {"lap": 6, "type": "RED_FLAG", "pit_loss": 0.0},
    ]


def test_extract_driver_actual_strategy_and_sector_profiles() -> None:
    driver_laps = pd.DataFrame(
        [
            {"DriverNumber": 16, "Stint": 1, "Compound": "MEDIUM", "LapNumber": 1, "Sector1Time": 30.1, "Sector2Time": 30.4, "Sector3Time": 29.9},
            {"DriverNumber": 16, "Stint": 1, "Compound": "MEDIUM", "LapNumber": 10, "Sector1Time": 30.0, "Sector2Time": 30.6, "Sector3Time": 29.8},
            {"DriverNumber": 16, "Stint": 2, "Compound": "HARD", "LapNumber": 11, "Sector1Time": 30.5, "Sector2Time": 31.0, "Sector3Time": 30.1},
            {"DriverNumber": 16, "Stint": 2, "Compound": "HARD", "LapNumber": 20, "Sector1Time": 30.6, "Sector2Time": 31.2, "Sector3Time": 30.3},
            {"DriverNumber": 16, "Stint": 3, "Compound": "SOFT", "LapNumber": 21, "Sector1Time": 29.6, "Sector2Time": 29.9, "Sector3Time": 29.3},
            {"DriverNumber": 16, "Stint": 3, "Compound": "SOFT", "LapNumber": 30, "Sector1Time": 29.7, "Sector2Time": 29.8, "Sector3Time": 29.2},
        ]
    )

    stints = _extract_driver_actual_strategy(driver_laps)
    profiles = _compute_compound_sector_profiles(driver_laps)

    assert stints == [
        {"stint": 1, "compound": "MEDIUM", "start_lap": 1, "end_lap": 10, "total_laps": 10},
        {"stint": 2, "compound": "HARD", "start_lap": 11, "end_lap": 20, "total_laps": 10},
        {"stint": 3, "compound": "SOFT", "start_lap": 21, "end_lap": 30, "total_laps": 10},
    ]
    assert profiles["MEDIUM"]["Sector1Time"] == 30.05
    assert profiles["HARD"]["Sector2Time"] == 31.1
    assert profiles["SOFT"]["Sector3Time"] == 29.25


def test_generate_radio_message_reflects_positive_and_negative_delta() -> None:
    slower_message = generate_radio_message(16, 5.2, False)
    faster_message = generate_radio_message(16, -5.2, True)

    assert "slower than the benchmark" in slower_message.lower()
    assert "quicker than the benchmark" in faster_message.lower()


def test_generate_radio_message_calls_near_zero_delta_level_with_benchmark() -> None:
    message = generate_radio_message(44, -0.2, False)

    assert "effectively level with the benchmark" in message.lower()
    assert "quicker than the benchmark" not in message.lower()


def test_generate_radio_message_uses_net_pit_lane_advantage_for_red_flag_saving() -> None:
    message = generate_radio_message(
        44,
        -3.0,
        True,
        {"net_pit_lane_advantage_seconds": 4.5},
    )

    assert "net pit-lane advantage is 4.5 seconds" in message.lower()
    assert "sc/vsc pit-loss advantage" not in message.lower()


def test_generate_radio_message_reports_vsc_pit_loss_savings_and_driver_name(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    message = generate_radio_message(
        63,
        2.0,
        False,
        {
            "driver_name": "George Russell",
            "net_pit_loss_diff_seconds": -11.4,
            "net_sc_vsc_pit_loss_diff_seconds": 18.6,
            "pit_loss_applied": [{"track_status": "VSC", "pit_loss_seconds": 18.6}],
        },
    )

    assert "russell" in message.lower()
    assert "saved 11.4 seconds in total pit-lane loss through the sc/vsc pit window" in message.lower()
    assert "higher than the executed plan" not in message.lower()
    assert "driver 63" not in message.lower()

    higher_cost_message = generate_radio_message(
        63,
        2.0,
        False,
        {
            "driver_name": "George Russell",
            "net_pit_loss_diff_seconds": 18.6,
            "pit_loss_applied": [{"track_status": "VSC", "pit_loss_seconds": 18.6}],
        },
    )
    assert "total simulated pit-lane loss is 18.6 seconds higher than the executed plan" in higher_cost_message.lower()

    legacy_delta_message = generate_radio_message(
        63,
        2.0,
        False,
        {"net_sc_vsc_pit_loss_diff_seconds": 18.6},
    )
    assert "higher than the executed plan" not in legacy_delta_message.lower()
    assert "driver 63" not in legacy_delta_message.lower()


def test_radio_endpoint_uses_cached_driver_abbreviation(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(
        backend_main,
        "ACTIVE_RACE_MODEL",
        {
            "race_summary": [
                {"driver_number": 63, "driver_name": "George Russell", "code": "RUS"},
            ],
            "drivers": {"63": {"driver_name": "George Russell", "code": "RUS"}},
        },
    )

    response = backend_main.radio_strategy(
        backend_main.RadioRequest(
            driver_number=63,
            time_delta_seconds=1.0,
            simulation_context={},
        )
    )

    assert response["radio_message"].startswith("RUS,")


def test_generate_radio_message_has_correct_tyre_cliff_grammar(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    message = generate_radio_message(
        63,
        4.0,
        False,
        {
            "tyre_cliff_laps_hit": 2,
            "total_cliff_penalty_seconds": 3.5,
            "tyre_cliff_compounds": ["HARD"],
        },
    )

    assert "tyre cliff on hard tyres added 3.5 seconds" in message.lower()
    assert "tyres cost" not in message.lower()


def test_compound_fit_uses_tyre_age_and_keeps_base_pace_realistic() -> None:
    compound_laps = pd.DataFrame(
        {
            "Compound": ["HARD"] * 4,
            "TyreAge": [0, 1, 2, 3],
            "FuelCorrectedLapTimeSeconds": [95.0, 95.1, 95.2, 95.3],
        }
    )

    model = _fit_compound_model(compound_laps, lap_length_km=5.412)

    assert round(model["base_pace"], 3) == 95.044
    assert model["deg_rate_per_km"] == 0.013
    assert round(model["deg_rate"], 3) == 0.070


def test_same_compound_pit_stints_remain_separate_and_stop_loss_is_full() -> None:
    race_laps = pd.DataFrame(
        [
            {"DriverNumber": "16", "Stint": stint, "Compound": compound, "LapNumber": lap, "TrackStatus": "GREEN"}
            for stint, compound, start_lap, end_lap in (
                (1, "SOFT", 1, 11),
                (2, "HARD", 12, 34),
                (3, "HARD", 35, 57),
            )
            for lap in (start_lap, end_lap)
        ]
    )
    results = pd.DataFrame(
        [{"DriverNumber": 16, "Position": 1, "TotalTime": "1:32:24.411", "Abbreviation": "LEC"}]
    )
    summary = _build_driver_race_summary(results, race_laps, total_race_laps=57)
    stints = summary[0]["strategy"]["stints"]

    assert [(stint["compound"], stint["start_lap"], stint["end_lap"]) for stint in stints] == [
        ("SOFT", 1, 11),
        ("HARD", 12, 34),
        ("HARD", 35, 57),
    ]

    actual_stints = [
        {"start_lap": 1, "end_lap": 2, "compound": "MEDIUM"},
        {"start_lap": 3, "end_lap": 5, "compound": "MEDIUM"},
    ]
    actual_stop = [{"lap": 2, "compound": "MEDIUM"}]
    common = {
        "grand_prix": "Bahrain Grand Prix",
        "driver_actual_time_s": 500.0,
        "starting_compound": "MEDIUM",
        "pit_stops": actual_stop,
        "driver_actual_stops": 1,
        "driver_actual_stints": actual_stints,
        "driver_actual_pit_stops": actual_stop,
    }

    green_stop = simulate_race_strategy(**common)
    safety_car_stop = simulate_race_strategy(
        **common,
        flag_windows=[{"type": "SAFETY_CAR", "start_lap": 2, "end_lap": 2}],
    )
    vsc_stop = simulate_race_strategy(
        **common,
        flag_windows=[{"type": "VSC", "start_lap": 2, "end_lap": 2}],
    )

    assert green_stop["total_pit_loss"] == 24.5
    assert safety_car_stop["total_pit_loss"] == pytest.approx(24.5 * 0.52, abs=0.1)
    assert vsc_stop["total_pit_loss"] == pytest.approx(24.5 * 0.62, abs=0.1)
    assert green_stop["delta_seconds"] == 0.0
    assert safety_car_stop["delta_seconds"] == 0.0
    assert vsc_stop["delta_seconds"] == 0.0


def test_stint_aggregation_collapses_adjacent_pit_markers_and_uses_dominant_compound() -> None:
    laps = pd.DataFrame(
        [
            {"DriverNumber": "16", "LapNumber": 65, "Stint": 3, "Compound": "MEDIUM", "TrackStatus": "GREEN"},
            {"DriverNumber": "16", "LapNumber": 66, "Stint": 3, "Compound": "MEDIUM", "TrackStatus": None},
            {"DriverNumber": "16", "LapNumber": 67, "Stint": 3, "Compound": "MEDIUM", "PitInTime": pd.Timedelta(seconds=1), "TrackStatus": "SC"},
            {"DriverNumber": "16", "LapNumber": 68, "Stint": 4, "Compound": "MEDIUM", "PitInTime": pd.Timedelta(seconds=2), "PitOutTime": pd.Timedelta(seconds=1), "TrackStatus": "SC"},
            {"DriverNumber": "16", "LapNumber": 69, "Stint": 5, "Compound": None, "PitInTime": pd.Timedelta(seconds=3), "PitOutTime": pd.Timedelta(seconds=2), "TrackStatus": None},
            {"DriverNumber": "16", "LapNumber": 70, "Stint": 6, "Compound": "MEDIUM", "PitOutTime": pd.Timedelta(seconds=3), "TrackStatus": "SC"},
        ]
    )

    stints = _extract_driver_actual_strategy(laps)
    results = pd.DataFrame(
        [{"DriverNumber": 16, "Position": 1, "TotalTime": pd.Timedelta(seconds=6000), "Abbreviation": "LEC"}]
    )
    summary_stints = _build_driver_race_summary(results, laps, total_race_laps=70)[0]["strategy"]["stints"]

    expected = [
        {"stint": 1, "compound": "MEDIUM", "start_lap": 65, "end_lap": 67, "total_laps": 3},
        {"stint": 2, "compound": "MEDIUM", "start_lap": 68, "end_lap": 70, "total_laps": 3},
    ]
    assert stints == expected
    assert summary_stints == expected


def test_bahrain_lap_distance_produces_realistic_leclerc_benchmark_delta() -> None:
    circuit = get_circuit_metadata("Bahrain Grand Prix")
    models = {
        "MEDIUM": {"base_pace": 95.0, "deg_rate": 0.102828, "deg_rate_per_km": 0.019},
        "HARD": {"base_pace": 96.0, "deg_rate": 0.064944, "deg_rate_per_km": 0.012},
    }

    actual_stints = [
        {"start_lap": 1, "end_lap": 21, "compound": "MEDIUM"},
        {"start_lap": 22, "end_lap": 57, "compound": "HARD"},
    ]
    actual_stop = [{"lap": 21, "compound": "HARD"}]
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=5544.4,
        starting_compound="MEDIUM",
        pit_stops=actual_stop,
        driver_actual_stops=1,
        driver_actual_stints=actual_stints,
        driver_actual_pit_stops=actual_stop,
    )

    assert circuit["lap_length_km"] == 5.412
    assert result["lap_length_km"] == 5.412
    assert result["total_distance_km"] == 308.484
    assert result["delta_seconds"] == 0.0


def test_suzuka_extra_stop_charges_full_pit_loss_and_realistic_delta() -> None:
    actual_stints = [
        {"start_lap": 1, "end_lap": 16, "compound": "SOFT"},
        {"start_lap": 17, "end_lap": 53, "compound": "HARD"},
    ]
    actual_stop = [{"lap": 16, "compound": "HARD"}]

    result = simulate_race_strategy(
        grand_prix="Japanese Grand Prix",
        driver_actual_time_s=5000.0,
        starting_compound="SOFT",
        pit_stops=[{"lap": 16, "compound": "HARD"}, {"lap": 46, "compound": "SOFT"}],
        driver_actual_stops=1,
        driver_actual_stints=actual_stints,
        driver_actual_pit_stops=actual_stop,
    )

    assert result["additional_pit_loss_seconds"] == 28.0
    assert result["total_pit_loss"] == 56.0
    assert result["pit_lane_transit_loss"] == 51.0
    assert result["stationary_pit_loss"] == 5.0
    assert 9.5 <= result["delta_seconds"] <= 13.0


def test_monza_high_wear_soft_extra_stop_is_slow_with_full_pit_loss() -> None:
    actual_stints = [
        {"start_lap": 1, "end_lap": 18, "compound": "SOFT"},
        {"start_lap": 19, "end_lap": 53, "compound": "HARD"},
    ]
    actual_stop = [{"lap": 18, "compound": "HARD"}]

    result = simulate_race_strategy(
        grand_prix="Italian Grand Prix",
        driver_actual_time_s=5000.0,
        starting_compound="SOFT",
        pit_stops=[{"lap": 18, "compound": "HARD"}, {"lap": 38, "compound": "SOFT"}],
        driver_actual_stops=1,
        driver_actual_stints=actual_stints,
        driver_actual_pit_stops=actual_stop,
    )

    assert result["additional_pit_loss_seconds"] == 28.0
    assert 20.0 <= result["delta_seconds"] <= 25.0


def test_race_summary_removes_slow_stop_and_served_penalty_from_clean_time() -> None:
    results = pd.DataFrame(
        [
            {
                "DriverNumber": 16,
                "Position": 1,
                "Time": pd.Timedelta(seconds=1000),
                "TotalTime": pd.Timedelta(seconds=1000),
                "Abbreviation": "LEC",
                "TeamName": "Ferrari",
                "Status": "Finished (5 seconds time penalty)",
            }
        ]
    )
    laps = pd.DataFrame(
        [
            {"DriverNumber": "16", "Stint": 1, "Compound": "MEDIUM", "LapNumber": 1, "LapTime": pd.Timedelta(seconds=90), "PitInTime": pd.NaT, "PitOutTime": pd.NaT, "PitDuration": pd.NaT, "TrackStatus": "GREEN"},
            {"DriverNumber": "16", "Stint": 1, "Compound": "MEDIUM", "LapNumber": 21, "LapTime": pd.Timedelta(seconds=90), "PitInTime": pd.Timedelta(seconds=100), "PitOutTime": pd.Timedelta(seconds=128), "PitDuration": 8.0, "TrackStatus": "GREEN"},
            {"DriverNumber": "16", "Stint": 2, "Compound": "HARD", "LapNumber": 22, "LapTime": pd.Timedelta(seconds=90), "PitInTime": pd.NaT, "PitOutTime": pd.NaT, "PitDuration": pd.NaT, "TrackStatus": "GREEN"},
            {"DriverNumber": "16", "Stint": 2, "Compound": "HARD", "LapNumber": 53, "LapTime": pd.Timedelta(seconds=90), "PitInTime": pd.NaT, "PitOutTime": pd.NaT, "PitDuration": pd.NaT, "TrackStatus": "GREEN"},
        ]
    )

    summary = _build_driver_race_summary(results, laps, total_race_laps=53, normal_pit_loss_seconds=28.0)[0]

    assert summary["total_time_seconds"] == 1000.0
    assert summary["incident_adjustment_seconds"] == 10.5
    assert summary["driver_clean_race_time_seconds"] == 989.5
    assert [anomaly["label"] for anomaly in summary["pit_anomalies"]] == [
        "Slow Pit Stop: +5.5s",
        "+5.0s Penalty Served",
    ]
