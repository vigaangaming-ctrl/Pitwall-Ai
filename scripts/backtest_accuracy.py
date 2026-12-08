from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Any, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.calibration import calibrate_session_physics
from engine.post_race_pipeline import (
    _normalize_compound,
    process_completed_race,
)
from engine.simulator import (
    _cliff_penalty_seconds,
    _out_lap_warmup_penalty,
    _pit_loss_for_lap,
    predict_base_lap,
    simulate_race_strategy,
)
from engine.tyre_config import COMPOUND_CONFIG, get_tyre_windows

ZERO_DELTA_LIMIT_SECONDS = 0.05
DRY_MAE_LIMIT_SECONDS = 2.5
MIXED_MAE_LIMIT_SECONDS = 5.0
POSITION_ACCURACY_LIMIT = 85.0


@dataclass(frozen=True)
class RaceSpec:
    year: int
    round_number: int
    label: str
    profile: str


QUICK_SUITE = (
    RaceSpec(2024, 1, "Bahrain Grand Prix", "dry high-degradation"),
    RaceSpec(2025, 8, "Monaco Grand Prix", "street circuit / safety car"),
    RaceSpec(2025, 12, "British Grand Prix", "wet / mixed"),
)

FULL_SUITE = (
    RaceSpec(2024, 1, "Bahrain Grand Prix", "dry high-degradation"),
    RaceSpec(2024, 16, "Italian Grand Prix", "low-degradation / slipstream"),
    RaceSpec(2024, 8, "Monaco Grand Prix", "street circuit"),
    RaceSpec(2024, 17, "Azerbaijan Grand Prix", "street circuit / safety car"),
    RaceSpec(2024, 18, "Singapore Grand Prix", "street circuit"),
    RaceSpec(2024, 21, "São Paulo Grand Prix", "wet / mixed"),
    RaceSpec(2024, 12, "British Grand Prix", "mixed weather"),
    RaceSpec(2025, 4, "Bahrain Grand Prix", "high-degradation / safety car"),
)


def parse_race_specs(value: str) -> tuple[RaceSpec, ...]:
    races: list[RaceSpec] = []
    for token in value.split(","):
        parts = token.strip().split(":")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"Invalid race selector {token!r}; expected YEAR:ROUND."
            )
        try:
            year, round_number = (int(part) for part in parts)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid race selector {token!r}; YEAR and ROUND must be integers."
            ) from exc
        if year < 1950 or not 1 <= round_number <= 30:
            raise argparse.ArgumentTypeError(
                f"Race selector {token!r} is outside supported year/round ranges."
            )
        races.append(
            RaceSpec(year, round_number, f"Round {round_number}", "custom")
        )
    if not races:
        raise argparse.ArgumentTypeError("At least one race is required.")
    return tuple(races)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_metric(value: Any, decimals: int = 2) -> str:
    number = _finite(value)
    return f"{number:.{decimals}f}" if number is not None else "N/A"


def _format_metric_with_unit(
    value: Any,
    unit: str,
    decimals: int = 2,
) -> str:
    metric = _format_metric(value, decimals)
    return metric if metric == "N/A" else f"{metric}{unit}"


def _is_verified_major_pit_incident(anomaly: dict[str, Any]) -> bool:
    stationary = _finite(anomaly.get("stationary_duration_seconds"))
    incident_type = str(anomaly.get("type", "")).upper()
    loss = _finite(anomaly.get("time_loss_seconds"))
    return bool(
        (stationary is not None and stationary > 10.0)
        or (
            incident_type in {"WING_CHANGE", "TIME_PENALTY", "DRIVE_THROUGH"}
            and loss is not None
            and loss > 10.0
        )
    )


def _race_category(surface: Sequence[str], statuses: Sequence[str]) -> str:
    if any(str(state).upper() in {"WET", "DAMP"} for state in surface) or any(
        str(status).upper() in {"SC", "VSC"} for status in statuses
    ):
        return "mixed_sc"
    return "dry"


def _first_five_clean_laps(
    session_laps: pd.DataFrame,
    driver_number: str,
    track_status_by_lap: Sequence[str],
) -> list[dict[str, Any]]:
    if session_laps.empty or "DriverNumber" not in session_laps.columns:
        return []
    rows = session_laps[session_laps["DriverNumber"].astype(str) == str(driver_number)].copy()
    if rows.empty:
        return []
    rows["_lap_number"] = pd.to_numeric(rows.get("LapNumber"), errors="coerce")
    rows["_lap_time_s"] = pd.to_timedelta(rows.get("LapTime"), errors="coerce").dt.total_seconds()
    rows = rows.sort_values("_lap_number", kind="mergesort")
    clean: list[dict[str, Any]] = []
    derived_compound = "MEDIUM"
    derived_age = 0
    for _, row in rows.iterrows():
        lap_value = _finite(row.get("_lap_number"))
        lap_time = _finite(row.get("_lap_time_s"))
        if lap_value is None or lap_time is None or not 45 <= lap_time <= 180:
            continue
        lap = int(lap_value)
        if not 2 <= lap <= len(track_status_by_lap):
            continue
        if str(track_status_by_lap[lap - 1]).upper() != "GREEN":
            continue
        if pd.notna(row.get("PitInTime")) or pd.notna(row.get("PitOutTime")):
            continue
        compound = _normalize_compound(row.get("Compound"))
        if compound not in COMPOUND_CONFIG:
            continue
        if compound != derived_compound:
            derived_compound = compound
            derived_age = 0
        tyre_life = _finite(row.get("TyreLife"))
        age = max(0, int(tyre_life) - 1) if tyre_life is not None else derived_age + 1
        derived_age = age
        clean.append(
            {
                "lap": lap,
                "lap_time": lap_time,
                "compound": compound,
                "tyre_age": age,
                "stint": (
                    int(_finite(row.get("Stint")))
                    if _finite(row.get("Stint")) is not None
                    else None
                ),
            }
        )
        if len(clean) == 5:
            break
    return clean


def _estimate_driver_base_pace(
    clean_laps: Sequence[dict[str, Any]],
    physics: dict[str, Any],
    windows: dict[str, dict[str, int]],
    surfaces: Sequence[str],
    total_laps: int,
    field_shock_by_lap: dict[int, float] | None = None,
) -> float | None:
    if len(clean_laps) < 5:
        return None
    offsets = physics["compound_offsets"]
    k1 = physics["k1"]
    k2 = physics["k2"]
    estimates: list[float] = []
    for lap in clean_laps:
        compound = lap["compound"]
        lap_number = lap["lap"]
        surface = surfaces[lap_number - 1]
        modeled = predict_base_lap(
            lap_number,
            total_laps,
            compound,
            float(lap["tyre_age"]),
            surface,
            {
                "base_lap_time": 0.0,
                "beta_fuel": float(physics.get("beta_fuel", 0.033)),
                "beta_evo": float(physics.get("beta_evo", 0.015)),
                "compound_offsets": offsets,
                "k1": k1,
                "k2": k2,
                "cliff_laps": {
                    name: int(window["cliff_lap"])
                    for name, window in windows.items()
                },
            },
        )
        field_shock = (field_shock_by_lap or {}).get(lap_number, 0.0)
        estimates.append(float(lap["lap_time"]) - modeled - field_shock)
    return _huber_location(estimates)


def _huber_location(values: Sequence[float]) -> float:
    center = median(values)
    deviations = [abs(value - center) for value in values]
    scale = 1.4826 * median(deviations)
    if scale <= 1e-9:
        return center
    cutoff = 1.345 * scale
    weighted_sum = 0.0
    total_weight = 0.0
    for value in values:
        deviation = abs(value - center)
        weight = 1.0 if deviation <= cutoff else cutoff / deviation
        weighted_sum += value * weight
        total_weight += weight
    return weighted_sum / total_weight


def _physics_params(
    physics: dict[str, Any],
    windows: dict[str, dict[str, int]],
    base_pace: float = 0.0,
) -> dict[str, Any]:
    return {
        "base_lap_time": base_pace,
        "beta_fuel": float(physics.get("beta_fuel", 0.033)),
        "beta_evo": float(physics.get("beta_evo", 0.015)),
        "compound_offsets": physics["compound_offsets"],
        "k1": physics["k1"],
        "k2": physics["k2"],
        "cliff_laps": {
            name: int(window["cliff_lap"])
            for name, window in windows.items()
        },
    }


def _field_shock_by_lap(
    session_laps: pd.DataFrame,
    driver_lap_baselines: dict[str, list[dict[str, Any]]],
    held_out_driver: str,
    driver_laps_completed: dict[str, int],
    physics: dict[str, Any],
    windows: dict[str, dict[str, int]],
    surfaces: Sequence[str],
    statuses: Sequence[str],
    total_laps: int,
) -> dict[int, float]:
    """Estimate shared lap effects using only reconstructed non-pit peer laps."""
    if session_laps.empty or "DriverNumber" not in session_laps.columns:
        return {}
    params = _physics_params(physics, windows)
    residuals_by_lap: dict[int, list[float]] = {}
    for driver_number, baseline_rows in driver_lap_baselines.items():
        number = str(driver_number)
        if number == str(held_out_driver):
            continue
        active_laps = min(
            max(int(driver_laps_completed.get(number, len(baseline_rows))), 0),
            total_laps,
            len(baseline_rows),
        )
        if active_laps == 0:
            continue
        driver_rows = session_laps[
            session_laps["DriverNumber"].astype(str) == number
        ]
        clean_laps = _first_five_clean_laps(driver_rows, number, statuses)
        alpha = _estimate_driver_base_pace(
            clean_laps,
            physics,
            windows,
            surfaces,
            total_laps,
        )
        if alpha is None:
            continue
        for row in baseline_rows[:active_laps]:
            lap_value = _finite(row.get("lap"))
            if lap_value is None:
                continue
            lap = int(lap_value)
            if not 1 <= lap <= total_laps:
                continue
            lap_time = _finite(row.get("actual_lap_time"))
            if lap_time is None or not 45.0 <= lap_time <= 240.0:
                continue
            if row.get("is_pit_in") or row.get("is_pit_out"):
                continue
            compound = _normalize_compound(row.get("actual_compound"))
            if compound not in COMPOUND_CONFIG:
                continue
            age = max(0.0, float(row.get("actual_tyre_age") or 0.0))
            modeled = predict_base_lap(
                lap,
                total_laps,
                compound,
                float(age),
                str(surfaces[lap - 1]).upper(),
                params,
            )
            residuals_by_lap.setdefault(lap, []).append(lap_time - modeled - alpha)
    return {
        lap: median(residuals)
        for lap, residuals in residuals_by_lap.items()
        if residuals
    }


def _leave_one_driver_out_physics(
    session: Any,
    driver_number: str,
    race: RaceSpec,
    circuit: str,
    lap_length_km: float,
    total_laps: int,
) -> dict[str, Any]:
    training_laps = session.laps[
        session.laps["DriverNumber"].astype(str) != str(driver_number)
    ].copy()
    filtered_session = SimpleNamespace(laps=training_laps, total_laps=total_laps)
    circuit_meta = {
        "circuit": circuit,
        "grand_prix": f"{race.year} {race.round_number} LODO exclude {driver_number}",
        "year": race.year,
        "lap_length_km": lap_length_km,
        "total_laps": total_laps,
    }
    return calibrate_session_physics(
        filtered_session,
        circuit_meta,
        {name: dict(profile) for name, profile in COMPOUND_CONFIG.items()},
    )


def _actual_stops_and_stints(
    summary: dict[str, Any],
    lap_baseline: Sequence[dict[str, Any]] | None = None,
    laps_completed: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    strategy = summary.get("strategy") or {}
    stints = [
        stint
        for stint in strategy.get("stints", [])
        if _normalize_compound(stint.get("compound")) in COMPOUND_CONFIG
    ]
    stops = [
        {
            "lap": int(stop["lap"]),
            "compound": str(stop["compound"]).upper(),
        }
        for stop in strategy.get("pit_stops", [])
        if _finite(stop.get("lap")) is not None
        and _normalize_compound(stop.get("compound")) in COMPOUND_CONFIG
    ]
    if lap_baseline:
        completed = min(
            len(lap_baseline),
            max(0, laps_completed if laps_completed is not None else len(lap_baseline)),
        )
        observed_laps = list(lap_baseline[:completed])
        pit_laps = [
            index + 1
            for index, row in enumerate(observed_laps[:-1])
            if row.get("is_pit_in")
        ]
        if pit_laps:
            derived_stops = [
                {
                    "lap": lap,
                    "compound": _normalize_compound(
                        observed_laps[lap].get("actual_compound")
                    ),
                }
                for lap in pit_laps
            ]
            if all(stop["compound"] in COMPOUND_CONFIG for stop in derived_stops):
                boundaries = [
                    (
                        1,
                        _normalize_compound(observed_laps[0].get("actual_compound")),
                    ),
                    *(
                        (
                            lap + 1,
                            _normalize_compound(
                                observed_laps[lap].get("actual_compound")
                            ),
                        )
                        for lap in pit_laps
                    ),
                ]
                derived_stints = [
                    {
                        "stint": index + 1,
                        "compound": str(compound),
                        "start_lap": start_lap,
                        "end_lap": (
                            boundaries[index + 1][0] - 1
                            if index + 1 < len(boundaries)
                            else completed
                        ),
                        "total_laps": (
                            boundaries[index + 1][0] - start_lap
                            if index + 1 < len(boundaries)
                            else completed - start_lap + 1
                        ),
                    }
                    for index, (start_lap, compound) in enumerate(boundaries)
                ]
                return derived_stops, derived_stints
    return stops, stints


def _predict_driver_race_time(
    *,
    grand_prix: str,
    clean_laps: Sequence[dict[str, Any]],
    physics: dict[str, Any],
    lap_baseline: Sequence[dict[str, Any]],
    pit_stops: Sequence[dict[str, Any]],
    stints: Sequence[dict[str, Any]],
    surfaces: Sequence[str],
    statuses: Sequence[str],
    race_flags: Sequence[dict[str, Any]],
    lap_length_km: float,
    green_pit_loss: float,
    track_temp_c: float | None,
    total_laps: int,
    laps_completed: int,
    session_laps: pd.DataFrame | None = None,
    driver_number: str | None = None,
    driver_lap_baselines: dict[str, list[dict[str, Any]]] | None = None,
    driver_laps_completed: dict[str, int] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> float | None:
    windows = get_tyre_windows(total_laps, lap_length_km)
    field_shock = (
        _field_shock_by_lap(
            session_laps,
            driver_lap_baselines or {},
            str(driver_number),
            driver_laps_completed or {},
            physics,
            windows,
            surfaces,
            statuses,
            total_laps,
        )
        if session_laps is not None and driver_number is not None
        else {}
    )
    base_pace = _estimate_driver_base_pace(
        clean_laps,
        physics,
        windows,
        surfaces,
        total_laps,
        field_shock,
    )
    if base_pace is None:
        return None

    params = _physics_params(physics, windows, base_pace)
    modeled_laps = min(total_laps, max(0, int(laps_completed)))
    if modeled_laps <= 0 or len(lap_baseline) < modeled_laps:
        return None

    pit_loss_by_lap: dict[int, float] = {}
    for stop in pit_stops:
        lap = int(stop["lap"])
        if 1 <= lap <= modeled_laps:
            pit_loss_by_lap[lap] = _pit_loss_for_lap(
                lap, list(race_flags), green_pit_loss, list(statuses)
            )
    pit_loss = sum(pit_loss_by_lap.values())

    lap_total = 0.0
    synthetic_baseline: list[dict[str, Any]] = []
    lap_predictions: list[dict[str, Any]] = []
    component_params = {**params, "base_lap_time": 0.0}
    modeled_baseline = lap_baseline[:modeled_laps]
    for row in modeled_baseline:
        lap = int(row["lap"])
        compound = _normalize_compound(row.get("actual_compound"))
        if compound not in COMPOUND_CONFIG:
            return None
        surface = surfaces[lap - 1] if lap <= len(surfaces) else "DRY"
        age = max(0.0, float(row.get("actual_tyre_age") or 0.0))
        modeled_pace = predict_base_lap(
            lap,
            total_laps,
            compound,
            age,
            surface,
            component_params,
        )
        if compound in {"SOFT", "MEDIUM", "HARD"}:
            surface_penalty = (
                22.0 if surface == "WET" else 6.5 if surface == "DAMP" else 0.0
            )
        elif surface == "DRY":
            surface_penalty = 4.0 if compound == "INTERMEDIATE" else 7.5
        elif surface == "DAMP" and compound == "WET":
            surface_penalty = 2.5
        else:
            surface_penalty = 0.0
        cliff_penalty = _cliff_penalty_seconds(
            age,
            float(params["cliff_laps"][compound]),
            float(params["k2"].get(compound, 0.01)),
        )
        base_lap_time = modeled_pace - surface_penalty - cliff_penalty
        shock = field_shock.get(lap, 0.0)
        predicted_lap_time = (
            base_lap_time + base_pace + shock + surface_penalty + cliff_penalty
        )
        lap_total += predicted_lap_time
        warmup = 0.0
        if any(int(stop["lap"]) == lap - 1 for stop in pit_stops):
            warmup = _out_lap_warmup_penalty(compound, track_temp_c)
            predicted_lap_time += warmup
            lap_total += warmup
        synthetic_baseline.append(
            {
                **row,
                "actual_lap_time": predicted_lap_time,
                "actual_compound": compound,
            }
        )
        lap_predictions.append(
            {
                "lap": lap,
                "compound": compound,
                "base_lap_time": base_lap_time,
                "surface_penalty": surface_penalty,
                "cliff_penalty": cliff_penalty,
                "predicted_lap_time": predicted_lap_time,
                "field_shock": shock,
                "warmup": warmup,
                "actual_lap_time": _finite(row.get("actual_lap_time")),
                "status": str(statuses[lap - 1]).upper(),
                "surface": str(surface).upper(),
                "pit_in": bool(row.get("is_pit_in")),
                "pit_out": bool(row.get("is_pit_out")),
                "pit_loss": pit_loss_by_lap.get(lap, 0.0),
            }
        )

    predicted_benchmark = lap_total + pit_loss
    lodo_simulation = simulate_race_strategy(
        grand_prix=grand_prix,
        driver_actual_time_s=predicted_benchmark,
        starting_compound=str(stints[0]["compound"]).upper(),
        pit_stops=list(pit_stops),
        flag_windows=list(race_flags),
        driver_actual_stops=len(pit_stops),
        driver_actual_stints=[
            {
                **stint,
                "end_lap": min(int(stint["end_lap"]), modeled_laps),
                "total_laps": min(int(stint["end_lap"]), modeled_laps)
                - int(stint["start_lap"])
                + 1,
            }
            for stint in stints
            if int(stint["start_lap"]) <= modeled_laps
        ],
        driver_actual_pit_stops=list(pit_stops),
        track_temp_c=track_temp_c,
        is_wet_track=any(str(state).upper() == "WET" for state in surfaces),
        surface_state=list(surfaces[:modeled_laps]),
        driver_lap_baseline=synthetic_baseline,
        total_laps_override=modeled_laps,
        green_flag_pit_loss_seconds=green_pit_loss,
        track_status_by_lap=list(statuses[:modeled_laps]),
        calibrated_physics=physics,
    )
    if diagnostics is not None:
        lap_breakdown = lodo_simulation.get("lap_breakdown", [])
        predicted_benchmark = lap_total + pit_loss
        diagnostics.update(
            {
                "alpha_d": base_pace,
                "field_shock_by_lap": field_shock,
                "lap_predictions": lap_predictions,
                "pit_loss_seconds": pit_loss,
                "sim_laps": len(lap_predictions),
                "base_lap_sum": sum(
                    float(row["base_lap_time"]) for row in lap_predictions
                ),
                "alpha_d_sum": base_pace * modeled_laps,
                "field_shock_sum": sum(
                    float(row["field_shock"]) for row in lap_predictions
                ),
                "surface_penalty_sum": sum(
                    float(row["surface_penalty"]) for row in lap_predictions
                ),
                "cliff_penalty_sum": sum(
                    float(row["cliff_penalty"]) for row in lap_predictions
                ),
                "warmup_sum": sum(
                    float(row["warmup"]) for row in lap_predictions
                ),
                "pit_delta_sum": sum(
                    float(row.get("pit_delta_seconds", 0.0))
                    for row in lap_breakdown
                ),
                "traffic_loss_sum": sum(
                    float(row.get("traffic_delta_seconds", 0.0))
                    for row in lap_breakdown
                ),
                "spacing_correction_sum": sum(
                    float(row.get("safety_car_spacing_adjustment_seconds", 0.0))
                    for row in lap_breakdown
                ),
                "simulator_adjustment_seconds": (
                    float(lodo_simulation["simulated_time_seconds"])
                    - predicted_benchmark
                ),
            }
        )
    return float(lodo_simulation["simulated_time_seconds"])


def _run_exact_identity_suite(
    race_data: dict[str, Any],
) -> list[dict[str, Any]]:
    payload = race_data["payload"]
    results: list[dict[str, Any]] = []
    summaries = {
        str(row.get("driver_number")): row
        for row in payload.get("race_summary", [])
        if not row.get("is_dnf")
    }
    for classification in payload.get("baseline_classification", []):
        if classification.get("is_dnf"):
            continue
        number = str(classification.get("driver_number"))
        summary = summaries.get(number)
        baseline = payload.get("driver_lap_baselines", {}).get(number)
        if summary is None or not baseline:
            results.append(
                {
                    "driver_number": number,
                    "driver": classification.get("code", number),
                    "position": classification.get("position"),
                    "passed": False,
                    "error": "Missing classified-driver strategy or lap baseline.",
                }
            )
            continue
        completed_laps = min(
            int(payload["total_laps"]),
            max(0, int(classification.get("laps_completed") or payload["total_laps"])),
        )
        stops, stints = _actual_stops_and_stints(
            summary, baseline, completed_laps
        )
        if not stints:
            results.append(
                {
                    "driver_number": number,
                    "driver": classification.get("code", number),
                    "position": classification.get("position"),
                    "passed": False,
                    "error": "No valid executed stints were available.",
                }
            )
            continue
        simulation = simulate_race_strategy(
            grand_prix=payload["circuit"],
            driver_actual_time_s=sum(
                float(row["actual_lap_time"])
                for row in baseline[:completed_laps]
                if _finite(row.get("actual_lap_time")) is not None
            ),
            starting_compound=str(stints[0]["compound"]).upper(),
            pit_stops=stops,
            flag_windows=payload.get("race_flags"),
            driver_actual_stops=len(stops),
            driver_actual_stints=stints,
            driver_actual_pit_stops=stops,
            track_temp_c=_finite(payload.get("weather_summary", {}).get("track_temp_c")),
            is_wet_track=any(
                str(surface).upper() == "WET" for surface in payload.get("surface_state", [])
            ),
            surface_state=payload.get("surface_state", [])[:completed_laps],
            driver_lap_baseline=baseline[:completed_laps],
            total_laps_override=completed_laps,
            green_flag_pit_loss_seconds=float(payload["green_flag_pit_loss_seconds"]),
            track_status_by_lap=payload.get("track_status_by_lap", [])[:completed_laps],
            calibrated_physics=payload.get("calibrated_physics"),
        )
        delta = float(simulation["total_net_delta"])
        results.append(
            {
                "driver_number": number,
                "driver": classification.get("code", number),
                "position": classification.get("position"),
                "delta_seconds": delta,
                "passed": abs(delta) <= ZERO_DELTA_LIMIT_SECONDS,
            }
        )
    return results


def _run_lodo_suite(race_data: dict[str, Any], race: RaceSpec) -> list[dict[str, Any]]:
    payload = race_data["payload"]
    session = race_data["session"]
    laps = session.laps
    surface = payload.get("surface_state") or ["DRY"] * int(payload["total_laps"])
    statuses = payload.get("track_status_by_lap") or ["GREEN"] * int(payload["total_laps"])
    summaries = {
        str(row.get("driver_number")): row
        for row in payload.get("race_summary", [])
        if not row.get("is_dnf")
    }
    predictions: list[dict[str, Any]] = []
    driver_laps_completed = {
        str(row.get("driver_number")): int(
            row.get("laps_completed")
            if row.get("laps_completed") is not None
            else payload["total_laps"]
        )
        for row in payload.get("baseline_classification", [])
        if row.get("driver_number") is not None
    }
    for classification in payload.get("baseline_classification", []):
        if classification.get("is_dnf"):
            continue
        number = str(classification.get("driver_number"))
        summary = summaries.get(number)
        baseline = payload.get("driver_lap_baselines", {}).get(number)
        if summary is None or not baseline:
            predictions.append(
                {
                    "driver_number": number,
                    "driver": classification.get("code", number),
                    "position": classification.get("position"),
                    "error": "Missing classified-driver strategy or lap baseline.",
                }
            )
            continue
        physics = _leave_one_driver_out_physics(
            session,
            number,
            race,
            payload["circuit"],
            float(payload["lap_length_km"]),
            int(payload["total_laps"]),
        )
        clean_laps = _first_five_clean_laps(laps, number, statuses)
        completed_laps = min(
            int(payload["total_laps"]),
            max(0, int(classification.get("laps_completed") or payload["total_laps"])),
        )
        stops, stints = _actual_stops_and_stints(
            summary, baseline, completed_laps
        )
        if not stints:
            predictions.append(
                {
                    "driver_number": number,
                    "driver": classification.get("code", number),
                    "position": classification.get("position"),
                    "error": "No valid executed stints were available.",
                }
            )
            continue
        prediction_diagnostics: dict[str, Any] = {}
        predicted_time = _predict_driver_race_time(
            grand_prix=payload["circuit"],
            clean_laps=clean_laps,
            physics=physics,
            lap_baseline=baseline,
            pit_stops=stops,
            stints=stints,
            surfaces=surface,
            statuses=statuses,
            race_flags=payload.get("race_flags", []),
            lap_length_km=float(payload["lap_length_km"]),
            green_pit_loss=float(payload["green_flag_pit_loss_seconds"]),
            track_temp_c=_finite(payload.get("weather_summary", {}).get("track_temp_c")),
            total_laps=int(payload["total_laps"]),
            laps_completed=int(classification.get("laps_completed") or payload["total_laps"]),
            session_laps=laps,
            driver_number=number,
            driver_lap_baselines=payload["driver_lap_baselines"],
            driver_laps_completed=driver_laps_completed,
            diagnostics=prediction_diagnostics,
        )
        actual_time = sum(
            float(row["actual_lap_time"])
            for row in baseline[:completed_laps]
            if _finite(row.get("actual_lap_time")) is not None
        )
        actual_position = _finite(classification.get("position"))
        if predicted_time is None or actual_time is None or actual_position is None:
            predictions.append(
                {
                    "driver_number": number,
                    "driver": classification.get("code", number),
                    "position": classification.get("position"),
                    "error": "Insufficient first-five clean laps or race-time data.",
                }
            )
            continue
        lap_predictions = prediction_diagnostics["lap_predictions"]
        error_buckets = {
            "Lap 1": 0.0,
            "Pit laps": 0.0,
            "SC/VSC laps": 0.0,
            "WET/DAMP laps": 0.0,
            "Green dry laps": 0.0,
            "Other laps": 0.0,
        }
        five_lap_errors: list[dict[str, Any]] = []
        clean_pace_absolute_error_sum = 0.0
        clean_pace_lap_count = 0
        for lap_prediction in lap_predictions:
            lap = int(lap_prediction["lap"])
            actual_lap = lap_prediction["actual_lap_time"]
            if actual_lap is None:
                continue
            if (
                lap > 1
                and lap_prediction["status"] == "GREEN"
                and not lap_prediction["pit_in"]
                and not lap_prediction["pit_out"]
            ):
                clean_pace_absolute_error_sum += abs(
                    float(lap_prediction["predicted_lap_time"])
                    - float(actual_lap)
                )
                clean_pace_lap_count += 1
            error = (
                float(lap_prediction["predicted_lap_time"])
                + float(lap_prediction["pit_loss"])
                - actual_lap
            )
            if lap == 1:
                category = "Lap 1"
            elif lap_prediction["pit_in"] or lap_prediction["pit_out"]:
                category = "Pit laps"
            elif lap_prediction["status"] in {"SC", "VSC"}:
                category = "SC/VSC laps"
            elif lap_prediction["surface"] in {"WET", "DAMP"}:
                category = "WET/DAMP laps"
            elif (
                lap_prediction["surface"] == "DRY"
                and lap_prediction["status"] == "GREEN"
            ):
                category = "Green dry laps"
            else:
                category = "Other laps"
            error_buckets[category] += error
            bin_start = ((lap - 1) // 5) * 5 + 1
            five_lap_errors.append(
                {
                    "lap_range": f"{bin_start}-{min(bin_start + 4, completed_laps)}",
                    "lap": lap,
                    "error_seconds": round(error, 4),
                }
            )
        top_lap_errors = sorted(
            (
                {
                    "lap": int(row["lap"]),
                    "actual_lap_time": row["actual_lap_time"],
                    "sim_lap_time": round(
                        float(row["predicted_lap_time"])
                        + float(row["pit_loss"]),
                        4,
                    ),
                    "error_seconds": round(
                        float(row["predicted_lap_time"])
                        + float(row["pit_loss"])
                        - float(row["actual_lap_time"]),
                        4,
                    ),
                    "track_status": row["status"],
                    "surface": row["surface"],
                    "compound": row["compound"],
                    "pit_in": row["pit_in"],
                    "pit_out": row["pit_out"],
                }
                for row in lap_predictions
                if row["actual_lap_time"] is not None
            ),
            key=lambda row: abs(float(row["error_seconds"])),
            reverse=True,
        )[:5]
        five_lap_bins: dict[str, float] = {}
        for bin_row in five_lap_errors:
            lap_range = str(bin_row["lap_range"])
            five_lap_bins[lap_range] = five_lap_bins.get(lap_range, 0.0) + float(
                bin_row["error_seconds"]
            )
        if lap_predictions:
            error_buckets["Other laps"] += float(
                prediction_diagnostics["simulator_adjustment_seconds"]
            )
        pit_anomalies = summary.get("pit_anomalies") or []
        major_pit_incident = any(
            _is_verified_major_pit_incident(anomaly)
            for anomaly in pit_anomalies
        )
        anomaly_notes = [
            (
                f"{anomaly.get('label') or anomaly.get('type') or 'Pit/penalty anomaly'}"
                + (
                    f" ({float(anomaly['stationary_duration_seconds']):.1f}s stationary)"
                    if _finite(anomaly.get("stationary_duration_seconds")) is not None
                    else ""
                )
            )
            for anomaly in pit_anomalies
            if (
                _finite(anomaly.get("stationary_duration_seconds")) is not None
                and float(anomaly["stationary_duration_seconds"]) >= 7.0
            )
            or str(anomaly.get("type", "")).upper()
            in {"WING_CHANGE", "TIME_PENALTY", "DRIVE_THROUGH"}
        ]
        incident_loss = sum(
            float(anomaly.get("time_loss_seconds", 0.0))
            for anomaly in pit_anomalies
            if (
                (
                    _finite(anomaly.get("stationary_duration_seconds")) is not None
                    and float(anomaly["stationary_duration_seconds"]) >= 7.0
                )
                or str(anomaly.get("type", "")).upper()
                in {"WING_CHANGE", "TIME_PENALTY", "DRIVE_THROUGH"}
            )
            and _finite(anomaly.get("time_loss_seconds")) is not None
        )
        physics_adjusted_error = predicted_time - (actual_time - incident_loss)
        predictions.append(
            {
                "race": race.label,
                "driver_number": number,
                "driver": classification.get("code", number),
                "actual_position": int(actual_position),
                "laps_completed": completed_laps,
                "actual_completed_laps": completed_laps,
                "actual_time_seconds": actual_time,
                "predicted_time_seconds": predicted_time,
                "absolute_error_seconds": abs(predicted_time - actual_time),
                "signed_error_seconds": predicted_time - actual_time,
                "clean_pace_lap_count": clean_pace_lap_count,
                "clean_pace_absolute_error_sum_seconds": round(
                    clean_pace_absolute_error_sum, 4
                ),
                "per_lap_clean_pace_mae_seconds": (
                    clean_pace_absolute_error_sum / clean_pace_lap_count
                    if clean_pace_lap_count
                    else None
                ),
                "incident_clean_excluded": major_pit_incident,
                "predicted_position": None,
                "position_error": None,
                "race_category": _race_category(surface, statuses),
                "classification_time_seconds": _finite(classification.get("actual_time")),
                "alpha_d_seconds": prediction_diagnostics["alpha_d"],
                "field_shock_lap_count": len(
                    prediction_diagnostics["field_shock_by_lap"]
                ),
                "sim_laps": prediction_diagnostics["sim_laps"],
                "pit_loss_seconds": round(
                    prediction_diagnostics["pit_loss_seconds"], 4
                ),
                "component_error_attribution": {
                    "actual_completed_laps": completed_laps,
                    "sim_laps": prediction_diagnostics["sim_laps"],
                    "actual_total_time": round(actual_time, 4),
                    "lodo_sim_total_time": round(predicted_time, 4),
                    "base_lap_sum": round(
                        prediction_diagnostics["base_lap_sum"], 4
                    ),
                    "alpha_d_sum": round(
                        prediction_diagnostics["alpha_d_sum"], 4
                    ),
                    "field_shock_sum": round(
                        prediction_diagnostics["field_shock_sum"], 4
                    ),
                    "pit_delta_sum": round(
                        prediction_diagnostics["pit_delta_sum"], 4
                    ),
                    "pit_loss_sum": round(
                        prediction_diagnostics["pit_loss_seconds"], 4
                    ),
                    "surface_penalty_sum": round(
                        prediction_diagnostics["surface_penalty_sum"], 4
                    ),
                    "cliff_penalty_sum": round(
                        prediction_diagnostics["cliff_penalty_sum"], 4
                    ),
                    "warmup_sum": round(
                        prediction_diagnostics["warmup_sum"], 4
                    ),
                    "traffic_loss_sum": round(
                        prediction_diagnostics["traffic_loss_sum"], 4
                    ),
                    "spacing_correction_sum": round(
                        prediction_diagnostics["spacing_correction_sum"], 4
                    ),
                    "simulator_adjustment": round(
                        prediction_diagnostics["simulator_adjustment_seconds"],
                        4,
                    ),
                    "traffic_mode": "clean_pace",
                    "top_lap_errors": top_lap_errors,
                },
                "simulator_adjustment_seconds": round(
                    prediction_diagnostics["simulator_adjustment_seconds"], 4
                ),
                "lap_error_buckets_seconds": {
                    name: round(value, 4) for name, value in error_buckets.items()
                },
                "five_lap_error_bins_seconds": {
                    name: round(value, 4) for name, value in five_lap_bins.items()
                },
                "incident_loss_seconds": round(incident_loss, 4),
                "physics_adjusted_signed_error_seconds": round(
                    physics_adjusted_error, 4
                ),
                "notes": anomaly_notes,
            }
        )

    ranked = sorted(
        (
            row for row in predictions
            if row.get("predicted_time_seconds") is not None
        ),
        key=lambda row: (
            row["predicted_time_seconds"]
            + (int(payload["total_laps"]) - row["laps_completed"])
            * median(
                float(lap["actual_lap_time"])
                for rows in payload.get("driver_lap_baselines", {}).values()
                for lap in rows
                if _finite(lap.get("actual_lap_time")) is not None
            ),
            row["driver_number"],
        ),
    )
    for predicted_position, row in enumerate(ranked, start=1):
        row["predicted_position"] = predicted_position
        row["position_error"] = abs(predicted_position - row["actual_position"])
    return predictions


def run_physical_guardrails(
    grand_prix: str,
    lap_length_km: float,
    green_pit_loss_seconds: float,
) -> list[dict[str, Any]]:
    wet_laps = 57
    wet_baseline = [
        {
            "lap": lap,
            "actual_lap_time": 112.0,
            "actual_compound": "WET",
            "actual_tyre_age": lap,
            "actual_stint_id": 1,
            "is_pit_in": False,
            "is_pit_out": False,
        }
        for lap in range(1, wet_laps + 1)
    ]
    wet_result = simulate_race_strategy(
        grand_prix=grand_prix,
        driver_actual_time_s=112.0 * wet_laps,
        starting_compound="SOFT",
        pit_stops=[{"lap": 28, "compound": "HARD"}],
        driver_actual_stops=0,
        driver_actual_stints=[{"start_lap": 1, "end_lap": wet_laps, "compound": "WET"}],
        driver_actual_pit_stops=[],
        driver_lap_baseline=wet_baseline,
        total_laps_override=wet_laps,
        green_flag_pit_loss_seconds=green_pit_loss_seconds,
        is_wet_track=True,
        surface_state=["WET"] * wet_laps,
        track_status_by_lap=["GREEN"] * wet_laps,
    )
    wet_delta = float(wet_result["total_net_delta"])

    reference_laps = 58
    soft_window = get_tyre_windows(reference_laps, lap_length_km, grand_prix)["SOFT"]
    useful_life = int(soft_window["max_useful_life"])
    extended_age = useful_life + 12
    cliff_result = simulate_race_strategy(
        grand_prix=grand_prix,
        driver_actual_time_s=90.0 * reference_laps,
        starting_compound="SOFT",
        pit_stops=[],
        driver_actual_stops=0,
        driver_actual_stints=[
            {
                "start_lap": 1,
                "end_lap": reference_laps,
                "compound": "MEDIUM",
            }
        ],
        driver_actual_pit_stops=[],
        driver_lap_baseline=[
            {
                "lap": lap,
                "actual_lap_time": 90.0,
                "actual_compound": "MEDIUM",
                "actual_tyre_age": lap,
                "actual_stint_id": 1,
                "is_pit_in": False,
                "is_pit_out": False,
            }
            for lap in range(1, reference_laps + 1)
        ],
        total_laps_override=reference_laps,
        green_flag_pit_loss_seconds=green_pit_loss_seconds,
        surface_state=["DRY"] * reference_laps,
        track_status_by_lap=["GREEN"] * reference_laps,
    )
    by_lap = {
        int(row["lap"]): row
        for row in cliff_result.get("lap_breakdown", [])
    }
    useful_row = by_lap.get(useful_life)
    extended_row = by_lap.get(extended_age)
    cliff_penalty = float(cliff_result.get("total_cliff_penalty_seconds", 0.0))
    cliff_passed = (
        cliff_penalty > 0
        and useful_row is not None
        and extended_row is not None
        and bool(extended_row.get("tyre_cliff_hit"))
        and float(extended_row["clean_lap_time_seconds"])
        > float(useful_row["clean_lap_time_seconds"])
    )

    status = ["GREEN"] * 20
    status[10] = "SC"
    sc_pit_loss = _pit_loss_for_lap(
        11, [], green_pit_loss_seconds, status
    )
    green_pit_loss = _pit_loss_for_lap(
        10, [], green_pit_loss_seconds, status
    )
    sc_passed = sc_pit_loss < green_pit_loss
    return [
        {
            "name": "wet race on dry slicks",
            "passed": wet_delta > 60.0,
            "observed": round(wet_delta, 4),
            "requirement": "delta > +60.0 seconds",
        },
        {
            "name": "stint extended 12 laps past max_useful_life",
            "passed": cliff_passed,
            "observed": {
                "max_useful_life": useful_life,
                "extended_age": extended_age,
                "cliff_penalty_seconds": round(cliff_penalty, 4),
                "pace_at_useful_life": (
                    useful_row["clean_lap_time_seconds"] if useful_row else None
                ),
                "pace_at_extended_age": (
                    extended_row["clean_lap_time_seconds"] if extended_row else None
                ),
            },
            "requirement": "non-zero cliff penalty and slower pace at +12 laps",
        },
        {
            "name": "full safety-car pit loss",
            "passed": sc_passed,
            "observed": {
                "safety_car_pit_loss_seconds": round(sc_pit_loss, 4),
                "green_flag_pit_loss_seconds": round(green_pit_loss, 4),
            },
            "requirement": "SC pit loss is lower than adjacent green-flag stop",
        },
    ]


def _aggregate_lodo_metrics(
    race_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    drivers = [
        driver
        for race in race_results
        for driver in race.get("lodo", [])
        if driver.get("absolute_error_seconds") is not None
    ]
    metrics: dict[str, Any] = {}
    for category, label in (("dry", "dry"), ("mixed_sc", "mixed_sc")):
        subset = [row for row in drivers if row.get("race_category") == category]
        errors = [float(row["signed_error_seconds"]) for row in subset]
        metrics[label] = {
            "count": len(errors),
            "mae_seconds": (
                sum(abs(error) for error in errors) / len(errors) if errors else None
            ),
            "rmse_seconds": (
                math.sqrt(sum(error * error for error in errors) / len(errors))
                if errors else None
            ),
        }
    metrics["position_accuracy_percent"] = (
        100.0
        * sum(int(row["position_error"]) <= 1 for row in drivers)
        / len(drivers)
        if drivers else None
    )
    pairs = [
        (left, right)
        for index, left in enumerate(drivers)
        for right in drivers[index + 1 :]
        if left.get("race") == right.get("race")
        and left.get("race_category") == right.get("race_category")
        and left.get("actual_time_seconds") != right.get("actual_time_seconds")
    ]
    correct_pairs = sum(
        (
            float(left["predicted_time_seconds"])
            < float(right["predicted_time_seconds"])
        )
        == (
            float(left["actual_time_seconds"])
            < float(right["actual_time_seconds"])
        )
        for left, right in pairs
    )
    metrics["directional_accuracy_percent"] = (
        100.0 * correct_pairs / len(pairs) if pairs else None
    )
    metrics["directional_pair_count"] = len(pairs)
    metrics["driver_count"] = len(drivers)
    metrics["unscored_driver_count"] = sum(
        1
        for race in race_results
        for driver in race.get("lodo", [])
        if driver.get("absolute_error_seconds") is None
    )
    incident_adjusted = [
        abs(float(driver["physics_adjusted_signed_error_seconds"]))
        for driver in drivers
        if _finite(driver.get("physics_adjusted_signed_error_seconds")) is not None
    ]
    metrics["incident_adjusted_mae_seconds"] = (
        sum(incident_adjusted) / len(incident_adjusted)
        if incident_adjusted else None
    )
    clean_lap_count = sum(
        int(row.get("clean_pace_lap_count", 0)) for row in drivers
    )
    clean_lap_absolute_error = sum(
        float(row.get("clean_pace_absolute_error_sum_seconds", 0.0))
        for row in drivers
    )
    metrics["per_lap_clean_pace"] = {
        "lap_count": clean_lap_count,
        "mae_seconds_per_lap": (
            clean_lap_absolute_error / clean_lap_count if clean_lap_count else None
        ),
    }
    incident_clean_dry = [
        row
        for row in drivers
        if row.get("race_category") == "dry"
        and not row.get("incident_clean_excluded", False)
    ]
    metrics["incident_clean_dry"] = {
        "count": len(incident_clean_dry),
        "excluded_incident_count": sum(
            1
            for row in drivers
            if row.get("race_category") == "dry"
            and row.get("incident_clean_excluded", False)
        ),
        "mae_seconds": (
            sum(float(row["absolute_error_seconds"]) for row in incident_clean_dry)
            / len(incident_clean_dry)
            if incident_clean_dry
            else None
        ),
    }
    return metrics


def build_scorecard(race_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    exact_rows = [
        row
        for race in race_results
        for row in race.get("zero_delta", [])
    ]
    exact_deltas = [
        abs(float(row["delta_seconds"]))
        for row in exact_rows
        if row.get("delta_seconds") is not None
    ]
    lodo = _aggregate_lodo_metrics(race_results)
    guards = [
        guard
        for race in race_results
        for guard in race.get("guardrails", [])
    ]
    dry_mae = lodo["dry"]["mae_seconds"]
    mixed_mae = lodo["mixed_sc"]["mae_seconds"]
    position_accuracy = lodo["position_accuracy_percent"]
    checks = {
        "zero_delta": bool(exact_rows)
        and len(exact_deltas) == len(exact_rows)
        and max(exact_deltas, default=float("inf")) <= ZERO_DELTA_LIMIT_SECONDS,
        "dry_lodo_mae": dry_mae is not None and dry_mae <= DRY_MAE_LIMIT_SECONDS,
        "mixed_sc_lodo_mae": (
            mixed_mae is not None and mixed_mae <= MIXED_MAE_LIMIT_SECONDS
        ),
        "position_accuracy": (
            position_accuracy is not None
            and position_accuracy >= POSITION_ACCURACY_LIMIT
        ),
        "physical_guardrails": bool(guards) and all(
            guard["passed"] for guard in guards
        ),
        "race_loads": bool(race_results)
        and all(race.get("status") == "completed" for race in race_results),
        "lodo_complete": lodo["unscored_driver_count"] == 0,
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "zero_delta_max_seconds": ZERO_DELTA_LIMIT_SECONDS,
            "dry_lodo_mae_max_seconds": DRY_MAE_LIMIT_SECONDS,
            "mixed_sc_lodo_mae_max_seconds": MIXED_MAE_LIMIT_SECONDS,
            "position_accuracy_min_percent": POSITION_ACCURACY_LIMIT,
        },
        "metrics": {
            "zero_delta_max_seconds": max(exact_deltas) if exact_deltas else None,
            "zero_delta_driver_count": len(exact_rows),
            "lodo": lodo,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "races": list(race_results),
    }


def _worst_performers(scorecard: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
    drivers = [
        {
            "race": race.get("race"),
            "driver": driver.get("driver"),
            "driver_number": driver.get("driver_number"),
            "absolute_error_seconds": driver.get("absolute_error_seconds"),
            "position_error": driver.get("position_error"),
        }
        for race in scorecard["races"]
        for driver in race.get("lodo", [])
        if driver.get("absolute_error_seconds") is not None
    ]
    return sorted(
        drivers,
        key=lambda row: float(row["absolute_error_seconds"]),
        reverse=True,
    )[:limit]


def render_scorecard_markdown(scorecard: dict[str, Any]) -> str:
    metrics = scorecard["metrics"]
    lodo = metrics["lodo"]
    rows = [
        "| Check | Result | Threshold | Status |",
        "|---|---:|---:|---|",
        f"| Max exact-strategy delta | {_format_metric_with_unit(metrics['zero_delta_max_seconds'], ' s')} | "
        f"≤ {ZERO_DELTA_LIMIT_SECONDS:.2f} s | "
        f"{'PASS' if scorecard['checks']['zero_delta'] else 'FAIL'} |",
        f"| Dry LODO MAE | {_format_metric_with_unit(lodo['dry']['mae_seconds'], ' s')} | "
        f"≤ {DRY_MAE_LIMIT_SECONDS:.1f} s | "
        f"{'PASS' if scorecard['checks']['dry_lodo_mae'] else 'FAIL'} |",
        f"| Mixed/SC LODO MAE | {_format_metric_with_unit(lodo['mixed_sc']['mae_seconds'], ' s')} | "
        f"≤ {MIXED_MAE_LIMIT_SECONDS:.1f} s | "
        f"{'PASS' if scorecard['checks']['mixed_sc_lodo_mae'] else 'FAIL'} |",
        f"| Per-lap clean-pace MAE | "
        f"{_format_metric_with_unit(lodo['per_lap_clean_pace']['mae_seconds_per_lap'], ' s/lap', 3)} | "
        "display only | — |",
        f"| Incident-clean dry MAE | "
        f"{_format_metric_with_unit(lodo['incident_clean_dry']['mae_seconds'], ' s')} | "
        f"{lodo['incident_clean_dry']['count']} drivers; "
        f"{lodo['incident_clean_dry']['excluded_incident_count']} incident exclusions | — |",
        f"| Position accuracy (±1) | {_format_metric_with_unit(lodo['position_accuracy_percent'], '%', 1)} | "
        f"≥ {POSITION_ACCURACY_LIMIT:.0f}% | "
        f"{'PASS' if scorecard['checks']['position_accuracy'] else 'FAIL'} |",
        f"| Incident-adjusted LODO MAE | "
        f"{_format_metric_with_unit(lodo['incident_adjusted_mae_seconds'], ' s')} | "
        "display only | — |",
        f"| Directional accuracy | {_format_metric_with_unit(lodo['directional_accuracy_percent'], '%', 1)} | "
        f"{lodo['directional_pair_count']} pairs | — |",
        "",
        "LODO mode: clean pace only. Suite B does not pass rival timing data to the "
        "Step 4 traffic engine, so full-traffic MAE is not measured.",
        "",
        "## Race results",
        "",
        "| Race | Profile | Status | Exact | LODO | Dry MAE | Mixed/SC MAE | Clean pace MAE | Incident-clean dry MAE | Position | Guardrails |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for race in scorecard["races"]:
        lodo_count = sum(
            1
            for driver in race.get("lodo", [])
            if driver.get("absolute_error_seconds") is not None
        )
        guards = race.get("guardrails", [])
        dry_errors = [
            float(driver["absolute_error_seconds"])
            for driver in race.get("lodo", [])
            if driver.get("race_category") == "dry"
            and _finite(driver.get("absolute_error_seconds")) is not None
        ]
        mixed_errors = [
            float(driver["absolute_error_seconds"])
            for driver in race.get("lodo", [])
            if driver.get("race_category") == "mixed_sc"
            and _finite(driver.get("absolute_error_seconds")) is not None
        ]
        clean_lap_count = sum(
            int(driver.get("clean_pace_lap_count", 0))
            for driver in race.get("lodo", [])
            if driver.get("absolute_error_seconds") is not None
        )
        clean_pace_error_sum = sum(
            float(driver.get("clean_pace_absolute_error_sum_seconds", 0.0))
            for driver in race.get("lodo", [])
            if driver.get("absolute_error_seconds") is not None
        )
        incident_clean_dry_errors = [
            float(driver["absolute_error_seconds"])
            for driver in race.get("lodo", [])
            if driver.get("race_category") == "dry"
            and not driver.get("incident_clean_excluded", False)
            and _finite(driver.get("absolute_error_seconds")) is not None
        ]
        race_position_rows = [
            driver
            for driver in race.get("lodo", [])
            if driver.get("absolute_error_seconds") is not None
        ]
        race_position_accuracy = (
            100.0
            * sum(int(driver["position_error"]) <= 1 for driver in race_position_rows)
            / len(race_position_rows)
            if race_position_rows
            else None
        )
        rows.append(
            f"| {race.get('race')} | {race.get('profile')} | {race.get('status')} | "
            f"{len(race.get('zero_delta', []))} | {lodo_count} | "
            f"{_format_metric_with_unit(sum(dry_errors) / len(dry_errors) if dry_errors else None, ' s')} | "
            f"{_format_metric_with_unit(sum(mixed_errors) / len(mixed_errors) if mixed_errors else None, ' s')} | "
            f"{_format_metric_with_unit(clean_pace_error_sum / clean_lap_count if clean_lap_count else None, ' s/lap', 3)} | "
            f"{_format_metric_with_unit(sum(incident_clean_dry_errors) / len(incident_clean_dry_errors) if incident_clean_dry_errors else None, ' s')} | "
            f"{_format_metric_with_unit(race_position_accuracy, '%', 1)} | "
            f"{sum(bool(item.get('passed')) for item in guards)}/{len(guards)} |"
        )
        if race.get("error"):
            rows.append(f"\n**{race.get('race')} error:** {race['error']}\n")
    rows.extend(["", "## Physical guardrails", ""])
    for race in scorecard["races"]:
        for guard in race.get("guardrails", []):
            rows.append(
                f"- {'PASS' if guard['passed'] else 'FAIL'} — {race.get('race')}: "
                f"{guard['name']} (observed `{guard['observed']}`; "
                f"required {guard['requirement']})"
            )
    incident_notes = [
        (race.get("race"), driver)
        for race in scorecard["races"]
        for driver in race.get("lodo", [])
        if driver.get("notes")
    ]
    rows.extend(["", "## LODO incident notes", ""])
    if incident_notes:
        for race_name, driver in incident_notes:
            rows.append(
                f"- {race_name} — {driver.get('driver')} "
                f"(#{driver.get('driver_number')}): "
                f"{'; '.join(driver['notes'])}; "
                f"raw error {_format_metric_with_unit(driver.get('signed_error_seconds'), ' s')}, "
                f"incident-adjusted error "
                f"{_format_metric_with_unit(driver.get('physics_adjusted_signed_error_seconds'), ' s')}."
            )
    else:
        rows.append("- No >15 s stationary-stop, wing-change, drive-through, or time-penalty notes.")
    worst = _worst_performers(scorecard)
    rows.extend(["", "## Worst-performing drivers", ""])
    if worst:
        rows.extend(
            [
                "| Race | Driver | Time absolute error | Position error |",
                "|---|---|---:|---:|",
            ]
        )
        for row in worst:
            rows.append(
                f"| {row['race']} | {row['driver']} ({row['driver_number']}) | "
                f"{row['absolute_error_seconds']:.3f} s | {row['position_error']} |"
            )
    else:
        rows.append("No LODO driver predictions were scored.")
    rows.extend(
        [
            "",
            f"**Overall:** {'PASS' if scorecard['passed'] else 'FAIL'}",
            "",
        ]
    )
    return "\n".join(rows)


def write_scorecard(scorecard: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "backtest_scorecard.json"
    markdown_path = output_dir / "backtest_scorecard.md"
    json_path.write_text(
        json.dumps(scorecard, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_scorecard_markdown(scorecard) + "\n",
        encoding="utf-8",
    )
    return json_path, markdown_path


def _load_race(race: RaceSpec) -> dict[str, Any]:
    try:
        import fastf1
    except ImportError as exc:
        raise RuntimeError("FastF1 is required; install project dependencies first.") from exc

    from engine.post_race_pipeline import _build_track_status_by_lap, _build_surface_state

    payload = process_completed_race(
        race.year, race.round_number, load_telemetry=False
    )
    if not payload or not payload.get("baseline_classification"):
        raise RuntimeError("FastF1 returned no classified race data.")
    session = payload.pop("_fastf1_session", None)
    if session is None:
        session = fastf1.get_session(race.year, race.round_number, "R")
        session.load(telemetry=False, laps=True, weather=True, messages=False)
    if session.laps is None or session.laps.empty:
        raise RuntimeError("FastF1 returned an empty lap table.")
    total_laps = int(payload["total_laps"])
    if not payload.get("track_status_by_lap"):
        payload["track_status_by_lap"] = _build_track_status_by_lap(
            session.laps, total_laps
        )
    if not payload.get("surface_state"):
        payload["surface_state"] = _build_surface_state(
            session.laps,
            getattr(session, "weather_data", None),
            total_laps,
        )
    return {"payload": payload, "session": session}


def _run_race(race: RaceSpec) -> dict[str, Any]:
    result: dict[str, Any] = {
        "year": race.year,
        "round": race.round_number,
        "race": race.label,
        "profile": race.profile,
        "status": "failed",
        "zero_delta": [],
        "lodo": [],
        "guardrails": [],
    }
    try:
        race_data = _load_race(race)
        payload = race_data["payload"]
        result["circuit"] = payload["circuit"]
        result["race"] = payload["circuit"]
        result["status"] = "completed"
        result["zero_delta"] = _run_exact_identity_suite(race_data)
        result["lodo"] = _run_lodo_suite(race_data, race)
        result["guardrails"] = run_physical_guardrails(
            payload["circuit"],
            float(payload["lap_length_km"]),
            float(payload["green_flag_pit_loss_seconds"]),
        )
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def print_terminal_scorecard(scorecard: dict[str, Any]) -> None:
    print()
    print("PITWALL AI ACCURACY BACKTEST")
    print(
        "LODO mode: clean pace only; Step 4 rival traffic is not passed, "
        "so full-traffic MAE is not measured."
    )
    print("-" * 145)
    print(
        f"{'Race':28} {'Status':8} {'Exact':>6} {'LODO':>6} "
        f"{'Dry MAE':>9} {'Mixed/SC':>9} {'Clean/lap':>10} "
        f"{'Inc-clean dry':>14} {'Position':>10} {'Guards':>8}"
    )
    for race in scorecard["races"]:
        lodo = [
            row for row in race.get("lodo", [])
            if row.get("absolute_error_seconds") is not None
        ]
        dry_errors = [
            row["absolute_error_seconds"]
            for row in lodo
            if row.get("race_category") == "dry"
        ]
        mixed_errors = [
            row["absolute_error_seconds"]
            for row in lodo
            if row.get("race_category") == "mixed_sc"
        ]
        clean_lap_count = sum(int(row.get("clean_pace_lap_count", 0)) for row in lodo)
        clean_pace_error_sum = sum(
            float(row.get("clean_pace_absolute_error_sum_seconds", 0.0))
            for row in lodo
        )
        incident_clean_dry_errors = [
            row["absolute_error_seconds"]
            for row in lodo
            if row.get("race_category") == "dry"
            and not row.get("incident_clean_excluded", False)
        ]
        position_accuracy = (
            100 * sum(row["position_error"] <= 1 for row in lodo) / len(lodo)
            if lodo else None
        )
        guards = race.get("guardrails", [])
        print(
            f"{race.get('race', '')[:28]:28} {race.get('status', ''):8} "
            f"{len(race.get('zero_delta', [])):6d} {len(lodo):6d} "
            f"{_format_metric_with_unit(sum(dry_errors) / len(dry_errors) if dry_errors else None, ' s'):>9} "
            f"{_format_metric_with_unit(sum(mixed_errors) / len(mixed_errors) if mixed_errors else None, ' s'):>9} "
            f"{_format_metric_with_unit(clean_pace_error_sum / clean_lap_count if clean_lap_count else None, ' s/lap', 3):>10} "
            f"{_format_metric_with_unit(sum(incident_clean_dry_errors) / len(incident_clean_dry_errors) if incident_clean_dry_errors else None, ' s'):>14} "
            f"{_format_metric_with_unit(position_accuracy, '%', 1):>10} "
            f"{sum(bool(row.get('passed')) for row in guards):3d}/{len(guards):<4d}"
        )
        if race.get("error"):
            print(f"  ERROR: {race['error']}")
        failures = [row for row in race.get("zero_delta", []) if not row.get("passed")]
        failures.extend(row for row in race.get("lodo", []) if row.get("error"))
        for failure in failures:
            detail = failure.get("error")
            if detail is None:
                detail = f"exact delta {failure.get('delta_seconds')}s"
            print(
                f"  Driver {failure.get('driver', failure.get('driver_number'))}: "
                f"{detail}"
            )
        for driver in lodo:
            if driver.get("notes"):
                print(
                    f"  INCIDENT NOTE {driver.get('driver')} "
                    f"#{driver.get('driver_number')}: {'; '.join(driver['notes'])}"
                )
    metrics = scorecard["metrics"]
    lodo = metrics["lodo"]
    print("-" * 145)
    print(
        "Totals: "
        f"zero-delta max={_format_metric_with_unit(metrics['zero_delta_max_seconds'], ' s')}, "
        f"dry MAE={_format_metric_with_unit(lodo['dry']['mae_seconds'], ' s')} / "
        f"RMSE={_format_metric_with_unit(lodo['dry']['rmse_seconds'], ' s')}, "
        f"mixed/SC MAE={_format_metric_with_unit(lodo['mixed_sc']['mae_seconds'], ' s')} / "
        f"RMSE={_format_metric_with_unit(lodo['mixed_sc']['rmse_seconds'], ' s')}, "
        f"clean-pace MAE={_format_metric_with_unit(lodo['per_lap_clean_pace']['mae_seconds_per_lap'], ' s/lap', 3)}, "
        f"incident-clean dry MAE={_format_metric_with_unit(lodo['incident_clean_dry']['mae_seconds'], ' s')} "
        f"({lodo['incident_clean_dry']['count']} included, "
        f"{lodo['incident_clean_dry']['excluded_incident_count']} excluded), "
        f"incident-adjusted MAE={_format_metric_with_unit(lodo['incident_adjusted_mae_seconds'], ' s')}, "
        f"position={_format_metric_with_unit(lodo['position_accuracy_percent'], '%', 1)}, "
        f"directional={_format_metric_with_unit(lodo['directional_accuracy_percent'], '%', 1)}"
    )
    print(f"RESULT: {'PASS' if scorecard['passed'] else 'FAIL'}")
    worst = _worst_performers(scorecard)
    if worst:
        print("Worst-performing drivers:")
        for row in worst:
            print(
                f"  {row['race']}: {row['driver']} #{row['driver_number']} "
                f"abs error={row['absolute_error_seconds']:.3f}s "
                f"position error={row['position_error']}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-delta, blind LODO, and physical guardrail backtests."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--quick",
        action="store_true",
        help="Run the 3-race diverse quick suite (default).",
    )
    selection.add_argument(
        "--full",
        action="store_true",
        help="Run the 8-race diverse validation suite.",
    )
    parser.add_argument(
        "--races",
        type=parse_race_specs,
        metavar="YEAR:ROUND,...",
        help="Run a custom comma-separated race list, e.g. 2025:4,2024:17.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Directory for JSON and Markdown scorecards (default: reports/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    races = (
        args.races
        if args.races is not None
        else FULL_SUITE if args.full else QUICK_SUITE
    )
    import fastf1

    cache_dir = PROJECT_ROOT / "f1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    race_results = [_run_race(race) for race in races]
    scorecard = build_scorecard(race_results)
    json_path, markdown_path = write_scorecard(scorecard, args.output_dir)
    print_terminal_scorecard(scorecard)
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    return 0 if scorecard["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
