from __future__ import annotations

import math
import re
from statistics import median
from typing import Any, Dict, List, Tuple

import numpy as np

from engine.tyre_config import COMPOUND_CONFIG, get_tyre_windows

DEFAULT_COMPOUND_MODELS = {
    "SOFT": {"base_pace": 77.5, "deg_rate": 0.14, "deg_rate_per_km": 0.028},
    "MEDIUM": {"base_pace": 78.2, "deg_rate": 0.095, "deg_rate_per_km": 0.019},
    "HARD": {"base_pace": 79.1, "deg_rate": 0.06, "deg_rate_per_km": 0.012},
    "INTERMEDIATE": {"base_pace": 82.2, "deg_rate": 0.13, "deg_rate_per_km": 0.024},
    "WET": {"base_pace": 87.2, "deg_rate": 0.16, "deg_rate_per_km": 0.030},
}

COMPOUND_DEGRADATION_RANGES_PER_KM = {
    "SOFT": (0.022, 0.030),
    "MEDIUM": (0.015, 0.020),
    "HARD": (0.009, 0.013),
    "INTERMEDIATE": (0.018, 0.026),
    "WET": (0.022, 0.032),
}

CIRCUIT_DATABASE = {
    "Bahrain Grand Prix": {"km": 5.412, "laps": 57, "pit_loss": 24.5},
    "Saudi Arabian Grand Prix": {"km": 6.174, "laps": 50, "pit_loss": 21.0},
    "Australian Grand Prix": {"km": 5.278, "laps": 58, "pit_loss": 20.5},
    "Japanese Grand Prix": {"km": 5.807, "laps": 53, "pit_loss": 28.0},
    "Chinese Grand Prix": {"km": 5.451, "laps": 56, "pit_loss": 24.0},
    "Miami Grand Prix": {"km": 5.412, "laps": 57, "pit_loss": 21.5},
    "Emilia Romagna Grand Prix": {"km": 4.909, "laps": 63, "pit_loss": 28.5},
    "Monaco Grand Prix": {"km": 3.337, "laps": 78, "pit_loss": 21.0},
    "Canadian Grand Prix": {"km": 4.361, "laps": 70, "pit_loss": 19.5},
    "Spanish Grand Prix": {"km": 4.657, "laps": 66, "pit_loss": 22.5},
    "Austrian Grand Prix": {"km": 4.318, "laps": 71, "pit_loss": 20.0},
    "British Grand Prix": {"km": 5.891, "laps": 52, "pit_loss": 22.0},
    "Hungarian Grand Prix": {"km": 4.381, "laps": 70, "pit_loss": 21.5},
    "Belgian Grand Prix": {"km": 7.004, "laps": 44, "pit_loss": 21.5},
    "Dutch Grand Prix": {"km": 4.259, "laps": 72, "pit_loss": 21.0},
    "Italian Grand Prix": {"km": 5.793, "laps": 53, "pit_loss": 28.0, "soft_deg_scale": 2.05},
    "Azerbaijan Grand Prix": {"km": 6.003, "laps": 51, "pit_loss": 21.0},
    "Singapore Grand Prix": {"km": 4.940, "laps": 62, "pit_loss": 28.0},
    "United States Grand Prix": {"km": 5.513, "laps": 56, "pit_loss": 22.5},
    "Mexico City Grand Prix": {"km": 4.304, "laps": 71, "pit_loss": 22.0},
    "São Paulo Grand Prix": {"km": 4.309, "laps": 71, "pit_loss": 21.5},
    "Las Vegas Grand Prix": {"km": 6.201, "laps": 50, "pit_loss": 21.0},
    "Qatar Grand Prix": {"km": 5.419, "laps": 57, "pit_loss": 23.5},
    "Abu Dhabi Grand Prix": {"km": 5.281, "laps": 58, "pit_loss": 22.0},
}

CIRCUIT_ALIASES = {
    "bahrain": "Bahrain Grand Prix",
    "sakhir": "Bahrain Grand Prix",
    "saudi arabia": "Saudi Arabian Grand Prix",
    "saudi arabian": "Saudi Arabian Grand Prix",
    "jeddah": "Saudi Arabian Grand Prix",
    "australia": "Australian Grand Prix",
    "melbourne": "Australian Grand Prix",
    "japan": "Japanese Grand Prix",
    "suzuka": "Japanese Grand Prix",
    "china": "Chinese Grand Prix",
    "shanghai": "Chinese Grand Prix",
    "imola": "Emilia Romagna Grand Prix",
    "emilia romagna": "Emilia Romagna Grand Prix",
    "monaco": "Monaco Grand Prix",
    "montreal": "Canadian Grand Prix",
    "canada": "Canadian Grand Prix",
    "barcelona": "Spanish Grand Prix",
    "catalunya": "Spanish Grand Prix",
    "spielberg": "Austrian Grand Prix",
    "silverstone": "British Grand Prix",
    "hungaroring": "Hungarian Grand Prix",
    "spa": "Belgian Grand Prix",
    "francorchamps": "Belgian Grand Prix",
    "zandvoort": "Dutch Grand Prix",
    "monza": "Italian Grand Prix",
    "baku": "Azerbaijan Grand Prix",
    "marina bay": "Singapore Grand Prix",
    "austin": "United States Grand Prix",
    "cota": "United States Grand Prix",
    "hermanos rodriguez": "Mexico City Grand Prix",
    "interlagos": "São Paulo Grand Prix",
    "sao paulo": "São Paulo Grand Prix",
    "las vegas": "Las Vegas Grand Prix",
    "lusail": "Qatar Grand Prix",
    "yas marina": "Abu Dhabi Grand Prix",
}

COMPOUND_DELTAS = {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.55, "INTERMEDIATE": 4.0, "WET": 9.0}
DEG_RATES_PER_KM = {"SOFT": 0.022, "MEDIUM": 0.015, "HARD": 0.009, "INTERMEDIATE": 0.022, "WET": 0.027}
COMPOUND_CLIFF_LAPS = {
    compound: int(profile["cliff_lap"])
    for compound, profile in COMPOUND_CONFIG.items()
}
CIRCUIT_OVERTAKING_PROFILES: Dict[str, Dict[str, float]] = {
    "Bahrain Grand Prix": {"p_pass": 0.60, "dirty_air_loss": 0.30, "drs_bonus": 0.35},
    "Saudi Arabian Grand Prix": {"p_pass": 0.85, "dirty_air_loss": 0.35, "drs_bonus": 0.35},
    "Australian Grand Prix": {"p_pass": 1.35, "dirty_air_loss": 0.35, "drs_bonus": 0.30},
    "Japanese Grand Prix": {"p_pass": 1.35, "dirty_air_loss": 0.35, "drs_bonus": 0.30},
    "Chinese Grand Prix": {"p_pass": 0.75, "dirty_air_loss": 0.30, "drs_bonus": 0.40},
    "Miami Grand Prix": {"p_pass": 0.80, "dirty_air_loss": 0.30, "drs_bonus": 0.35},
    "Emilia Romagna Grand Prix": {"p_pass": 1.35, "dirty_air_loss": 0.40, "drs_bonus": 0.25},
    "Monaco Grand Prix": {"p_pass": 2.50, "dirty_air_loss": 0.60, "drs_bonus": 0.20},
    "Canadian Grand Prix": {"p_pass": 0.75, "dirty_air_loss": 0.30, "drs_bonus": 0.40},
    "Spanish Grand Prix": {"p_pass": 1.05, "dirty_air_loss": 0.40, "drs_bonus": 0.25},
    "Austrian Grand Prix": {"p_pass": 0.75, "dirty_air_loss": 0.30, "drs_bonus": 0.35},
    "British Grand Prix": {"p_pass": 0.95, "dirty_air_loss": 0.35, "drs_bonus": 0.35},
    "Hungarian Grand Prix": {"p_pass": 1.80, "dirty_air_loss": 0.55, "drs_bonus": 0.20},
    "Belgian Grand Prix": {"p_pass": 0.60, "dirty_air_loss": 0.30, "drs_bonus": 0.35},
    "Dutch Grand Prix": {"p_pass": 1.35, "dirty_air_loss": 0.50, "drs_bonus": 0.20},
    "Italian Grand Prix": {"p_pass": 0.60, "dirty_air_loss": 0.25, "drs_bonus": 0.40},
    "Azerbaijan Grand Prix": {"p_pass": 0.60, "dirty_air_loss": 0.30, "drs_bonus": 0.40},
    "Singapore Grand Prix": {"p_pass": 1.90, "dirty_air_loss": 0.55, "drs_bonus": 0.20},
    "United States Grand Prix": {"p_pass": 0.95, "dirty_air_loss": 0.35, "drs_bonus": 0.35},
    "Mexico City Grand Prix": {"p_pass": 0.80, "dirty_air_loss": 0.35, "drs_bonus": 0.30},
    "São Paulo Grand Prix": {"p_pass": 0.95, "dirty_air_loss": 0.35, "drs_bonus": 0.30},
    "Las Vegas Grand Prix": {"p_pass": 0.60, "dirty_air_loss": 0.25, "drs_bonus": 0.40},
    "Qatar Grand Prix": {"p_pass": 0.85, "dirty_air_loss": 0.40, "drs_bonus": 0.30},
    "Abu Dhabi Grand Prix": {"p_pass": 0.75, "dirty_air_loss": 0.35, "drs_bonus": 0.35},
}
DEFAULT_OVERTAKING_PROFILE = {"p_pass": 1.05, "dirty_air_loss": 0.35, "drs_bonus": 0.30}
NORMAL_STATIONARY_PIT_STOP_SECONDS = 2.5
DEFAULT_CLIFF_K2 = 0.02
MAX_CLIFF_PENALTY_SECONDS = 4.0
MAX_RACE_CLOCK_ADJUSTMENT_PER_LAP_SECONDS = 3.0
DIRTY_AIR_RANGE_SECONDS = 1.5


def _dirty_air_exposure(gap_seconds: float | None) -> float:
    if gap_seconds is None or not math.isfinite(gap_seconds):
        return 0.0
    return max(0.0, min(1.0, 1.0 - gap_seconds / DIRTY_AIR_RANGE_SECONDS))


def get_circuit_metadata(circuit_name: str | None) -> dict[str, float]:
    normalized_name = re.sub(r"[^a-z0-9]+", " ", (circuit_name or "").lower()).strip()
    grand_prix = next(
        (name for name in CIRCUIT_DATABASE if re.sub(r"[^a-z0-9]+", " ", name.lower()).strip() == normalized_name),
        None,
    )
    if grand_prix is None:
        for alias, canonical_name in CIRCUIT_ALIASES.items():
            normalized_alias = re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
            if normalized_alias and normalized_alias in normalized_name:
                grand_prix = canonical_name
                break

    circuit = CIRCUIT_DATABASE.get(grand_prix or "", {"km": 5.45, "laps": 56, "pit_loss": 24.0})
    return {
        "lap_length_km": float(circuit["km"]),
        "total_laps": float(circuit["laps"]),
        "green_flag_pit_loss_seconds": float(circuit["pit_loss"]),
        "safety_car_pit_loss_seconds": 14.0,
    }


def _normalize_pit_stops(pit_stops: List[Dict[str, Any]], total_laps: int) -> List[Dict[str, Any]]:
    normalized = []
    for stop in pit_stops:
        lap = int(stop.get("lap", 0))
        compound = str(stop.get("compound", "")).upper()
        if 1 <= lap < total_laps and compound in COMPOUND_DELTAS:
            normalized.append({"lap": lap, "compound": compound})
    return sorted(normalized, key=lambda stop: stop["lap"])


def _build_lap_profile(
    starting_compound: str,
    pit_stops: List[Dict[str, Any]],
    total_laps: int,
) -> List[Tuple[str, int]]:
    profile: List[Tuple[str, int]] = []
    current_compound = starting_compound.upper()
    tyre_age = 0
    stop_index = 0

    for lap in range(1, total_laps + 1):
        if stop_index < len(pit_stops) and lap > pit_stops[stop_index]["lap"]:
            current_compound = pit_stops[stop_index]["compound"]
            tyre_age = 0
            stop_index += 1
        tyre_age += 1
        profile.append((current_compound, tyre_age))

    return profile


def _build_stint_profile(
    stints: List[Dict[str, Any]],
    starting_compound: str,
    total_laps: int,
) -> List[Tuple[str, int]]:
    profile: List[Tuple[str, int] | None] = [None] * total_laps
    for stint in sorted(stints, key=lambda item: int(item.get("start_lap", 1))):
        compound = str(stint.get("compound", starting_compound)).upper()
        if compound not in COMPOUND_DELTAS:
            continue
        start_lap = max(1, int(stint.get("start_lap", 1)))
        end_lap = min(total_laps, int(stint.get("end_lap", total_laps)))
        for lap in range(start_lap, end_lap + 1):
            profile[lap - 1] = (compound, lap - start_lap + 1)

    last_compound = starting_compound.upper()
    tyre_age = 0
    for lap_index, stint_lap in enumerate(profile):
        if stint_lap is not None:
            last_compound, tyre_age = stint_lap
        else:
            tyre_age += 1
            profile[lap_index] = (last_compound, tyre_age)

    return [stint_lap for stint_lap in profile if stint_lap is not None]


def _normalize_flag_windows(flag_windows: List[Dict[str, Any]] | None) -> List[Dict[str, Any]]:
    normalized = []
    for window in flag_windows or []:
        try:
            start_lap = int(window.get("start_lap", window.get("lap_start", 0)))
            end_lap = int(window.get("end_lap", window.get("lap_end", start_lap)))
        except (TypeError, ValueError):
            continue
        if start_lap > 0 and end_lap >= start_lap:
            normalized.append({
                "type": str(window.get("type", "")).upper(),
                "start_lap": start_lap,
                "end_lap": end_lap,
            })
    return normalized


def _pit_loss_for_lap(
    lap: int,
    flag_windows: List[Dict[str, Any]],
    base_pit_loss: float,
    track_status_by_lap: List[str] | None = None,
) -> float:
    if track_status_by_lap and 1 <= lap <= len(track_status_by_lap):
        status = str(track_status_by_lap[lap - 1]).upper()
        multipliers = {"GREEN": 1.0, "YELLOW": 1.0, "VSC": 0.62, "SC": 0.52, "RED_FLAG": 0.0}
        if status in multipliers:
            return base_pit_loss * multipliers[status]

    for window in flag_windows:
        if not window["start_lap"] <= lap <= window["end_lap"]:
            continue
        flag_type = window["type"]
        if "RED" in flag_type:
            return 0.0
        if flag_type in {"SC", "SAFETY CAR", "SAFETY_CAR"} or "SAFETY" in flag_type:
            return base_pit_loss * 0.52
        if flag_type == "VSC" or "VIRTUAL SAFETY" in flag_type:
            return base_pit_loss * 0.62
    return base_pit_loss


def _pit_delta_for_lap(
    lap: int,
    actual_pit_laps: set[int],
    simulated_pit_laps: set[int],
    flag_windows: List[Dict[str, Any]],
    base_pit_loss: float,
    track_status_by_lap: List[str] | None = None,
) -> float:
    if lap in actual_pit_laps and lap in simulated_pit_laps:
        return 0.0
    pit_loss = _pit_loss_for_lap(lap, flag_windows, base_pit_loss, track_status_by_lap)
    if lap in simulated_pit_laps:
        return pit_loss
    if lap in actual_pit_laps:
        return -pit_loss
    return 0.0


def _race_clock_adjustment_per_lap(
    lap_times: List[float],
    official_time: Any,
) -> float | None:
    if not lap_times:
        return None
    try:
        official_total = float(official_time)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(official_total) or official_total <= 0:
        return None
    adjustment = (official_total - sum(lap_times)) / len(lap_times)
    if not math.isfinite(adjustment):
        return None
    return adjustment if abs(adjustment) <= MAX_RACE_CLOCK_ADJUSTMENT_PER_LAP_SECONDS else 0.0


def _field_lap_medians(
    field_lap_baselines: Dict[str, List[Dict[str, Any]]],
    total_laps: int,
) -> list[float | None]:
    lap_values: list[list[float]] = [[] for _ in range(total_laps)]
    for rows in field_lap_baselines.values():
        for index, row in enumerate(rows[:total_laps]):
            try:
                lap_time = float(row.get("actual_lap_time", 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(lap_time) and lap_time > 0:
                lap_values[index].append(lap_time)
    return [median(values) if values else None for values in lap_values]


def _normalize_lap_times(
    rows: List[Dict[str, Any]],
    total_laps: int,
    field_medians: list[float | None] | None = None,
) -> tuple[list[float], float] | None:
    observed: list[float | None] = []
    for row in rows[:total_laps]:
        try:
            lap_time = float(row.get("actual_lap_time", 0.0))
        except (TypeError, ValueError):
            lap_time = 0.0
        observed.append(lap_time if math.isfinite(lap_time) and lap_time > 0 else None)

    valid_lap_times = [lap_time for lap_time in observed if lap_time is not None]
    if not valid_lap_times:
        return None

    median_lap_time = median(valid_lap_times)
    lap_times = [
        lap_time
        if lap_time is not None
        else (
            field_medians[index]
            if field_medians is not None and index < len(field_medians) and field_medians[index] is not None
            else median_lap_time
        )
        for index, lap_time in enumerate(observed)
    ]
    for index in range(len(lap_times), total_laps):
        field_median = field_medians[index] if field_medians is not None and index < len(field_medians) else None
        lap_times.append(field_median if field_median is not None else median_lap_time)
    return lap_times, median_lap_time


def _cliff_penalty_seconds(eff_age: float, cliff_lap: float, k2: float) -> float:
    excess = max(0.0, eff_age - cliff_lap)
    return min(MAX_CLIFF_PENALTY_SECONDS, k2 * excess ** 2)


def _out_lap_warmup_penalty(compound: str, track_temp_c: float | None) -> float:
    penalty = {
        "SOFT": 0.0,
        "MEDIUM": 0.30,
        "HARD": 0.85,
        "INTERMEDIATE": 0.40,
        "WET": 0.40,
    }.get(compound.upper(), 0.0)
    if track_temp_c is not None and math.isfinite(track_temp_c):
        if track_temp_c < 28.0:
            penalty *= 1.3
        elif track_temp_c > 42.0:
            penalty *= 0.8
    return penalty


def build_field_cum_times_by_lap(
    field_lap_baselines: Dict[str, List[Dict[str, Any]]] | None,
    total_laps: int,
    field_actual_times: Dict[str, float] | None = None,
    target_driver_number: int | str | None = None,
    driver_laps_completed: Dict[str, int] | None = None,
) -> List[List[float]]:
    """Build sorted cumulative finish timestamps per lap for the active field."""
    cumulative_by_lap: List[List[float]] = [[] for _ in range(max(0, total_laps))]
    normalized_baselines = field_lap_baselines or {}
    field_medians = _field_lap_medians(normalized_baselines, total_laps)
    target_key = str(target_driver_number) if target_driver_number is not None else None
    completed_laps = driver_laps_completed or {}
    target_rows = normalized_baselines.get(target_key) if target_key is not None else None
    target_adjustment = None
    if target_rows and field_actual_times is not None:
        try:
            target_lap_count = min(max(int(completed_laps.get(target_key, total_laps)), 0), total_laps)
        except (TypeError, ValueError):
            target_lap_count = total_laps
        normalized_target = _normalize_lap_times(
            target_rows[:target_lap_count],
            target_lap_count,
            field_medians[:target_lap_count],
        )
        if normalized_target is not None:
            target_laps, _ = normalized_target
            target_adjustment = _race_clock_adjustment_per_lap(
                target_laps,
                field_actual_times.get(target_key),
            )
    for driver_key, driver_laps in normalized_baselines.items():
        if target_key is not None and str(driver_key) == target_key:
            continue
        if field_actual_times is not None and str(driver_key) not in field_actual_times:
            continue
        try:
            active_laps = min(max(int(completed_laps.get(str(driver_key), total_laps)), 0), total_laps)
        except (TypeError, ValueError):
            active_laps = total_laps
        if active_laps == 0:
            continue
        normalized = _normalize_lap_times(
            driver_laps[:active_laps],
            active_laps,
            field_medians[:active_laps],
        )
        if normalized is None:
            continue
        lap_times, _ = normalized
        baseline_total = sum(lap_times)
        try:
            official_total = float((field_actual_times or {}).get(str(driver_key), baseline_total))
        except (TypeError, ValueError):
            official_total = baseline_total
        if not math.isfinite(official_total) or official_total <= 0:
            official_total = baseline_total
        adjustment_per_lap = target_adjustment
        if adjustment_per_lap is None:
            adjustment_per_lap = _race_clock_adjustment_per_lap(lap_times, official_total) or 0.0
        elapsed = 0.0
        for lap_index in range(active_laps):
            lap_time = lap_times[lap_index] if lap_index < len(lap_times) and lap_times[lap_index] else 0.0
            elapsed += lap_time + adjustment_per_lap
            cumulative_by_lap[lap_index].append(elapsed)
    for timestamps in cumulative_by_lap:
        timestamps.sort()
    return cumulative_by_lap


def build_rival_traffic_data(
    driver_lap_baselines: Dict[str, List[Dict[str, Any]]],
    driver_codes: Dict[str, str],
    total_laps: int,
    field_actual_times: Dict[str, float],
    target_driver_number: int | str | None,
    driver_laps_completed: Dict[str, int] | None = None,
) -> Dict[str, Dict[str, Any]]:
    """Build per-rival lap and cumulative timing data for traffic simulation."""
    target_key = str(target_driver_number) if target_driver_number is not None else None
    completed_laps = driver_laps_completed or {}
    field_medians = _field_lap_medians(driver_lap_baselines, total_laps)
    target_rows = driver_lap_baselines.get(target_key) if target_key is not None else None
    target_adjustment = None
    if target_rows:
        try:
            target_lap_count = min(max(int(completed_laps.get(target_key, total_laps)), 0), total_laps)
        except (TypeError, ValueError):
            target_lap_count = total_laps
        normalized_target = _normalize_lap_times(
            target_rows[:target_lap_count],
            target_lap_count,
            field_medians[:target_lap_count],
        )
        if normalized_target is not None:
            target_observed, _ = normalized_target
            target_adjustment = _race_clock_adjustment_per_lap(
                target_observed,
                field_actual_times.get(target_key),
            )
    rivals: Dict[str, Dict[str, Any]] = {}
    for driver_key, rows in driver_lap_baselines.items():
        number = str(driver_key)
        if number == target_key or not rows:
            continue
        try:
            active_laps = min(
                max(int(completed_laps.get(number, total_laps)), 0),
                total_laps,
            )
        except (TypeError, ValueError):
            active_laps = total_laps
        if active_laps == 0:
            continue
        normalized = _normalize_lap_times(rows[:active_laps], active_laps, field_medians[:active_laps])
        if normalized is None:
            continue
        lap_times, fallback_lap = normalized
        pitting: list[bool] = []
        for row in rows[:active_laps]:
            pitting.append(bool(row.get("is_pit_in", False) or row.get("is_pit_out", False)))
        while len(lap_times) < active_laps:
            lap_times.append(fallback_lap)
            pitting.append(False)
        try:
            official_time = float(field_actual_times[number])
        except (KeyError, TypeError, ValueError):
            official_time = sum(lap_times)
        if not math.isfinite(official_time) or official_time <= 0:
            official_time = sum(lap_times)
        adjustment = target_adjustment
        if adjustment is None:
            adjustment = _race_clock_adjustment_per_lap(lap_times, official_time) or 0.0
        active_lap_times = [lap_time + adjustment for lap_time in lap_times]
        cumulative: list[float] = []
        elapsed = 0.0
        for lap_time in active_lap_times:
            elapsed += lap_time
            cumulative.append(elapsed)
        adjusted_lap_times = list(active_lap_times)
        while len(adjusted_lap_times) < total_laps:
            adjusted_lap_times.append(active_lap_times[-1])
            cumulative.append(elapsed)
            pitting.append(False)
        code = str(driver_codes.get(number) or number)
        rivals[code] = {
            "driver_number": int(number) if number.isdigit() else number,
            "rival_lap_time": adjusted_lap_times,
            "rival_cum_time": cumulative,
            "is_pitting": pitting[:total_laps],
            "active_laps": active_laps,
        }
    return rivals


def _sum_pit_loss_for_stops(
    pit_stops: List[Dict[str, Any]],
    flag_windows: List[Dict[str, Any]],
    base_pit_loss: float,
    track_status_by_lap: List[str] | None = None,
) -> float:
    if not pit_stops:
        return 0.0

    return sum(
        _pit_loss_for_lap(int(stop.get("lap", 0)), flag_windows, base_pit_loss, track_status_by_lap)
        for stop in pit_stops
        if stop.get("lap") is not None
    )


def _pit_loss_total(
    pit_stops: List[Dict[str, Any]],
    flag_windows: List[Dict[str, Any]],
    base_pit_loss: float,
    fallback_stop_count: int = 0,
    track_status_by_lap: List[str] | None = None,
) -> float:
    if pit_stops:
        return _sum_pit_loss_for_stops(pit_stops, flag_windows, base_pit_loss, track_status_by_lap)
    return max(0, fallback_stop_count) * base_pit_loss


def _pit_loss_components(total_pit_loss: float, stop_count: int) -> dict[str, float]:
    stationary_loss = max(0, stop_count) * NORMAL_STATIONARY_PIT_STOP_SECONDS
    return {
        "pit_lane_transit_loss": round(max(0.0, total_pit_loss - stationary_loss), 1),
        "stationary_pit_loss": round(stationary_loss, 1),
    }


def _lap_effect_seconds(
    compound: str,
    tyre_age: int,
    lap_number: int,
    track_km: float,
    track_temp_c: float | None,
    is_wet_track: bool,
    wear_multiplier: float = 1.0,
    soft_degradation_scale: float = 1.0,
    cliff_lap: int | None = None,
    surface: str = "DRY",
) -> tuple[float, bool]:
    compound_offset = COMPOUND_DELTAS[compound]
    deg_rate = DEG_RATES_PER_KM[compound] * track_km
    if compound == "SOFT":
        deg_rate *= soft_degradation_scale
    if surface == "DRY" and compound == "INTERMEDIATE":
        deg_rate *= 3.0
    elif surface == "DRY" and compound == "WET":
        deg_rate *= 3.5
    if track_temp_c is not None and math.isfinite(track_temp_c):
        deg_rate *= 1.0 + max(0.0, track_temp_c - 30.0) * 0.015
    deg_rate *= wear_multiplier
    degradation = deg_rate * tyre_age
    if cliff_lap is None:
        windows = get_tyre_windows(58, track_km)
        cliff_lap = int(windows[compound]["cliff_lap"])
    cliff_hit = tyre_age > cliff_lap
    excess_laps = tyre_age - cliff_lap
    cliff_loss = (1.2 * excess_laps + 0.35 * excess_laps ** 2) if cliff_hit else 0.0
    cold_out_lap = 0.9 if compound == "HARD" and tyre_age == 1 else 0.4 if compound == "MEDIUM" and tyre_age == 1 else 0.0

    weather_loss = 0.0
    if is_wet_track and compound in {"SOFT", "MEDIUM", "HARD"}:
        weather_loss = 18.0
    elif not is_wet_track and compound in {"INTERMEDIATE", "WET"}:
        weather_loss = 6.0 * max(0, tyre_age - 1)

    fuel_burn = -0.033 * lap_number
    track_rubber = -0.018 * lap_number
    return (
        compound_offset + degradation + cliff_loss + cold_out_lap + weather_loss + fuel_burn + track_rubber,
        cliff_hit,
    )


def predict_base_lap(
    lap: int,
    total_laps: int,
    compound: str,
    eff_age: float,
    surface_state: str,
    params: Dict[str, Any],
) -> float:
    """Predict modeled clean lap pace before driver-specific residuals and pit loss."""
    compound = compound.upper()
    surface = surface_state.upper()
    base_lap = float(params["base_lap_time"])
    beta_fuel = float(params.get("beta_fuel", 0.033))
    beta_evo = float(params.get("beta_evo", 0.015))
    offsets = params.get("compound_offsets", COMPOUND_DELTAS)
    k1 = params.get("k1", DEG_RATES_PER_KM)
    k2 = params.get("k2", {})
    cliff_laps = params["cliff_laps"]

    cliff_excess = max(0.0, eff_age - float(cliff_laps[compound]))
    pace = (
        base_lap
        + beta_fuel * (total_laps - lap)
        - beta_evo * lap
        + float(offsets[compound])
        + float(k1[compound]) * eff_age
        + _cliff_penalty_seconds(
            eff_age,
            float(cliff_laps[compound]),
            float(k2.get(compound, DEFAULT_CLIFF_K2)),
        )
    )
    if compound in {"SOFT", "MEDIUM", "HARD"}:
        if surface == "WET":
            pace += 22.0
        elif surface == "DAMP":
            pace += 6.5
    elif surface == "DRY":
        pace += 4.0 if compound == "INTERMEDIATE" else 7.5
    elif surface == "DAMP" and compound == "WET":
        pace += 2.5
    return pace


def _effective_tyre_ages(
    profile: List[Tuple[str, int]],
    baseline: List[Dict[str, Any]] | None,
    surfaces: List[str],
    total_laps: int,
    stint_start_laps: set[int] | None = None,
) -> List[float]:
    ages: list[float] = []
    current_stint_id: Any = None
    current_age = 0.0
    previous_compound: str | None = None
    previous_reported_age: float | None = None
    reset_laps = stint_start_laps or set()
    for index, (compound, reported_age) in enumerate(profile):
        lap = index + 1
        supplied_stint = baseline[index].get("actual_stint_id") if baseline and index < len(baseline) else None
        reported_age = float(reported_age)
        stint_reset = previous_reported_age is not None and reported_age <= 1.0 and previous_reported_age > reported_age
        if (
            lap == 1
            or lap in reset_laps
            or (supplied_stint is not None and supplied_stint != current_stint_id)
            or compound != previous_compound
            or stint_reset
        ):
            current_age = 0.0
            current_stint_id = supplied_stint
        increment = 1.0 + 0.25 * ((total_laps - lap) / max(total_laps, 1))
        surface = str(surfaces[index]).upper()
        if compound in {"INTERMEDIATE", "WET"} and surface == "DRY":
            increment *= 3.0
        current_age += increment
        ages.append(current_age)
        previous_compound = compound
        previous_reported_age = reported_age
    return ages


def _simulate_residual_counterfactual(
    *,
    grand_prix: str,
    benchmark_time: float,
    track_km: float,
    total_laps: int,
    base_pit_loss: float,
    track_temp_c: float | None,
    flags: List[Dict[str, Any]],
    planned_profile: List[Tuple[str, int]],
    actual_stops: List[Dict[str, Any]],
    planned_stops: List[Dict[str, Any]],
    baseline: List[Dict[str, Any]],
    surfaces: List[str],
    track_status_by_lap: List[str],
    field_cum_times_by_lap: List[List[float]] | None,
    rival_traffic_data: Dict[str, Dict[str, Any]] | None,
    calibrated_physics: Dict[str, Any] | None,
    overtaking_profile: Dict[str, float],
    served_incident_time_penalty: float,
) -> Dict[str, Any]:
    """Reconstruct a counterfactual race from the driver's lap-level baseline."""
    if len(baseline) != total_laps:
        raise ValueError(f"Driver lap baseline must contain exactly {total_laps} laps.")

    windows = get_tyre_windows(total_laps, track_km, grand_prix)
    normalized_baseline = baseline
    actual_profile: list[Tuple[str, int]] = []
    for lap_index, row in enumerate(normalized_baseline):
        compound = str(row.get("actual_compound") or "MEDIUM").upper()
        if compound not in COMPOUND_DELTAS:
            compound = "MEDIUM"
        actual_profile.append((compound, int(row.get("actual_tyre_age") or 0)))

    actual_pit_laps = {int(stop["lap"]) for stop in actual_stops}
    if not actual_pit_laps:
        actual_pit_laps = {
            int(row.get("lap", index + 1))
            for index, row in enumerate(normalized_baseline)
            if row.get("is_pit_in")
        }
    planned_stops_by_lap = {int(stop["lap"]): stop for stop in planned_stops}
    planned_pit_laps = set(planned_stops_by_lap)
    exact_strategy = (
        actual_pit_laps == set(planned_stops_by_lap)
        and all(planned_profile[index][0] == actual_profile[index][0] for index in range(total_laps))
    )

    green_lap_candidates = [
        float(row["actual_lap_time"])
        for index, row in enumerate(normalized_baseline)
        if index > 0
        and track_status_by_lap[index] == "GREEN"
        and not row.get("is_pit_in")
        and not row.get("is_pit_out")
        and math.isfinite(float(row.get("actual_lap_time", 0.0)))
        and 45.0 <= float(row.get("actual_lap_time", 0.0)) <= 180.0
    ]
    median_green_lap_time = (
        median(green_lap_candidates) if green_lap_candidates else None
    )
    base_lap_time = median(
        [
            float(row["actual_lap_time"])
            for row in normalized_baseline
            if not row.get("is_pit_in")
            and not row.get("is_pit_out")
            and math.isfinite(float(row.get("actual_lap_time", 0.0)))
            and 45.0 <= float(row.get("actual_lap_time", 0.0)) <= 180.0
        ]
        or [benchmark_time / max(total_laps, 1)]
    )
    params = {
        "base_lap_time": base_lap_time,
        "beta_fuel": 0.033,
        "beta_evo": 0.015,
        "compound_offsets": dict(COMPOUND_DELTAS),
        "k1": {compound: DEG_RATES_PER_KM[compound] * track_km for compound in COMPOUND_DELTAS},
        "k2": {compound: DEFAULT_CLIFF_K2 for compound in COMPOUND_DELTAS},
        "cliff_laps": {compound: windows[compound]["max_useful_life"] for compound in COMPOUND_DELTAS},
    }
    if calibrated_physics:
        compound_offsets = calibrated_physics.get("compound_offsets")
        if isinstance(compound_offsets, dict):
            for compound, value in compound_offsets.items():
                compound = str(compound).upper()
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if compound not in COMPOUND_DELTAS or not math.isfinite(value):
                    continue
                offset_bounds = {
                    "SOFT": (-2.5, 0.0),
                    "MEDIUM": (0.0, 0.0),
                    "HARD": (0.0, 2.5),
                    "INTERMEDIATE": (0.0, 8.0),
                    "WET": (0.0, 15.0),
                }
                lower, upper = offset_bounds[compound]
                params["compound_offsets"][compound] = min(upper, max(lower, value))
        for key, lower, upper in (("k1", 0.015, 0.25), ("k2", 0.010, 0.15)):
            calibrated_values = calibrated_physics.get(key)
            if not isinstance(calibrated_values, dict):
                continue
            for compound, value in calibrated_values.items():
                compound = str(compound).upper()
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if compound in COMPOUND_DELTAS and math.isfinite(value):
                    params[key][compound] = min(upper, max(lower, value))
        for key, lower, upper in (("beta_fuel", 0.0, 0.08), ("beta_evo", 0.0, 0.045)):
            value = calibrated_physics.get(key)
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                params[key] = min(upper, max(lower, value))
    actual_ages = _effective_tyre_ages(actual_profile, normalized_baseline, surfaces, total_laps)
    planned_ages = _effective_tyre_ages(
        planned_profile,
        None,
        surfaces,
        total_laps,
        {int(stop["lap"]) + 1 for stop in planned_stops},
    )
    if exact_strategy:
        planned_ages = list(actual_ages)
    normalized_actual_times = _normalize_lap_times(normalized_baseline, total_laps)
    if normalized_actual_times is None:
        raise ValueError("Driver lap baseline does not contain any valid lap times.")
    actual_lap_times, _ = normalized_actual_times
    benchmark_adjustment_per_lap = _race_clock_adjustment_per_lap(
        actual_lap_times,
        benchmark_time,
    )
    if benchmark_adjustment_per_lap is None:
        benchmark_adjustment_per_lap = 0.0
    normalized_field_times = field_cum_times_by_lap or [[] for _ in range(total_laps)]
    if len(normalized_field_times) != total_laps:
        normalized_field_times = (normalized_field_times + [[] for _ in range(total_laps)])[:total_laps]
    normalized_field_times = [sorted(float(value) for value in times if math.isfinite(float(value))) for times in normalized_field_times]
    normalized_rivals: Dict[str, Dict[str, Any]] = {}
    for code, rival in (rival_traffic_data or {}).items():
        lap_times = list(rival.get("rival_lap_time") or [])
        cumulative = list(rival.get("rival_cum_time") or [])
        pitting = list(rival.get("is_pitting") or [])
        if len(lap_times) < total_laps or len(cumulative) < total_laps:
            continue
        try:
            active_laps = int(rival.get("active_laps", total_laps))
        except (TypeError, ValueError):
            active_laps = total_laps
        normalized_rivals[str(code)] = {
            "driver_number": rival.get("driver_number"),
            "lap_times": [float(value) for value in lap_times[:total_laps]],
            "cumulative": [float(value) for value in cumulative[:total_laps]],
            "is_pitting": [bool(value) for value in (pitting[:total_laps] + [False] * total_laps)[:total_laps]],
            "active_laps": min(max(active_laps, 0), total_laps),
        }

    lap_breakdown: list[dict[str, Any]] = []
    severe_wet_slick_mismatch_laps: list[int] = []
    pit_loss_applied: list[dict[str, Any]] = []
    total_cliff_penalty = 0.0
    simulated_total = 0.0
    cumulative_delta = 0.0
    simulated_cumulative_time = 0.0
    actual_cumulative_time = 0.0
    actual_cumulative_by_lap: list[float] = []
    traffic_wear_extra = 0.0
    laps_in_traffic = 0
    overtakes_completed = 0
    overtakes_blocked = 0
    overtaken_rival_codes: set[str] = set()
    pit_rejoin_traffic_cars = 0
    time_lost_in_traffic = 0.0
    neutralized_statuses = {"SC", "RED_FLAG"}
    neutralization_lapped_at_start = False
    neutralization_start_gap_to_ahead: float | None = None
    for index, ((compound, tyre_age), eff_age) in enumerate(zip(planned_profile, planned_ages)):
        lap = index + 1
        surface = surfaces[index]
        track_status = track_status_by_lap[index]
        previous_track_status = track_status_by_lap[index - 1] if index > 0 else None
        neutralized = track_status in neutralized_statuses
        if not neutralized:
            neutralization_lapped_at_start = False
            neutralization_start_gap_to_ahead = None
        elif previous_track_status not in neutralized_statuses:
            neutralization_lapped_at_start = False
            if index > 0 and median_green_lap_time is not None:
                start_rival_times = [
                    rival["cumulative"][index - 1]
                    for rival in normalized_rivals.values()
                    if index - 1 < rival["active_laps"]
                    and not rival["is_pitting"][index - 1]
                    and math.isfinite(rival["cumulative"][index - 1])
                ]
                start_field_times = start_rival_times or normalized_field_times[index - 1]
                start_cars_ahead = [
                    rival_time
                    for rival_time in start_field_times
                    if rival_time < simulated_cumulative_time
                ]
                if start_cars_ahead:
                    neutralization_start_gap_to_ahead = (
                        simulated_cumulative_time - max(start_cars_ahead)
                    )
                prior_rival_times = [
                    rival["cumulative"][index - 1]
                    for rival in normalized_rivals.values()
                    if index - 1 < rival["active_laps"]
                    and not rival["is_pitting"][index - 1]
                    and math.isfinite(rival["cumulative"][index - 1])
                ]
                prior_field_times = (
                    prior_rival_times
                    or normalized_field_times[index - 1]
                )
                if prior_field_times:
                    prior_leader_time = min(prior_field_times)
                    neutralization_lapped_at_start = (
                        simulated_cumulative_time - prior_leader_time
                        >= 0.95 * median_green_lap_time
                    )
        lap_down_at_neutralization_start = (
            neutralization_lapped_at_start if neutralized else False
        )
        simulated_out_lap = lap > 1 and lap - 1 in planned_pit_laps
        actual_out_lap = bool(normalized_baseline[index].get("is_pit_out"))
        strategy_identical_through_lap = (
            {lap_number for lap_number in actual_pit_laps if lap_number <= lap}
            == {lap_number for lap_number in planned_pit_laps if lap_number <= lap}
            and all(
                planned_profile[prior_index][0] == actual_profile[prior_index][0]
                for prior_index in range(index + 1)
            )
        )
        traffic_rival: tuple[str, Dict[str, Any], float] | None = None
        traffic_gap_start: float | None = None
        following = False
        actual_following = False
        actual_gap: float | None = None
        closest_rival_code: str | None = None
        rejoin_traffic_count = 0
        if simulated_out_lap:
            traffic_wear_extra = 0.0
        if track_status == "GREEN" and lap > 1:
            if not actual_out_lap and not normalized_baseline[index].get("is_pit_in"):
                actual_rival_positions = [
                    rival["cumulative"][index - 1]
                    for rival in normalized_rivals.values()
                    if index < rival["active_laps"]
                    and not rival["is_pitting"][index]
                    and rival["cumulative"][index - 1] < actual_cumulative_time
                ]
                if actual_rival_positions:
                    actual_gap = actual_cumulative_time - max(actual_rival_positions)
                    actual_following = actual_gap <= DIRTY_AIR_RANGE_SECONDS
            rival_positions = []
            for rival_code, rival in normalized_rivals.items():
                if index >= rival["active_laps"] or rival["is_pitting"][index]:
                    continue
                rival_start_time = rival["cumulative"][index - 1]
                if rival_start_time < simulated_cumulative_time:
                    rival_positions.append((rival_start_time, rival_code, rival))
            rival_positions.sort(key=lambda item: item[0])
            if rival_positions:
                rival_start_time, rival_code, rival = rival_positions[-1]
                closest_rival_code = rival_code
                gap = simulated_cumulative_time - rival_start_time
                traffic_rival = (rival_code, rival, rival_start_time)
                traffic_gap_start = gap
                following = gap <= DIRTY_AIR_RANGE_SECONDS
            if simulated_out_lap:
                rejoin_traffic_count = sum(
                    1
                    for rival in normalized_rivals.values()
                    if index < rival["active_laps"]
                    if not rival["is_pitting"][index]
                    and abs(simulated_cumulative_time - rival["cumulative"][index - 1]) <= 2.0
                )
                pit_rejoin_traffic_cars += rejoin_traffic_count
            if following:
                laps_in_traffic += 1
        if not exact_strategy and not strategy_identical_through_lap and track_status == "GREEN" and lap > 1:
            simulated_age_increment = (
                planned_ages[index] - planned_ages[index - 1]
                if index > 0
                and not simulated_out_lap
                and planned_profile[index][0] == planned_profile[index - 1][0]
                else planned_ages[index]
            )
            actual_age_increment = (
                actual_ages[index] - actual_ages[index - 1]
                if index > 0
                and not actual_out_lap
                and actual_profile[index][0] == actual_profile[index - 1][0]
                else actual_ages[index]
            )
            traffic_wear_extra += 0.2 * (
                (simulated_age_increment if following else 0.0)
                - (actual_age_increment if actual_following else 0.0)
            )
        effective_age = max(0.0, eff_age + (traffic_wear_extra if not exact_strategy else 0.0))
        cliff_lap = float(params["cliff_laps"][compound])
        cliff_excess = max(0.0, effective_age - cliff_lap)
        cliff_penalty = _cliff_penalty_seconds(
            effective_age,
            cliff_lap,
            float(params["k2"][compound]),
        )
        surface_penalty = 0.0
        if compound in {"SOFT", "MEDIUM", "HARD"}:
            if surface == "WET":
                surface_penalty = 22.0
                severe_wet_slick_mismatch_laps.append(lap)
            elif surface == "DAMP":
                surface_penalty = 6.5
        elif surface == "DRY":
            surface_penalty = 4.0 if compound == "INTERMEDIATE" else 7.5
        elif surface == "DAMP" and compound == "WET":
            surface_penalty = 2.5

        real_compound, _ = actual_profile[index]
        real_eff_age = actual_ages[index]
        real_predicted = predict_base_lap(
            lap,
            total_laps,
            real_compound,
            real_eff_age,
            surface,
            params,
        )
        simulated_predicted = predict_base_lap(
            lap,
            total_laps,
            compound,
            effective_age,
            surface,
            params,
        )

        pit_delta = _pit_delta_for_lap(
            lap,
            actual_pit_laps,
            planned_pit_laps,
            flags,
            base_pit_loss,
            track_status_by_lap,
        )
        warmup_delta = 0.0
        if track_status == "GREEN":
            if simulated_out_lap:
                warmup_delta += _out_lap_warmup_penalty(compound, track_temp_c)
            if actual_out_lap:
                warmup_delta -= _out_lap_warmup_penalty(real_compound, track_temp_c)

        physics_delta = simulated_predicted - real_predicted
        if track_status == "VSC":
            physics_delta *= 0.62

        lap_delta = physics_delta + pit_delta + warmup_delta
        actual_time = actual_lap_times[index] + benchmark_adjustment_per_lap
        sim_time = actual_time + lap_delta
        dirty_air_loss = 0.0
        traffic_blocked = False
        blocked_by: str | None = None
        overtake_completed = False
        overtake_rival: str | None = None
        traffic_delta_seconds = float(overtaking_profile["dirty_air_loss"]) * (
            _dirty_air_exposure(traffic_gap_start) - _dirty_air_exposure(actual_gap)
        )
        drs_eligible = False
        effective_pass_threshold = float(overtaking_profile["p_pass"])
        if not exact_strategy and not strategy_identical_through_lap:
            sim_time += traffic_delta_seconds
        if following and traffic_rival is not None:
            dirty_air_loss = float(overtaking_profile["dirty_air_loss"])
            time_lost_in_traffic += dirty_air_loss
            raw_cumulative_time = simulated_cumulative_time + sim_time
            rival_code, rival, _ = traffic_rival
            rival_finish_time = rival["cumulative"][index]
            actual_passed = (
                rival["cumulative"][index - 1] < actual_cumulative_time
                and actual_cumulative_time + actual_time < rival_finish_time
                and not actual_out_lap
                and not normalized_baseline[index].get("is_pit_in")
            )
            if raw_cumulative_time <= rival_finish_time:
                rival_ahead_time = rival["cumulative"][index - 1]
                rivals_ahead = [
                    (other["cumulative"][index - 1], other_code, other)
                    for other_code, other in normalized_rivals.items()
                    if other_code != rival_code
                    and index < other["active_laps"]
                    and not other["is_pitting"][index]
                    and other["cumulative"][index - 1] < simulated_cumulative_time
                ]
                rivals_ahead.sort(key=lambda item: item[0], reverse=True)
                next_rival = next(
                    (
                        item for item in rivals_ahead
                        if item[1] != rival_code
                    ),
                    None,
                )
                other_ahead = [
                    other_time
                    for other_time, other_code, _ in rivals_ahead
                    if other_code != rival_code
                    and other_time < rival_ahead_time
                ]
                rival_gap_to_car_ahead = (
                    rival_ahead_time - max(other_ahead) if other_ahead else float("inf")
                )
                drs_eligible = (
                    traffic_gap_start is not None
                    and traffic_gap_start <= 1.0
                    and lap > 2
                    and surface == "DRY"
                    and rival_gap_to_car_ahead > 1.0
                )
                effective_pass_threshold -= (
                    float(overtaking_profile["drs_bonus"]) if drs_eligible else 0.0
                )
                pace_advantage = rival["lap_times"][index] - sim_time
                if pace_advantage >= effective_pass_threshold:
                    if not exact_strategy and not strategy_identical_through_lap:
                        battle_finish_time = min(
                            raw_cumulative_time + 0.35,
                            rival_finish_time - 0.15,
                        )
                        if next_rival is not None:
                            next_rival_finish_time = next_rival[2]["cumulative"][index]
                            if battle_finish_time <= next_rival_finish_time:
                                traffic_blocked = True
                                blocked_by = next_rival[1]
                                overtakes_blocked += 1
                                battle_finish_time = max(
                                    battle_finish_time,
                                    next_rival_finish_time + 0.45,
                                )
                        sim_time = battle_finish_time - simulated_cumulative_time
                        if (
                            battle_finish_time < rival_finish_time
                            and not actual_passed
                            and rival_code not in overtaken_rival_codes
                        ):
                            overtakes_completed += 1
                            overtaken_rival_codes.add(rival_code)
                            overtake_completed = True
                            overtake_rival = rival_code
                else:
                    if not exact_strategy and not strategy_identical_through_lap:
                        traffic_blocked = True
                        blocked_by = rival_code
                        overtakes_blocked += 1
                        sim_time = max(
                            sim_time,
                            rival_finish_time + 0.45 - simulated_cumulative_time,
                        )
        actual_cumulative_time += actual_time
        actual_cumulative_by_lap.append(actual_cumulative_time)
        simulated_cumulative_time += sim_time
        spacing_correction = 0.0
        lap_down_at_neutralization_end = False
        status = track_status_by_lap[index]
        next_status = track_status_by_lap[index + 1] if index + 1 < total_laps else None
        block_ended = (
            status in neutralized_statuses
            and next_status not in neutralized_statuses
        )
        if block_ended and not strategy_identical_through_lap:
            spacing = 0.3 if status == "RED_FLAG" else 0.8
            active_rival_times = sorted(
                rival["cumulative"][index]
                for rival in normalized_rivals.values()
                if index < rival["active_laps"]
                and not rival["is_pitting"][index]
                and math.isfinite(rival["cumulative"][index])
            )
            field_times = active_rival_times or normalized_field_times[index]
            if field_times and median_green_lap_time is not None:
                leader_time = field_times[0]
                lapped_at_neutralization_end = (
                    simulated_cumulative_time - leader_time
                    >= 0.95 * median_green_lap_time
                )
                lap_down_at_neutralization_end = lapped_at_neutralization_end
                if not neutralization_lapped_at_start and not lapped_at_neutralization_end:
                    cars_ahead = [
                        field_time
                        for field_time in field_times
                        if field_time < simulated_cumulative_time
                    ]
                    cars_behind = [
                        field_time
                        for field_time in field_times
                        if field_time >= simulated_cumulative_time
                    ]
                    if cars_ahead:
                        car_ahead_time = cars_ahead[-1]
                        gap_to_car_ahead = simulated_cumulative_time - car_ahead_time
                        sc_laps_count = 1
                        block_start_index = index - 1
                        while (
                            block_start_index >= 0
                            and track_status_by_lap[block_start_index] in neutralized_statuses
                        ):
                            sc_laps_count += 1
                            block_start_index -= 1
                        catch_up_limit = min(
                            max(0.0, gap_to_car_ahead - spacing),
                            sc_laps_count * 12.0,
                        )
                        bunched_time = simulated_cumulative_time - catch_up_limit
                        if cars_behind:
                            car_behind_time = cars_behind[0]
                            latest_order_preserving_time = car_behind_time - 0.001
                            if latest_order_preserving_time <= car_ahead_time:
                                bunched_time = simulated_cumulative_time
                            else:
                                bunched_time = min(bunched_time, latest_order_preserving_time)
                        bunched_time = max(bunched_time, leader_time)
                        if bunched_time < simulated_cumulative_time:
                            spacing_correction = bunched_time - simulated_cumulative_time
                            max_start_gap_catchup = max(
                                0.0,
                                (neutralization_start_gap_to_ahead or 0.0) - spacing,
                            )
                            spacing_correction = max(
                                spacing_correction,
                                -max_start_gap_catchup,
                            )
                    elif cars_behind:
                        bunched_time = cars_behind[0] - spacing
                        if simulated_cumulative_time < bunched_time:
                            spacing_correction = bunched_time - simulated_cumulative_time
            sim_time += spacing_correction
            simulated_cumulative_time += spacing_correction
        lap_delta += spacing_correction
        simulated_total += sim_time
        cumulative_delta = simulated_cumulative_time - actual_cumulative_time
        total_cliff_penalty += cliff_penalty
        pit_loss = (
            _pit_loss_for_lap(lap, flags, base_pit_loss, track_status_by_lap)
            if lap in planned_stops_by_lap
            else 0.0
        )
        if lap in planned_stops_by_lap:
            pit_loss_applied.append({
                "lap": lap,
                "track_status": track_status,
                "green_flag_pit_loss_seconds": round(base_pit_loss, 4),
                "pit_loss_seconds": round(pit_loss, 4),
            })
        lap_breakdown.append({
            "lap": lap,
            "sim_time": round(sim_time, 4),
            "actual_time": round(actual_time, 4),
            "cum_delta": round(cumulative_delta, 4),
            "compound": compound,
            "tyre_age": round(effective_age, 3),
            "cliff_penalty": round(cliff_penalty, 4),
            "surface_penalty": round(surface_penalty, 4),
            "simulated_lap_time_seconds": round(sim_time, 4),
            "clean_lap_time_seconds": round(sim_time - pit_loss, 4),
            "traffic_loss_seconds": round(dirty_air_loss, 4),
            "dirty_air_loss_seconds": round(dirty_air_loss, 4),
            "traffic_blocked": traffic_blocked,
            "blocked_by": blocked_by,
            "closest_rival": closest_rival_code,
            "overtake_completed": overtake_completed,
            "overtake_rival": overtake_rival,
            "drs_eligible": drs_eligible,
            "p_pass_effective": round(effective_pass_threshold, 4),
            "gap_start_seconds": round(traffic_gap_start, 4) if traffic_gap_start is not None else None,
            "traffic_wear_multiplier": 1.2 if following else 1.0,
            "actual_laps_in_traffic": actual_following,
            "traffic_delta_seconds": round(traffic_delta_seconds, 4),
            "pit_rejoin_traffic_cars": rejoin_traffic_count,
            "pit_loss_seconds": round(pit_loss, 4),
            "pit_delta_seconds": round(pit_delta, 4),
            "strategy_physics_delta_seconds": round(physics_delta, 4),
            "track_status": track_status,
            "warmup_penalty_seconds": round(warmup_delta, 4),
            "safety_car_spacing_adjustment_seconds": round(spacing_correction, 4),
            "lap_down_at_neutralization_start": lap_down_at_neutralization_start,
            "lap_down_at_neutralization_end": lap_down_at_neutralization_end,
            "vsc_neutralized": track_status == "VSC",
            "tyre_cliff_hit": cliff_excess > 0,
        })

    actual_finish_time = actual_cumulative_by_lap[-1] if actual_cumulative_by_lap else benchmark_time
    total_delta = simulated_cumulative_time - actual_finish_time
    simulated_total = benchmark_time + total_delta

    total_pit_loss = _pit_loss_total(
        planned_stops, flags, base_pit_loss, len(planned_stops), track_status_by_lap
    )
    actual_pit_loss = _pit_loss_total(
        actual_stops, flags, base_pit_loss, len(actual_stops), track_status_by_lap
    )
    cliff_laps_hit = sum(1 for row in lap_breakdown if row["tyre_cliff_hit"])
    return {
        "simulated_time_seconds": round(simulated_total, 4),
        "total_time_seconds": round(simulated_total, 4),
        "driver_actual_time_seconds": round(benchmark_time, 4),
        "actual_total_time_seconds": round(benchmark_time, 4),
        "benchmark_actual_time_seconds": round(benchmark_time, 4),
        "served_incident_time_penalty": round(served_incident_time_penalty, 4),
        "total_net_delta": round(total_delta, 4),
        "delta_seconds": round(total_delta, 4),
        "time_delta_seconds": round(total_delta, 4),
        "pace_delta": round(total_delta - (total_pit_loss - actual_pit_loss), 4),
        "net_pit_delta": round(total_pit_loss - actual_pit_loss, 4),
        "total_delta": round(total_delta, 4),
        "baseline_total_pit_loss": round(actual_pit_loss, 4),
        "simulated_total_pit_loss": round(total_pit_loss, 4),
        "is_faster": total_delta < 0,
        "total_stops": len(planned_stops),
        "total_pit_loss": round(total_pit_loss, 4),
        "additional_pit_loss_seconds": round(total_pit_loss - actual_pit_loss, 4),
        **_pit_loss_components(total_pit_loss, len(planned_stops)),
        "base_lap_time_seconds": round(base_lap_time, 4),
        "median_green_lap_time_seconds": (
            round(median_green_lap_time, 4)
            if median_green_lap_time is not None
            else None
        ),
        "circuit": grand_prix,
        "lap_length_km": track_km,
        "total_laps": total_laps,
        "total_distance_km": round(total_laps * track_km, 3),
        "soft_degradation_scale": 1.0,
        "time_lost_in_traffic": round(time_lost_in_traffic, 4),
        "dirty_air_loss_seconds": round(time_lost_in_traffic, 4),
        "laps_in_traffic": laps_in_traffic,
        "overtakes_completed": overtakes_completed,
        "overtakes_blocked": overtakes_blocked,
        "pit_rejoin_traffic_cars": pit_rejoin_traffic_cars,
        "tyre_cliff_laps_hit": cliff_laps_hit,
        "is_wet_track": any(state == "WET" for state in surfaces),
        "surface_state": surfaces,
        "track_status_by_lap": track_status_by_lap,
        "pit_loss_applied": pit_loss_applied,
        "severe_wet_slick_mismatch_laps": severe_wet_slick_mismatch_laps,
        "total_cliff_penalty_seconds": round(total_cliff_penalty, 4),
        "exact_strategy_match": exact_strategy,
        "exact_strategy": exact_strategy,
        "track_temp_c": track_temp_c,
        "lap_breakdown": lap_breakdown,
    }


def simulate_race_strategy(
    grand_prix: str,
    driver_actual_time_s: float,
    starting_compound: str,
    pit_stops: List[Dict[str, Any]],
    flag_windows: List[Dict[str, Any]] | None = None,
    driver_actual_stops: int = 1,
    driver_actual_stints: List[Dict[str, Any]] | None = None,
    driver_actual_pit_stops: List[Dict[str, Any]] | None = None,
    served_incident_time_penalty: float = 0.0,
    track_temp_c: float | None = None,
    is_wet_track: bool = False,
    competitor_field: List[Dict[str, Any]] | None = None,
    verified_long_repair_stop: bool = False,
    surface_state: List[str] | None = None,
    driver_lap_baseline: List[Dict[str, Any]] | None = None,
    total_laps_override: int | None = None,
    green_flag_pit_loss_seconds: float | None = None,
    track_status_by_lap: List[str] | None = None,
    field_lap_baselines: Dict[str, List[Dict[str, Any]]] | None = None,
    field_cum_times_by_lap: List[List[float]] | None = None,
    rival_traffic_data: Dict[str, Dict[str, Any]] | None = None,
    calibrated_physics: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    circuit_metadata = get_circuit_metadata(grand_prix)
    canonical_grand_prix = next(
        (
            name for name in CIRCUIT_DATABASE
            if get_circuit_metadata(name)["lap_length_km"] == circuit_metadata["lap_length_km"]
            and get_circuit_metadata(name)["green_flag_pit_loss_seconds"] == circuit_metadata["green_flag_pit_loss_seconds"]
        ),
        None,
    )
    canonical_grand_prix = canonical_grand_prix or grand_prix
    overtaking_profile = CIRCUIT_OVERTAKING_PROFILES.get(
        canonical_grand_prix,
        DEFAULT_OVERTAKING_PROFILE,
    )
    circuit = CIRCUIT_DATABASE.get(canonical_grand_prix or "", {"km": 5.45, "laps": 56, "pit_loss": 24.0})
    track_km = float(circuit["km"])
    total_laps = int(total_laps_override or circuit["laps"])
    base_pit_loss = float(
        green_flag_pit_loss_seconds
        if green_flag_pit_loss_seconds is not None and math.isfinite(float(green_flag_pit_loss_seconds))
        and float(green_flag_pit_loss_seconds) > 0
        else circuit["pit_loss"]
    )
    tyre_windows = get_tyre_windows(total_laps, track_km, grand_prix)
    flags = _normalize_flag_windows(flag_windows)
    normalized_surface_state = list(surface_state or (["WET" if is_wet_track else "DRY"] * total_laps))
    if len(normalized_surface_state) != total_laps:
        normalized_surface_state = (["WET" if is_wet_track else "DRY"] * total_laps)
    if track_status_by_lap is None:
        normalized_track_status = ["GREEN"] * total_laps
        flag_status_priority = {"GREEN": 0, "YELLOW": 1, "VSC": 2, "SC": 3, "RED_FLAG": 4}
        for window in flags:
            flag_type = window["type"]
            status_name = (
                "RED_FLAG" if "RED" in flag_type
                else "SC" if "SAFETY" in flag_type or flag_type in {"SC", "SAFETY_CAR"}
                else "VSC" if "VSC" in flag_type or "VIRTUAL" in flag_type
                else "YELLOW" if "YELLOW" in flag_type
                else None
            )
            if status_name is None:
                continue
            for lap_number in range(max(1, window["start_lap"]), min(total_laps, window["end_lap"]) + 1):
                index = lap_number - 1
                if flag_status_priority[status_name] > flag_status_priority[normalized_track_status[index]]:
                    normalized_track_status[index] = status_name
    else:
        normalized_track_status = [
            str(status).upper() if str(status).upper() in {"GREEN", "YELLOW", "VSC", "SC", "RED_FLAG"}
            else "GREEN"
            for status in track_status_by_lap
        ]
    if len(normalized_track_status) != total_laps:
        normalized_track_status = ["GREEN"] * total_laps
    starting_compound = starting_compound.upper()
    if starting_compound not in COMPOUND_DELTAS:
        raise ValueError(f"Unsupported compound: {starting_compound}")
    if driver_actual_time_s <= 0:
        raise ValueError("driver_actual_time_s must be positive")
    served_incident_time_penalty = max(0.0, float(served_incident_time_penalty))
    if not math.isfinite(served_incident_time_penalty):
        raise ValueError("served_incident_time_penalty must be finite")

    sorted_stops = _normalize_pit_stops(pit_stops, total_laps)
    planned_profile = _build_lap_profile(starting_compound, sorted_stops, total_laps)

    actual_stints = driver_actual_stints or []
    actual_stops = [
        {"lap": int(stop["lap"]), "compound": str(stop.get("compound", "")).upper()}
        for stop in (driver_actual_pit_stops or [])
        if stop.get("lap") is not None
    ]
    if not actual_stops and actual_stints:
        ordered_actual_stints = sorted(actual_stints, key=lambda stint: int(stint.get("start_lap", 1)))
        actual_stops = [
            {"lap": int(stint["end_lap"]), "compound": str(next_stint["compound"]).upper()}
            for stint, next_stint in zip(ordered_actual_stints, ordered_actual_stints[1:])
            if stint.get("end_lap") is not None and next_stint.get("compound")
        ]
    actual_stops = _normalize_pit_stops(actual_stops, total_laps)

    if actual_stints:
        actual_profile = _build_stint_profile(actual_stints, starting_compound, total_laps)
    elif actual_stops:
        actual_profile = _build_lap_profile(starting_compound, actual_stops, total_laps)
    else:
        actual_profile = planned_profile
        actual_stops = [] if driver_lap_baseline is not None else sorted_stops

    if driver_lap_baseline is not None:
        normalized_surfaces = [
            str(state).upper() if str(state).upper() in {"DRY", "DAMP", "WET"}
            else ("WET" if is_wet_track else "DRY")
            for state in normalized_surface_state
        ]
        field_actual_times = {
            str(entry.get("driver_number")): float(
                entry.get("actual_time", entry.get("total_time", entry.get("total_time_s")))
            )
            for entry in competitor_field or []
            if entry.get("driver_number") is not None
            and entry.get("actual_time", entry.get("total_time", entry.get("total_time_s"))) is not None
            and not entry.get("is_dnf")
        }
        resolved_field_cum_times = field_cum_times_by_lap or build_field_cum_times_by_lap(
            field_lap_baselines,
            total_laps,
            field_actual_times,
            driver_laps_completed={
                str(entry["driver_number"]): int(entry["laps_completed"])
                for entry in competitor_field or []
                if entry.get("driver_number") is not None
                and entry.get("laps_completed") is not None
            },
        )
        return _simulate_residual_counterfactual(
            grand_prix=grand_prix,
            benchmark_time=driver_actual_time_s,
            track_km=track_km,
            total_laps=total_laps,
            base_pit_loss=base_pit_loss,
            track_temp_c=track_temp_c,
            flags=flags,
            planned_profile=planned_profile,
            actual_stops=actual_stops,
            planned_stops=sorted_stops,
            baseline=driver_lap_baseline,
            surfaces=normalized_surfaces,
            track_status_by_lap=normalized_track_status,
            field_cum_times_by_lap=resolved_field_cum_times,
            rival_traffic_data=rival_traffic_data,
            calibrated_physics=calibrated_physics,
            overtaking_profile=overtaking_profile,
            served_incident_time_penalty=served_incident_time_penalty,
        )

    actual_stop_count = max(0, int(driver_actual_stops))
    actual_stop_count = len(actual_stops) if actual_stops else actual_stop_count
    actual_pit_loss = _pit_loss_total(
        actual_stops, flags, base_pit_loss, actual_stop_count, normalized_track_status
    )
    planned_pit_loss = _pit_loss_total(
        sorted_stops, flags, base_pit_loss, len(sorted_stops), normalized_track_status
    )
    pit_loss_components = _pit_loss_components(planned_pit_loss, len(sorted_stops))
    soft_degradation_scale = float(circuit.get("soft_deg_scale", 1.0))
    actual_stop_laps = {int(stop["lap"]) for stop in actual_stops}
    actual_lap_effects = [
        _lap_effect_seconds(
            compound, tyre_age, lap_number, track_km, track_temp_c, is_wet_track,
            soft_degradation_scale=soft_degradation_scale,
            cliff_lap=int(tyre_windows[compound]["cliff_lap"]),
            surface=normalized_surface_state[lap_number - 1],
        )[0]
        + (
            _out_lap_warmup_penalty(compound, track_temp_c)
            if lap_number > 1
            and lap_number - 1 in actual_stop_laps
            and normalized_track_status[lap_number - 1] == "GREEN"
            else 0.0
        )
        for lap_number, (compound, tyre_age) in enumerate(actual_profile, start=1)
    ]
    actual_effects = sum(actual_lap_effects)
    driver_calibrated_base_lap = (driver_actual_time_s - actual_pit_loss - actual_effects) / total_laps

    pit_loss_delta = planned_pit_loss - actual_pit_loss
    net_pit_delta = pit_loss_delta

    extra_stop_count = max(0, len(sorted_stops) - len(actual_stops))
    minimum_green_extra_pit_loss = 0.0
    minimum_green_extra_total_delta = 0.0
    if extra_stop_count > 0:
        green_extra_stops = 0
        for stop in sorted_stops:
            lap_number = int(stop.get("lap", 0))
            if lap_number <= 0:
                continue
            status_at_stop = normalized_track_status[lap_number - 1]
            is_flagged_stop = any(
                window["start_lap"] <= lap_number <= window["end_lap"]
                for window in flags
                if window["type"] in {"SC", "SAFETY CAR", "SAFETY_CAR", "VSC", "VIRTUAL SAFETY"}
            ) or status_at_stop in {"SC", "VSC", "RED_FLAG"}
            if is_flagged_stop:
                continue
            green_extra_stops += 1
            if green_extra_stops >= extra_stop_count:
                break

        if green_extra_stops > 0:
            minimum_green_extra_pit_loss = green_extra_stops * max(20.0, min(base_pit_loss, 28.0))
            minimum_green_extra_total_delta = max(7.5, 0.35 * minimum_green_extra_pit_loss)

    canonical_grand_prix = canonical_grand_prix or grand_prix
    overtaking_profile = CIRCUIT_OVERTAKING_PROFILES.get(
        canonical_grand_prix,
        DEFAULT_OVERTAKING_PROFILE,
    )
    pass_threshold = float(overtaking_profile["p_pass"])
    rivals = []
    for rival in competitor_field or []:
        if int(rival.get("driver_number", -1)) == int(rival.get("target_driver_number", -2)):
            continue
        status = str(rival.get("status") or "Finished").lower()
        if rival.get("is_dnf") or status in {"dnf", "retired", "disqualified", "withdrawn"}:
            continue
        rival_time_value = rival.get("actual_time", rival.get("total_time", rival.get("total_time_s")))
        if rival_time_value is None:
            continue
        try:
            rival_time = float(rival_time_value)
            rival_laps = int(rival.get("laps_completed") or (total_laps - 1 if status == "lapped" else total_laps))
        except (TypeError, ValueError):
            continue
        if rival_time <= 0 or rival_laps <= 0:
            continue
        rivals.append({
            "driver_number": int(rival.get("driver_number", -1)),
            "code": str(rival.get("code") or ""),
            "lap_pace": rival_time / rival_laps,
            "laps": rival_laps,
        })

    planned_effects = 0.0
    time_lost_in_traffic = 0.0
    overtakes_completed = 0
    overtakes_blocked = 0
    laps_in_traffic = 0
    pit_rejoin_traffic_cars = 0
    tyre_cliff_laps_hit = 0
    lap_breakdown: list[dict[str, Any]] = []
    pit_loss_applied: list[dict[str, Any]] = []
    severe_wet_slick_mismatch_laps: list[int] = []
    elapsed_time = 0.0
    wear_multiplier = 1.0
    stops_by_lap = {int(stop["lap"]): stop for stop in sorted_stops}
    overtaken_rivals: set[int] = set()
    normalized_rival_traffic: dict[str, dict[str, Any]] = {}
    for code, rival in (rival_traffic_data or {}).items():
        rival_lap_times = list(rival.get("rival_lap_time") or [])
        rival_cumulative = list(rival.get("rival_cum_time") or [])
        if len(rival_lap_times) < total_laps or len(rival_cumulative) < total_laps:
            continue
        try:
            active_laps = min(max(int(rival.get("active_laps", total_laps)), 0), total_laps)
        except (TypeError, ValueError):
            active_laps = total_laps
        raw_pitting = list(rival.get("is_pitting") or [])
        normalized_rival_traffic[str(code)] = {
            "driver_number": rival.get("driver_number"),
            "lap_times": [float(value) for value in rival_lap_times[:total_laps]],
            "cumulative": [float(value) for value in rival_cumulative[:total_laps]],
            "is_pitting": [bool(value) for value in (raw_pitting[:total_laps] + [False] * total_laps)[:total_laps]],
            "active_laps": active_laps,
        }
    for lap_number, (compound, tyre_age) in enumerate(planned_profile, start=1):
        if tyre_age == 1:
            wear_multiplier = 1.0
        clean_effect, cliff_hit = _lap_effect_seconds(
            compound,
            tyre_age,
            lap_number,
            track_km,
            track_temp_c,
            is_wet_track,
            wear_multiplier,
            soft_degradation_scale,
            cliff_lap=int(tyre_windows[compound]["cliff_lap"]),
            surface=normalized_surface_state[lap_number - 1],
        )
        if cliff_hit:
            tyre_cliff_laps_hit += 1
        clean_lap_time = driver_calibrated_base_lap + clean_effect
        track_status = normalized_track_status[lap_number - 1]
        simulated_out_lap = lap_number > 1 and lap_number - 1 in stops_by_lap
        if simulated_out_lap and track_status == "GREEN":
            warmup_penalty = _out_lap_warmup_penalty(compound, track_temp_c)
            clean_lap_time += warmup_penalty
            clean_effect += warmup_penalty

        historical_compound = actual_profile[lap_number - 1][0] if lap_number <= len(actual_profile) else "MEDIUM"
        planned_is_rain = compound in {"INTERMEDIATE", "WET"}
        historical_is_rain = historical_compound in {"INTERMEDIATE", "WET"}
        planned_is_dry = compound in {"SOFT", "MEDIUM", "HARD"}
        historical_is_dry = historical_compound in {"SOFT", "MEDIUM", "HARD"}
        condition_mismatch_loss = 0.0
        if planned_is_dry and historical_is_rain:
            condition_mismatch_loss = 20.0 if compound in {"SOFT", "MEDIUM"} else 15.0
        elif planned_is_rain and historical_is_dry:
            condition_mismatch_loss = 8.0 if compound == "INTERMEDIATE" else 12.0
        elif compound == "WET" and historical_compound == "INTERMEDIATE":
            condition_mismatch_loss = 4.0
        elif compound == "INTERMEDIATE" and historical_compound == "WET":
            condition_mismatch_loss = 3.0
        surface = normalized_surface_state[lap_number - 1]
        if compound in {"SOFT", "MEDIUM", "HARD"}:
            if surface == "WET":
                condition_mismatch_loss = max(condition_mismatch_loss, 22.0)
            elif surface == "DAMP":
                condition_mismatch_loss = max(condition_mismatch_loss, 6.5)
        elif surface == "DRY":
            if compound == "INTERMEDIATE":
                condition_mismatch_loss = max(condition_mismatch_loss, 4.0)
            elif compound == "WET":
                condition_mismatch_loss = max(condition_mismatch_loss, 7.5)
        elif surface == "DAMP" and compound == "WET":
            condition_mismatch_loss = max(condition_mismatch_loss, 2.5)
        if surface == "WET" and compound in {"SOFT", "MEDIUM", "HARD"}:
            severe_wet_slick_mismatch_laps.append(lap_number)
        if condition_mismatch_loss:
            clean_lap_time += condition_mismatch_loss
            clean_effect += condition_mismatch_loss

        effective_lap_time = clean_lap_time
        traffic_loss = 0.0
        traffic_blocked = False
        blocked_by: str | None = None
        traffic_gap_start: float | None = None
        drs_eligible = False
        if track_status == "GREEN" and lap_number > 1 and normalized_rival_traffic:
            rival_positions = [
                (rival["cumulative"][lap_number - 2], code, rival)
                for code, rival in normalized_rival_traffic.items()
                if lap_number - 1 < rival["active_laps"]
                and not rival["is_pitting"][lap_number - 1]
                and rival["cumulative"][lap_number - 2] < elapsed_time
            ]
            closest = max(rival_positions, key=lambda item: item[0], default=None)
            if closest is not None:
                rival_start_time, rival_code, rival = closest
                traffic_gap_start = elapsed_time - rival_start_time
                following = traffic_gap_start <= 1.5
                if following:
                    laps_in_traffic += 1
                    traffic_loss = float(overtaking_profile["dirty_air_loss"])
                    effective_lap_time += traffic_loss
                    time_lost_in_traffic += traffic_loss
                    wear_multiplier = 1.2
                    raw_finish_time = elapsed_time + effective_lap_time
                    rival_finish_time = rival["cumulative"][lap_number - 1]
                    if raw_finish_time <= rival_finish_time:
                        rival_ahead_times = [
                            other["cumulative"][lap_number - 2]
                            for other_code, other in normalized_rival_traffic.items()
                            if other_code != rival_code
                            and lap_number - 1 < other["active_laps"]
                            and not other["is_pitting"][lap_number - 1]
                            and other["cumulative"][lap_number - 2] < rival_start_time
                        ]
                        rival_gap_to_car_ahead = (
                            rival_start_time - max(rival_ahead_times)
                            if rival_ahead_times
                            else float("inf")
                        )
                        drs_eligible = (
                            traffic_gap_start <= 1.0
                            and lap_number > 2
                            and surface == "DRY"
                            and rival_gap_to_car_ahead > 1.0
                        )
                        pass_threshold = float(overtaking_profile["p_pass"]) - (
                            float(overtaking_profile["drs_bonus"]) if drs_eligible else 0.0
                        )
                        pace_advantage = rival["lap_times"][lap_number - 1] - effective_lap_time
                        if pace_advantage >= pass_threshold:
                            overtakes_completed += 1
                            effective_lap_time = (
                                max(raw_finish_time, rival_finish_time - 0.15)
                                + 0.35
                                - elapsed_time
                            )
                        else:
                            overtakes_blocked += 1
                            traffic_blocked = True
                            blocked_by = rival_code
                            effective_lap_time = rival_finish_time + 0.45 - elapsed_time
            if simulated_out_lap:
                pit_rejoin_traffic_cars += sum(
                    1
                    for rival in normalized_rival_traffic.values()
                    if lap_number - 1 < rival["active_laps"]
                    and not rival["is_pitting"][lap_number - 1]
                    and abs(elapsed_time - rival["cumulative"][lap_number - 2]) <= 2.0
                )
        elif (
            sorted_stops
            and rivals
            and lap_number > sorted_stops[0]["lap"]
            and track_status == "GREEN"
        ):
            candidate_rivals = []
            for rival in rivals:
                rival_elapsed = rival["lap_pace"] * min(lap_number - 1, rival["laps"])
                gap_behind = elapsed_time - rival_elapsed
                projected_gap = gap_behind + clean_lap_time - rival["lap_pace"]
                is_in_passing_window = 0.0 < gap_behind <= 1.2
                clean_pace_crosses_rival = gap_behind > 0.0 and projected_gap <= 0.0
                if is_in_passing_window or clean_pace_crosses_rival:
                    candidate_rivals.append((gap_behind, rival))
            if candidate_rivals:
                _, rival = min(candidate_rivals, key=lambda item: item[0])
                if clean_lap_time < rival["lap_pace"] - pass_threshold:
                    if rival["driver_number"] not in overtaken_rivals:
                        overtakes_completed += 1
                        overtaken_rivals.add(rival["driver_number"])
                else:
                    effective_lap_time = max(clean_lap_time, rival["lap_pace"] + 0.4)
                    traffic_loss = effective_lap_time - clean_lap_time
                    time_lost_in_traffic += traffic_loss
                    wear_multiplier = 1.2
                    laps_in_traffic += 1
                    overtakes_blocked += 1
                    traffic_blocked = True
                    blocked_by = rival["code"]
        elif track_status != "GREEN":
            wear_multiplier = 1.0

        if simulated_out_lap and track_status == "GREEN" and not normalized_rival_traffic:
            pit_rejoin_traffic_cars += sum(
                1
                for rival in rivals
                if abs(elapsed_time - rival["lap_pace"] * min(lap_number - 1, rival["laps"])) <= 2.0
            )

        strategy_pace_delta = (
            effective_lap_time
            - driver_calibrated_base_lap
            - actual_lap_effects[lap_number - 1]
        )
        if track_status == "VSC":
            strategy_pace_delta *= 0.62
            effective_lap_time = (
                driver_calibrated_base_lap
                + actual_lap_effects[lap_number - 1]
                + strategy_pace_delta
            )
        planned_effects += actual_lap_effects[lap_number - 1] + strategy_pace_delta
        elapsed_time += effective_lap_time
        pit_loss = 0.0
        if lap_number in stops_by_lap:
            pit_loss = _pit_loss_for_lap(
                lap_number, flags, base_pit_loss, normalized_track_status
            )
            elapsed_time += pit_loss
            pit_loss_applied.append({
                "lap": lap_number,
                "track_status": normalized_track_status[lap_number - 1],
                "green_flag_pit_loss_seconds": round(base_pit_loss, 4),
                "pit_loss_seconds": round(pit_loss, 4),
            })
        lap_breakdown.append({
            "lap": lap_number,
            "compound": compound,
            "tyre_age": tyre_age,
            "clean_lap_time_seconds": round(clean_lap_time, 3),
            "simulated_lap_time_seconds": round(effective_lap_time, 3),
            "traffic_loss_seconds": round(traffic_loss, 3),
            "dirty_air_loss_seconds": round(traffic_loss, 3),
            "traffic_blocked": traffic_blocked,
            "blocked_by": blocked_by,
            "drs_eligible": drs_eligible,
            "gap_start_seconds": round(traffic_gap_start, 4) if traffic_gap_start is not None else None,
            "pit_loss_seconds": round(pit_loss, 3),
            "track_status": normalized_track_status[lap_number - 1],
            "tyre_cliff_hit": cliff_hit,
        })

    pace_delta = planned_effects - actual_effects
    if minimum_green_extra_pit_loss > 0:
        net_pit_delta = max(net_pit_delta, minimum_green_extra_pit_loss)
        net_pit_delta = max(
            net_pit_delta,
            minimum_green_extra_total_delta - pace_delta + served_incident_time_penalty,
        )
    total_sim_time = driver_actual_time_s + pace_delta + net_pit_delta - served_incident_time_penalty
    total_net_delta = total_sim_time - driver_actual_time_s
    average_benchmark_lap = driver_actual_time_s / max(total_laps, 1)
    nominal_dry_lap = track_km * 16.0
    safety_car_laps = sum(
        max(0, window["end_lap"] - window["start_lap"] + 1)
        for window in flags
        if window["type"] in {"SC", "SAFETY CAR", "SAFETY_CAR"} or "SAFETY" in window["type"]
    )
    wet_or_sc_dominated = bool(is_wet_track) or average_benchmark_lap > nominal_dry_lap * 1.15 or safety_car_laps >= total_laps * 0.2
    planned_compounds = {compound for compound, _ in planned_profile}
    slicks_without_rain_tyres = bool(planned_compounds & {"SOFT", "MEDIUM", "HARD"}) and not bool(
        planned_compounds & {"INTERMEDIATE", "WET"}
    )
    wet_slick_gain_limit = 0.8 * total_laps
    if wet_or_sc_dominated and slicks_without_rain_tyres:
        total_net_delta = max(total_net_delta, -wet_slick_gain_limit)
    if total_laps <= 120 and not verified_long_repair_stop:
        total_net_delta = max(-45.0, min(total_net_delta, 45.0))
    environmental_adjustment = total_net_delta - (total_sim_time - driver_actual_time_s)
    pace_delta += environmental_adjustment
    total_sim_time = driver_actual_time_s + total_net_delta
    delta_seconds = round(total_net_delta, 1)

    return {
        "simulated_time_seconds": round(total_sim_time, 3),
        "total_time_seconds": round(total_sim_time, 3),
        "driver_actual_time_seconds": round(driver_actual_time_s, 1),
        "actual_total_time_seconds": round(driver_actual_time_s, 1),
        "benchmark_actual_time_seconds": round(driver_actual_time_s, 3),
        "served_incident_time_penalty": round(served_incident_time_penalty, 3),
        "total_net_delta": delta_seconds,
        "delta_seconds": delta_seconds,
        "time_delta_seconds": delta_seconds,
        "pace_delta": round(pace_delta, 1),
        "net_pit_delta": round(net_pit_delta, 1),
        "total_delta": delta_seconds,
        "baseline_total_pit_loss": round(actual_pit_loss, 1),
        "simulated_total_pit_loss": round(planned_pit_loss, 1),
        "is_faster": delta_seconds < 0,
        "total_stops": len(sorted_stops),
        "total_pit_loss": round(planned_pit_loss, 1),
        "additional_pit_loss_seconds": round(planned_pit_loss - actual_pit_loss, 1),
        **pit_loss_components,
        "base_lap_time_seconds": round(driver_calibrated_base_lap, 3),
        "circuit": grand_prix,
        "lap_length_km": track_km,
        "total_laps": total_laps,
        "total_distance_km": round(total_laps * track_km, 3),
        "soft_degradation_scale": soft_degradation_scale,
        "time_lost_in_traffic": round(time_lost_in_traffic, 3),
        "dirty_air_loss_seconds": round(time_lost_in_traffic, 3),
        "laps_in_traffic": laps_in_traffic,
        "overtakes_completed": overtakes_completed,
        "overtakes_blocked": overtakes_blocked,
        "pit_rejoin_traffic_cars": pit_rejoin_traffic_cars,
        "tyre_cliff_laps_hit": tyre_cliff_laps_hit,
        "overtake_threshold_seconds": pass_threshold,
        "is_wet_track": bool(is_wet_track),
        "surface_state": normalized_surface_state,
        "track_status_by_lap": normalized_track_status,
        "pit_loss_applied": pit_loss_applied,
        "severe_wet_slick_mismatch_laps": severe_wet_slick_mismatch_laps,
        "wet_or_sc_dominated": wet_or_sc_dominated,
        "average_benchmark_lap_seconds": round(average_benchmark_lap, 3),
        "nominal_dry_lap_seconds": round(nominal_dry_lap, 3),
        "environmental_delta_adjustment_seconds": round(environmental_adjustment, 3),
        "track_temp_c": track_temp_c,
        "lap_breakdown": lap_breakdown,
    }


def run_monte_carlo_simulation(
    simulation_kwargs: Dict[str, Any],
    *,
    benchmark_classification: List[Dict[str, Any]] | None = None,
    driver_number: int | None = None,
    actual_position: int | None = None,
    seed: int | None = None,
    deterministic: bool = True,
    deterministic_result: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run 250 bounded uncertainty rollouts around the calibrated strategy baseline."""
    baseline = deterministic_result if deterministic_result is not None else simulate_race_strategy(**simulation_kwargs)
    rollout_count = 250
    total_laps = int(baseline.get("total_laps") or simulation_kwargs.get("total_laps_override") or len(baseline.get("lap_breakdown") or []))
    lap_rows = list(baseline.get("lap_breakdown") or [])
    deterministic_delta = float(baseline.get("total_net_delta", baseline.get("delta_seconds", 0.0)))

    planned_stops = [
        {"lap": int(stop["lap"]), "compound": str(stop.get("compound", "")).upper()}
        for stop in simulation_kwargs.get("pit_stops") or []
        if stop.get("lap") is not None
    ]
    actual_stops = [
        {"lap": int(stop["lap"]), "compound": str(stop.get("compound", "")).upper()}
        for stop in simulation_kwargs.get("driver_actual_pit_stops") or []
        if stop.get("lap") is not None
    ]
    if not actual_stops:
        actual_stints = sorted(simulation_kwargs.get("driver_actual_stints") or [], key=lambda stint: int(stint.get("start_lap", 1)))
        actual_stops = [
            {"lap": int(stint["end_lap"]), "compound": str(next_stint["compound"]).upper()}
            for stint, next_stint in zip(actual_stints, actual_stints[1:])
            if stint.get("end_lap") is not None and next_stint.get("compound")
        ]
    same_stops = sorted((s["lap"], s["compound"]) for s in planned_stops) == sorted((s["lap"], s["compound"]) for s in actual_stops)

    starting_compound = str(simulation_kwargs.get("starting_compound", "MEDIUM")).upper()
    actual_profile = _build_stint_profile(simulation_kwargs.get("driver_actual_stints") or [], starting_compound, total_laps) if simulation_kwargs.get("driver_actual_stints") else _build_lap_profile(starting_compound, actual_stops, total_laps)
    planned_profile = _build_lap_profile(starting_compound, planned_stops, total_laps)
    same_compounds = len(actual_profile) == total_laps and all(planned_profile[i][0] == actual_profile[i][0] for i in range(total_laps))
    exact_strategy = bool(baseline.get("exact_strategy_match", baseline.get("exact_strategy", False)) or (abs(deterministic_delta) < 0.05 and same_stops and same_compounds))

    cumulative = np.asarray([float(row.get("cum_delta", deterministic_delta)) for row in lap_rows[:total_laps]], dtype=float)
    if cumulative.size < total_laps:
        cumulative = np.pad(cumulative, (0, total_laps - cumulative.size), constant_values=deterministic_delta)
    cumulative += np.linspace(0.0, deterministic_delta - cumulative[-1], total_laps)

    wear_sensitivity = np.zeros(total_laps, dtype=float)
    modified_laps = np.zeros(total_laps, dtype=bool)
    pace_advantage = np.zeros(total_laps, dtype=float)
    pass_threshold = np.zeros(total_laps, dtype=float)
    pass_delta = np.zeros(total_laps, dtype=float)
    pass_succeeded = np.zeros(total_laps, dtype=bool)
    overtake_laps = np.zeros(total_laps, dtype=bool)
    for index, row in enumerate(lap_rows[:total_laps]):
        wear_sensitivity[index] = float(row.get("wear_sensitivity_seconds", 0.0) or 0.0)
        modified_laps[index] = bool(row.get("strategy_modified", abs(wear_sensitivity[index]) > 1e-8))
        advantage = row.get("pace_advantage_seconds")
        threshold = row.get("p_pass_effective")
        if advantage is not None and threshold is not None:
            pace_advantage[index] = float(advantage)
            pass_threshold[index] = float(threshold)
            pass_delta[index] = float(row.get("overtake_pass_delta_seconds", 0.0) or 0.0)
            pass_succeeded[index] = bool(row.get("overtake_succeeded"))
            overtake_laps[index] = True

    rng = np.random.default_rng(seed)
    if exact_strategy:
        lap_noise = np.zeros((rollout_count, total_laps), dtype=float)
    else:
        wear_multipliers = np.clip(rng.normal(1.0, 0.10, size=rollout_count), 0.75, 1.35)
        lap_noise = ((wear_multipliers[:, None] - 1.0) * wear_sensitivity[None, :] + rng.normal(0.0, 0.02, size=(rollout_count, total_laps))) * modified_laps[None, :]

    pit_noise = np.zeros((rollout_count, total_laps), dtype=float)
    if not exact_strategy:
        planned_counts: dict[tuple[int, str], int] = {}
        actual_counts: dict[tuple[int, str], int] = {}
        for stop in planned_stops:
            key = (stop["lap"], stop["compound"])
            planned_counts[key] = planned_counts.get(key, 0) + 1
        for stop in actual_stops:
            key = (stop["lap"], stop["compound"])
            actual_counts[key] = actual_counts.get(key, 0) + 1
        keys = planned_counts.keys() | actual_counts.keys()
        for lap, compound in keys:
            differences = planned_counts.get((lap, compound), 0) - actual_counts.get((lap, compound), 0)
            if differences == 0 or not 1 <= lap <= total_laps:
                continue
            offsets = rng.normal(0.0, 0.40, size=rollout_count)
            slow = rng.random(rollout_count) < 0.03
            offsets += slow * rng.uniform(2.0, 4.5, size=rollout_count)
            pit_noise[:, lap - 1] += np.sign(differences) * offsets

    overtake_noise = np.zeros((rollout_count, total_laps), dtype=float)
    active_overtake = overtake_laps & modified_laps
    if not exact_strategy and np.any(active_overtake):
        effective_probability = 1.0 / (1.0 + np.exp(-4.0 * np.clip(pace_advantage[active_overtake] - pass_threshold[active_overtake], -50.0, 50.0)))
        sampled = rng.random((rollout_count, int(active_overtake.sum()))) < effective_probability
        baseline_passes = pass_succeeded[active_overtake]
        pass_deltas = pass_delta[active_overtake]
        overtake_noise[:, active_overtake] = np.where(sampled == baseline_passes, 0.0, np.where(sampled, pass_deltas, -pass_deltas))

    rollout_lap_series = cumulative[None, :] + np.cumsum(lap_noise + pit_noise + overtake_noise, axis=1)
    finish_deltas = rollout_lap_series[:, -1]

    if exact_strategy:
        finish_deltas = np.zeros(rollout_count, dtype=float)
        rollout_lap_series = np.zeros((rollout_count, total_laps), dtype=float)
        delta_median = delta_p10 = delta_p90 = 0.0
        lap_quantiles = np.zeros((3, total_laps), dtype=float)
    else:
        delta_p10, delta_median, delta_p90 = np.percentile(finish_deltas, [10, 50, 90])
        delta_p10 = round(float(delta_p10), 4)
        delta_median = round(float(delta_median), 4)
        delta_p90 = round(float(delta_p90), 4)
        lap_quantiles = np.percentile(rollout_lap_series, [10, 50, 90], axis=0)

    classification = benchmark_classification or []
    if actual_position is None:
        target_entry = next((entry for entry in classification if driver_number is not None and str(entry.get("driver_number")) == str(driver_number)), None)
        actual_position = int((target_entry or {}).get("actual_pos", (target_entry or {}).get("position", 1)))

    if exact_strategy:
        position_distribution = {f"P{max(1, int(actual_position))}": 1.0}
        positions = np.full(rollout_count, max(1, int(actual_position)), dtype=int)
        prob_faster = 0.0
        prob_gain = 0.0
    else:
        competitor_times: list[float] = []
        competitor_positions: list[int] = []
        benchmark_time = float(baseline.get("benchmark_actual_time_seconds", baseline.get("driver_actual_time_seconds", 0.0)))
        for entry in classification:
            if driver_number is not None and str(entry.get("driver_number")) == str(driver_number):
                continue
            if entry.get("is_dnf"):
                continue
            raw_time = entry.get("actual_time", entry.get("total_time", entry.get("total_time_s")))
            if raw_time is None:
                continue
            competitor_times.append(float(raw_time))
            competitor_positions.append(int(entry.get("actual_pos", entry.get("position", 0))))
        if competitor_times:
            target_times = benchmark_time + finish_deltas
            other_times = np.asarray(competitor_times, dtype=float)
            other_positions = np.asarray(competitor_positions, dtype=int)
            positions = 1 + np.sum((other_times[None, :] < target_times[:, None]) | ((other_times[None, :] == target_times[:, None]) & (other_positions[None, :] < actual_position)), axis=1)
        else:
            positions = np.full(rollout_count, max(1, int(actual_position)), dtype=int)
        unique, counts = np.unique(positions, return_counts=True)
        position_distribution = {f"P{int(position)}": float(count) / rollout_count for position, count in zip(unique, counts)}
        prob_faster = round(float(np.mean(finish_deltas < 0.0) * 100.0), 2)
        prob_gain = round(float(np.mean(positions < actual_position) * 100.0), 2)

    lap_series = []
    track_statuses = list(baseline.get("track_status_by_lap") or [])
    surfaces = list(baseline.get("surface_state") or simulation_kwargs.get("surface_state") or [])
    for index in range(total_laps):
        row = lap_rows[index] if index < len(lap_rows) else {}
        lap_series.append({
            "lap": index + 1,
            "median_cum_delta": round(float(lap_quantiles[1, index]), 4),
            "p10_cum_delta": round(float(lap_quantiles[0, index]), 4),
            "p90_cum_delta": round(float(lap_quantiles[2, index]), 4),
            "traffic_blocked": bool(row.get("traffic_blocked", False)),
            "track_status": str(row.get("track_status") or (track_statuses[index] if index < len(track_statuses) else "GREEN")).upper(),
            "surface_status": str(surfaces[index]).upper() if index < len(surfaces) else "DRY",
            "cliff_active": bool(row.get("tyre_cliff_hit", False)),
        })

    return {
        "delta_median": 0.0 if exact_strategy else delta_median,
        "delta_p10": 0.0 if exact_strategy else delta_p10,
        "delta_p90": 0.0 if exact_strategy else delta_p90,
        "confidence_band": 0.0 if exact_strategy else round(float((delta_p90 - delta_p10) / 2.0), 4),
        "prob_faster": prob_faster,
        "prob_gain_position": prob_gain,
        "position_distribution": position_distribution,
        "lap_series": lap_series,
        "monte_carlo_runs": rollout_count,
        "deterministic": deterministic,
        "deterministic_run": baseline,
        "exact_strategy": exact_strategy,
        "is_exact_benchmark": exact_strategy,
    }


def main() -> None:
    actual_stints = [
        {"start_lap": 1, "end_lap": 21, "compound": "MEDIUM"},
        {"start_lap": 22, "end_lap": 56, "compound": "HARD"},
    ]
    result = simulate_race_strategy(
        grand_prix="Bahrain Grand Prix",
        driver_actual_time_s=5544.4,
        starting_compound="MEDIUM",
        pit_stops=[{"lap": 21, "compound": "HARD"}],
        driver_actual_stops=1,
        driver_actual_stints=actual_stints,
        driver_actual_pit_stops=[{"lap": 21, "compound": "HARD"}],
    )
    print(result)


if __name__ == "__main__":
    main()
