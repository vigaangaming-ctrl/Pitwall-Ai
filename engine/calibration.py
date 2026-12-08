from __future__ import annotations

import copy
import math
import re
from statistics import median
from typing import Any

import numpy as np
import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
ALL_COMPOUNDS = (*DRY_COMPOUNDS, "INTERMEDIATE", "WET")
DEFAULT_DELTA = {"SOFT": -0.4, "MEDIUM": 0.0, "HARD": 0.55}
DEFAULT_DEG_PER_KM = {"SOFT": 0.022, "MEDIUM": 0.015, "HARD": 0.009}
DEFAULT_K2 = 0.02
FUEL_SENSITIVITY_SECONDS_PER_LAP = 0.033
MAX_COMPOUND_OFFSET_SECONDS = 2.5
_CALIBRATION_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _compound(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized = re.sub(r"[^A-Z]", "", str(value).strip().upper())
    aliases = {
        "S": "SOFT",
        "SOFT": "SOFT",
        "M": "MEDIUM",
        "MED": "MEDIUM",
        "MEDIUM": "MEDIUM",
        "H": "HARD",
        "HARD": "HARD",
        "I": "INTERMEDIATE",
        "INTER": "INTERMEDIATE",
        "INTERMEDIATE": "INTERMEDIATE",
        "W": "WET",
        "WET": "WET",
    }
    return aliases.get(normalized)


def _lap_seconds(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float, np.number)):
        seconds = float(value)
    else:
        seconds_value = pd.to_timedelta(value, errors="coerce")
        if pd.isna(seconds_value):
            return None
        seconds = float(seconds_value.total_seconds())
    return seconds if math.isfinite(seconds) and 45.0 <= seconds <= 180.0 else None


def _status_is_green(value: Any) -> bool:
    if value is None or pd.isna(value):
        return True
    return str(value).strip().upper() in {"1", "GREEN"}


def _pit_marker(value: Any) -> bool:
    return value is not None and not pd.isna(value)


def _priors(circuit_meta: dict[str, Any]) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    try:
        lap_length_km = float(circuit_meta.get("lap_length_km") or circuit_meta.get("km") or 5.4)
    except (TypeError, ValueError):
        lap_length_km = 5.4
    if not math.isfinite(lap_length_km) or lap_length_km <= 0:
        lap_length_km = 5.4
    try:
        wear_multiplier = float(circuit_meta.get("wear_multiplier", 1.0))
    except (TypeError, ValueError):
        wear_multiplier = 1.0
    if not math.isfinite(wear_multiplier):
        wear_multiplier = 1.0
    wear_multiplier = min(1.3, max(0.75, wear_multiplier))
    deltas = {compound: DEFAULT_DELTA.get(compound, 4.0 if compound == "INTERMEDIATE" else 9.0) for compound in ALL_COMPOUNDS}
    k1 = {
        compound: DEFAULT_DEG_PER_KM[compound] * lap_length_km
        if compound in DEFAULT_DEG_PER_KM
        else (0.022 if compound == "INTERMEDIATE" else 0.027) * lap_length_km
        for compound in ALL_COMPOUNDS
    }
    k1 = {compound: slope * wear_multiplier for compound, slope in k1.items()}
    k2 = {compound: DEFAULT_K2 for compound in ALL_COMPOUNDS}
    return deltas, k1, k2


def _cache_key(session: Any, circuit_meta: dict[str, Any]) -> tuple[str, str] | None:
    year = circuit_meta.get("year")
    grand_prix = circuit_meta.get("grand_prix") or circuit_meta.get("event_name") or circuit_meta.get("circuit")
    event = getattr(session, "event", None)
    if not grand_prix and event is not None and hasattr(event, "get"):
        grand_prix = event.get("EventName")
    if year is None or grand_prix is None:
        return None
    return str(year), " ".join(str(grand_prix).casefold().split())


def _extract_clean_laps(session: Any, total_laps: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    laps = getattr(session, "laps", None)
    if laps is None or laps.empty or "DriverNumber" not in laps.columns or "LapNumber" not in laps.columns:
        return [], {compound: 0 for compound in DRY_COMPOUNDS}

    frame = laps.copy()
    frame["_driver"] = frame["DriverNumber"].astype(str)
    frame["_lap"] = pd.to_numeric(frame["LapNumber"], errors="coerce")
    if "LapTime" in frame.columns:
        frame["_seconds"] = frame["LapTime"].map(_lap_seconds)
    else:
        frame["_seconds"] = None
    if "Compound" in frame.columns:
        frame["_compound"] = frame["Compound"].map(_compound)
    else:
        frame["_compound"] = None
    frame = frame.dropna(subset=["_lap"])
    frame["_lap"] = frame["_lap"].astype(int)
    frame = frame[frame["_lap"].between(1, total_laps)]
    age_keys = ["_driver"]
    if "Stint" in frame.columns:
        age_keys.append("Stint")
    frame["_derived_age"] = frame.groupby(age_keys, dropna=False, sort=False).cumcount()

    candidates: list[dict[str, Any]] = []
    cumulative_by_driver: dict[str, dict[int, float]] = {}
    for driver, group in frame.groupby("_driver", sort=False):
        group = group.sort_values("_lap")
        elapsed = 0.0
        cumulative: dict[int, float] = {}
        for _, row in group.iterrows():
            seconds = row["_seconds"]
            if seconds is None or pd.isna(seconds):
                continue
            elapsed += float(seconds)
            cumulative[int(row["_lap"])] = elapsed
            if int(row["_lap"]) <= 1:
                continue
            if not _status_is_green(row.get("TrackStatus")):
                continue
            if _pit_marker(row.get("PitInTime")) or _pit_marker(row.get("PitOutTime")):
                continue
            compound = row.get("_compound")
            if compound not in ALL_COMPOUNDS:
                continue
            age_value = pd.to_numeric(row.get("TyreLife"), errors="coerce")
            stint_age = max(0.0, float(age_value) - 1.0) if pd.notna(age_value) else float(row["_derived_age"])
            candidates.append({
                "driver": str(driver),
                "lap": int(row["_lap"]),
                "lap_time": float(seconds),
                "compound": compound,
                "age": stint_age,
            })
        cumulative_by_driver[str(driver)] = cumulative

    if not candidates:
        return [], {compound: 0 for compound in DRY_COMPOUNDS}

    session_median = median(item["lap_time"] for item in candidates)
    filtered = [
        item for item in candidates
        if item["lap_time"] <= session_median * 1.07
    ]
    clean: list[dict[str, Any]] = []
    for item in filtered:
        own_elapsed = cumulative_by_driver.get(item["driver"], {}).get(item["lap"])
        if own_elapsed is None:
            continue
        ahead_elapsed = [
            driver_laps[item["lap"]]
            for driver, driver_laps in cumulative_by_driver.items()
            if driver != item["driver"]
            and item["lap"] in driver_laps
            and driver_laps[item["lap"]] < own_elapsed
        ]
        if ahead_elapsed and own_elapsed - max(ahead_elapsed) < 1.5:
            continue
        if item["compound"] in DRY_COMPOUNDS:
            clean.append(item)
    counts = {
        compound: sum(1 for item in clean if item["compound"] == compound)
        for compound in DRY_COMPOUNDS
    }
    return clean, counts


def _fit_joint_model(
    clean_laps: list[dict[str, Any]],
    compound_config: dict[str, dict[str, Any]],
    total_laps: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], float, float]:
    drivers = sorted({str(item["driver"]) for item in clean_laps})
    feature_names = [f"driver:{driver}" for driver in drivers]
    feature_names += ["evolution", "delta:SOFT", "delta:HARD"]
    feature_names += [f"k1:{compound}" for compound in DRY_COMPOUNDS]
    feature_names += [f"k2:{compound}" for compound in DRY_COMPOUNDS]
    driver_columns = {driver: index for index, driver in enumerate(drivers)}
    feature_index = {name: index for index, name in enumerate(feature_names)}
    matrix = np.zeros((len(clean_laps), len(feature_names)), dtype=float)
    response = np.zeros(len(clean_laps), dtype=float)
    for row_index, item in enumerate(clean_laps):
        compound = str(item["compound"])
        age = float(item["age"])
        lap = float(item["lap"])
        matrix[row_index, driver_columns[str(item["driver"])]] = 1.0
        matrix[row_index, feature_index["evolution"]] = -lap
        if compound != "MEDIUM":
            matrix[row_index, feature_index[f"delta:{compound}"]] = 1.0
        matrix[row_index, feature_index[f"k1:{compound}"]] = age
        compound_profile = compound_config.get(compound, {})
        try:
            cliff = float(compound_profile.get("max_useful_life", compound_profile.get("cliff_lap", age + 1)))
        except (TypeError, ValueError):
            cliff = age + 1
        matrix[row_index, feature_index[f"k2:{compound}"]] = max(0.0, age - cliff) ** 2
        response[row_index] = (
            float(item["lap_time"])
            - FUEL_SENSITIVITY_SECONDS_PER_LAP * (total_laps - lap)
        )

    scales = np.sqrt(np.mean(matrix * matrix, axis=0))
    scales[scales == 0] = 1.0
    scaled_matrix = matrix / scales
    try:
        from sklearn.linear_model import HuberRegressor

        model = HuberRegressor(
            epsilon=1.35,
            alpha=0.001,
            fit_intercept=False,
            max_iter=500,
            tol=1e-6,
        )
        model.fit(scaled_matrix, response)
        coefficients = model.coef_ / scales
    except (ImportError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        gram = scaled_matrix.T @ scaled_matrix
        regularizer = np.eye(gram.shape[0]) * 1e-4
        coefficients = np.linalg.lstsq(
            gram + regularizer,
            scaled_matrix.T @ response,
            rcond=None,
        )[0] / scales

    residuals = response - matrix @ coefficients
    median_abs_residual = float(np.median(np.abs(residuals))) if len(residuals) else float("inf")
    coefficient = {name: float(coefficients[index]) for name, index in feature_index.items()}
    deltas = {
        "SOFT": coefficient["delta:SOFT"],
        "MEDIUM": 0.0,
        "HARD": coefficient["delta:HARD"],
    }
    slopes = {compound: coefficient[f"k1:{compound}"] for compound in DRY_COMPOUNDS}
    cliffs = {compound: coefficient[f"k2:{compound}"] for compound in DRY_COMPOUNDS}
    beta_evo = coefficient["evolution"]
    return deltas, slopes, cliffs, beta_evo, median_abs_residual


def calibrate_session_physics(
    session: Any,
    circuit_meta: dict[str, Any],
    compound_config: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Fit bounded, session-specific tyre pace and wear parameters from clean race laps."""
    cache_key = _cache_key(session, circuit_meta)
    if cache_key is not None and cache_key in _CALIBRATION_CACHE:
        return copy.deepcopy(_CALIBRATION_CACHE[cache_key])

    prior_deltas, prior_k1, prior_k2 = _priors(circuit_meta)
    total_laps = int(
        circuit_meta.get("total_laps")
        or getattr(session, "total_laps", 0)
        or 0
    )
    if total_laps <= 0:
        laps = getattr(session, "laps", None)
        total_laps = int(pd.to_numeric(laps.get("LapNumber"), errors="coerce").max()) if laps is not None and not laps.empty else 0
    clean_laps, counts = _extract_clean_laps(session, total_laps)
    calibrated_deltas = dict(prior_deltas)
    calibrated_k1 = dict(prior_k1)
    calibrated_k2 = dict(prior_k2)
    beta_evo = 0.015
    median_abs_residual: float | None = None
    quality = "PRIOR_FALLBACK"

    if len(clean_laps) >= 20 and any(counts.values()):
        try:
            fitted_deltas, fitted_k1, fitted_k2, fitted_beta_evo, median_abs_residual = _fit_joint_model(
                clean_laps,
                compound_config,
                total_laps,
            )
            observed_dry_compounds = [
                compound for compound in DRY_COMPOUNDS if counts[compound] > 0
            ]
            if counts["MEDIUM"] == 0:
                if len(observed_dry_compounds) > 1:
                    total_samples = sum(counts[compound] for compound in observed_dry_compounds)
                    reference_offset = sum(
                        fitted_deltas[compound] * counts[compound]
                        for compound in observed_dry_compounds
                    ) / total_samples
                    for compound in observed_dry_compounds:
                        fitted_deltas[compound] -= reference_offset
                elif observed_dry_compounds:
                    compound = observed_dry_compounds[0]
                    fitted_deltas[compound] = prior_deltas[compound]
            for compound in DRY_COMPOUNDS:
                sample_count = counts[compound]
                if sample_count:
                    prior_weight = min(1.0, sample_count / 25.0)
                    calibrated_deltas[compound] = (
                        prior_weight * fitted_deltas[compound]
                        + (1.0 - prior_weight) * prior_deltas[compound]
                    )
                    calibrated_k1[compound] = (
                        prior_weight * fitted_k1[compound]
                        + (1.0 - prior_weight) * prior_k1[compound]
                    )
                    calibrated_k2[compound] = fitted_k2[compound]
            if "MEDIUM" in counts and counts["MEDIUM"] > 0:
                calibrated_deltas["MEDIUM"] = 0.0
            calibrated_deltas["SOFT"] = min(
                0.0,
                max(-MAX_COMPOUND_OFFSET_SECONDS, calibrated_deltas["SOFT"]),
            )
            calibrated_deltas["HARD"] = min(
                MAX_COMPOUND_OFFSET_SECONDS,
                max(0.0, calibrated_deltas["HARD"]),
            )
            calibrated_deltas["MEDIUM"] = 0.0
            for compound in DRY_COMPOUNDS:
                calibrated_k1[compound] = min(0.25, max(0.015, calibrated_k1[compound]))
                calibrated_k2[compound] = min(0.15, max(0.010, calibrated_k2[compound]))
            beta_evo = min(0.045, max(0.0, fitted_beta_evo))
            all_well_sampled = all(counts[compound] >= 25 for compound in DRY_COMPOUNDS)
            quality = (
                "HIGH"
                if all_well_sampled and median_abs_residual is not None and median_abs_residual <= 1.0
                else "MEDIUM"
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            quality = "PRIOR_FALLBACK"

    calibrated = {
        "compound_offsets": {
            **calibrated_deltas,
            "INTERMEDIATE": prior_deltas["INTERMEDIATE"],
            "WET": prior_deltas["WET"],
        },
        "k1": calibrated_k1,
        "k2": calibrated_k2,
        "beta_fuel": FUEL_SENSITIVITY_SECONDS_PER_LAP,
        "beta_evo": beta_evo,
        "clean_lap_counts": counts,
        "sample_count": len(clean_laps),
        "median_abs_residual_seconds": median_abs_residual,
        "quality": quality,
    }
    if cache_key is not None:
        _CALIBRATION_CACHE[cache_key] = copy.deepcopy(calibrated)
    return calibrated
