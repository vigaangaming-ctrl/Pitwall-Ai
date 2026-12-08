from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import fastf1
import pandas as pd
from sklearn.linear_model import LinearRegression

from engine.calibration import calibrate_session_physics
from engine.simulator import (
    CIRCUIT_ALIASES,
    CIRCUIT_DATABASE,
    COMPOUND_DEGRADATION_RANGES_PER_KM,
    build_field_cum_times_by_lap,
    build_rival_traffic_data,
)
from engine.tyre_config import get_compound_config

DEFAULT_COMPOUND_MODELS: dict[str, dict[str, float]] = {
    "SOFT": {"base_pace": 77.5, "deg_rate": 0.14, "deg_rate_per_km": 0.028},
    "MEDIUM": {"base_pace": 78.2, "deg_rate": 0.095, "deg_rate_per_km": 0.019},
    "HARD": {"base_pace": 79.1, "deg_rate": 0.06, "deg_rate_per_km": 0.012},
}

FALLBACK_CIRCUIT_LENGTHS_KM: dict[str, float] = {
    **{name: float(profile["km"]) for name, profile in CIRCUIT_DATABASE.items()},
    "Madrid Grand Prix": 5.474,
    "Turkish Grand Prix": 5.338,
    "Portuguese Grand Prix": 4.653,
    "French Grand Prix": 5.842,
    "Korean Grand Prix": 5.615,
    "Indian Grand Prix": 5.125,
    "European Grand Prix": 5.419,
    "German Grand Prix": 4.574,
    "Luxembourg Grand Prix": 5.148,
}

FALLBACK_CIRCUIT_ALIASES: dict[str, str] = {
    **CIRCUIT_ALIASES,
    "Albert Park": "Australian Grand Prix",
    "Melbourne Grand Prix Circuit": "Australian Grand Prix",
    "Suzuka": "Japanese Grand Prix",
    "Suzuka International Racing Course": "Japanese Grand Prix",
    "Circuit de Monaco": "Monaco Grand Prix",
    "Monte Carlo": "Monaco Grand Prix",
    "Autodromo Nazionale Monza": "Italian Grand Prix",
    "Circuit de Barcelona Catalunya": "Spanish Grand Prix",
    "Bahrain International Circuit": "Bahrain Grand Prix",
    "Yas Marina Circuit": "Abu Dhabi Grand Prix",
    "Circuit Gilles Villeneuve": "Canadian Grand Prix",
    "Circuit of the Americas": "United States Grand Prix",
    "Hermanos Rodriguez": "Mexico City Grand Prix",
    "Autodromo Jose Carlos Pace": "São Paulo Grand Prix",
    "Istanbul Park": "Turkish Grand Prix",
    "Istanbul": "Turkish Grand Prix",
    "Portimao": "Portuguese Grand Prix",
    "Algarve": "Portuguese Grand Prix",
    "Paul Ricard": "French Grand Prix",
    "Le Castellet": "French Grand Prix",
    "Yeongam": "Korean Grand Prix",
    "Buddh International Circuit": "Indian Grand Prix",
    "Valencia Street Circuit": "European Grand Prix",
    "Hockenheimring": "German Grand Prix",
    "Nurburgring": "Luxembourg Grand Prix",
    "Madrid": "Madrid Grand Prix",
}

VERIFIED_COMPLETED_RACES: list[dict[str, Any]] = [
    {"year": 2022, "race": "Hungary"},
    {"year": 2023, "race": "Silverstone"},
    {"year": 2023, "race": "Monza"},
    {"year": 2024, "race": "Spa"},
]


def _normalize_session_race_identifier(race: str | int | None) -> str | int:
    if race is None:
        return "Monza"

    if isinstance(race, (int, float)):
        return int(race)

    normalized = str(race).strip()
    if not normalized:
        return "Monza"

    if normalized.isdigit():
        return int(normalized)

    slug = normalized.strip().lower().replace("-", " ").replace("_", " ")
    slug = " ".join(slug.split())
    aliases = {
        "hungary": "Hungary",
        "hungarian grand prix": "Hungary",
        "hungaroring": "Hungary",
        "silverstone": "Silverstone",
        "british grand prix": "Silverstone",
        "monza": "Monza",
        "italian grand prix": "Monza",
        "spa": "Spa",
        "spa francorchamps": "Spa",
        "belgian grand prix": "Spa",
    }
    return aliases.get(slug, normalized)


def _enable_fastf1_cache() -> Path:
    cache_dir = Path(__file__).resolve().parents[1] / "f1_cache"
    cache_dir.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    return cache_dir


def _normalize_compound(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None

    compound = str(value).strip().upper()
    mapping = {
        "S": "SOFT",
        "SOFT": "SOFT",
        "M": "MEDIUM",
        "MEDIUM": "MEDIUM",
        "H": "HARD",
        "HARD": "HARD",
        "I": "INTERMEDIATE",
        "INT": "INTERMEDIATE",
        "INTERMEDIATE": "INTERMEDIATE",
        "IM": "INTERMEDIATE",
        "W": "WET",
        "WET": "WET",
        "EXTREME WET": "WET",
        "FULL WET": "WET",
    }
    return mapping.get(compound)


def _build_surface_state(laps: pd.DataFrame, weather: Any, total_laps: int) -> list[str]:
    rain_by_lap: dict[int, bool] = {}
    if weather is not None and not weather.empty:
        lap_times = laps[["LapNumber"]].copy() if "LapNumber" in laps.columns else pd.DataFrame()
        if not lap_times.empty and "LapStartTime" in laps.columns and "Time" in weather.columns:
            for _, lap_row in laps[["LapNumber", "LapStartTime"]].dropna(subset=["LapStartTime", "LapNumber"]).iterrows():
                lap_number = int(lap_row["LapNumber"])
                lap_time = lap_row["LapStartTime"]
                try:
                    lap_seconds = lap_time.total_seconds() if isinstance(lap_time, pd.Timedelta) else float(lap_time)
                except (TypeError, ValueError):
                    continue
                if "Rainfall" not in weather.columns:
                    continue
                active = weather[
                    pd.to_timedelta(weather["Time"], errors="coerce") <= pd.Timedelta(seconds=lap_seconds)
                ] if weather["Time"].notna().any() else pd.DataFrame()
                if not active.empty:
                    rain_by_lap[lap_number] = bool(active["Rainfall"].fillna(False).astype(bool).iloc[-1])
        elif "Rainfall" in weather.columns:
            rainy = bool(weather["Rainfall"].fillna(False).astype(bool).any())
            if rainy:
                for lap_number in range(1, total_laps + 1):
                    rain_by_lap[lap_number] = True

    normalized_laps = laps.copy()
    if "Compound" in normalized_laps.columns:
        normalized_laps["Compound"] = normalized_laps["Compound"].map(_normalize_compound)

    surface: list[str] = []
    for lap_number in range(1, total_laps + 1):
        lap_rows = normalized_laps[pd.to_numeric(normalized_laps.get("LapNumber", pd.Series(dtype=float)), errors="coerce") == lap_number] if "LapNumber" in normalized_laps.columns else pd.DataFrame()
        rain_compound_count = 0
        field_count = 0
        if not lap_rows.empty:
            field_count = int(len(lap_rows))
            rain_compound_count = int(lap_rows["Compound"].isin({"INTERMEDIATE", "WET"}).sum()) if "Compound" in lap_rows.columns else 0
        rain_ratio = rain_compound_count / field_count if field_count else 0.0
        if rain_by_lap.get(lap_number, False) or rain_ratio >= 0.60:
            surface.append("WET")
        elif rain_ratio >= 0.15:
            surface.append("DAMP")
        else:
            surface.append("DRY")
    return surface


def _normalize_track_status(value: Any) -> str:
    if value is None or pd.isna(value):
        return "GREEN"
    text = str(value).strip().upper()
    named_statuses = {
        "RED_FLAG": "RED_FLAG",
        "RED FLAG": "RED_FLAG",
        "SC": "SC",
        "SAFETY_CAR": "SC",
        "SAFETY CAR": "SC",
        "VSC": "VSC",
        "VIRTUAL SAFETY CAR": "VSC",
        "YELLOW": "YELLOW",
        "YELLOW_FLAG": "YELLOW",
        "GREEN": "GREEN",
    }
    if text in named_statuses:
        return named_statuses[text]

    codes = set(re.findall(r"[1-7]", text))
    if "5" in codes:
        return "RED_FLAG"
    if "4" in codes:
        return "SC"
    if codes & {"6", "7"}:
        return "VSC"
    if "2" in codes:
        return "YELLOW"
    return "GREEN"


def _build_track_status_by_lap(laps: pd.DataFrame, total_laps: int) -> list[str]:
    statuses = ["GREEN"] * max(0, total_laps)
    if laps is None or laps.empty or "LapNumber" not in laps.columns or "TrackStatus" not in laps.columns:
        return statuses

    priority = {"GREEN": 0, "YELLOW": 1, "VSC": 2, "SC": 3, "RED_FLAG": 4}
    ordered = laps[["LapNumber", "TrackStatus"]].copy()
    ordered["LapNumber"] = pd.to_numeric(ordered["LapNumber"], errors="coerce")
    ordered = ordered.dropna(subset=["LapNumber"])
    for lap_number, group in ordered.groupby(ordered["LapNumber"].astype(int), sort=False):
        if 1 <= lap_number <= total_laps:
            statuses[lap_number - 1] = max(
                (_normalize_track_status(value) for value in group["TrackStatus"]),
                key=priority.__getitem__,
            )
    return statuses


def clean_sector_time(val: Any) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0

    if hasattr(val, "total_seconds"):
        try:
            return round(float(val.total_seconds()), 3)
        except Exception:
            pass

    if isinstance(val, (int, float)):
        if val > 1000:
            return round(float(val) / 1e9, 3)
        return round(float(val), 3)

    try:
        numeric_value = float(val)
        if numeric_value > 1000:
            return round(numeric_value / 1e9, 3)
        return round(numeric_value, 3)
    except (TypeError, ValueError):
        return 0.0


def _seconds_from_value(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    if isinstance(value, pd.Timedelta):
        return float(value.total_seconds())

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(pd.to_timedelta(text).total_seconds())
        except Exception:
            pass

    if hasattr(value, "total_seconds"):
        try:
            return float(value.total_seconds())
        except Exception:
            pass

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def group_laps_into_windows(laps_list: list[Any], flag_label: str) -> list[dict[str, Any]]:
    if not laps_list:
        return []

    sorted_laps = sorted({int(lap) for lap in laps_list if lap is not None})
    windows: list[dict[str, Any]] = []
    for _, group in groupby(enumerate(sorted_laps), lambda item: item[0] - item[1]):
        lap_group = list(map(itemgetter(1), group))
        windows.append({
            "type": flag_label,
            "start_lap": int(lap_group[0]),
            "end_lap": int(lap_group[-1]),
            "pit_loss": 12.5,
        })
    return windows


def _get_laps_completed(row: pd.Series) -> float | None:
    for key in ("Laps", "LapsCompleted", "CompletedLaps"):
        value = row.get(key)
        if value is None or pd.isna(value):
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _is_partial_race_driver(row: pd.Series, total_race_laps: int | None = None) -> bool:
    status_value = row.get("Status")
    status_text = str(status_value).strip() if status_value is not None and not pd.isna(status_value) else ""
    status_upper = status_text.upper()
    if any(token in status_upper for token in ("DNF", "RETIRED", "DID NOT START", "DID NOT FINISH", "NOT CLASSIFIED", "DISQUALIFIED", "WITHDRAWN")):
        return True

    laps_completed = _get_laps_completed(row)
    if total_race_laps and laps_completed is not None and laps_completed < total_race_laps * 0.9:
        return True

    position = pd.to_numeric(row.get("Position"), errors="coerce")
    has_finished_status = "FINISHED" in status_upper or status_upper == "F"
    if pd.isna(position) and not has_finished_status:
        return True
    return False


def _resolve_driver_total_time_seconds(session: Any, driver_number: int | None) -> tuple[int | None, float | None, str | None]:
    if session is None or not hasattr(session, "results") or session.results is None:
        return None, None, None

    results = session.results.copy()
    if results.empty:
        return None, None, None

    if "DriverNumber" in results.columns:
        results["DriverNumber"] = results["DriverNumber"].astype(str)

    winner_row = results.loc[results["Position"] == 1].iloc[0]
    winner_time_s = winner_row["Time"].total_seconds() if "Time" in winner_row.index else 0.0

    total_race_laps = int(getattr(session, "total_laps", 0) or 0)
    if total_race_laps <= 0 and session.laps is not None and not session.laps.empty:
        total_race_laps = int(session.laps["LapNumber"].max()) if "LapNumber" in session.laps.columns else 0

    if driver_number is None:
        target_number = int(results.iloc[0]["DriverNumber"])
    else:
        target_number = int(driver_number)

    target_key = str(target_number)
    driver_rows = results[results["DriverNumber"].astype(str) == target_key]
    if driver_rows.empty:
        return None, None, None

    row = driver_rows.iloc[0]
    driver_name = str(row.get("Abbreviation") or row.get("Name") or row.get("FullName") or f"Driver {target_number}")

    if _is_partial_race_driver(row, total_race_laps):
        driver_laps = session.laps.pick_driver(str(target_number)) if hasattr(session.laps, "pick_driver") else pd.DataFrame()
        if not driver_laps.empty and "LapTime" in driver_laps.columns:
            lap_times = driver_laps["LapTime"].dropna().dt.total_seconds()
            if not lap_times.empty:
                fallback_total = float(lap_times.mean() * max(total_race_laps, 1))
                return int(target_number), fallback_total, driver_name
        return int(target_number), float(winner_time_s or 0.0), driver_name

    time_val = row["Time"] if "Time" in row.index else row.get("TotalTime")
    if hasattr(time_val, "total_seconds"):
        t_sec = time_val.total_seconds()
        if t_sec < 600 and row["Position"] != 1:
            total_driver_time = winner_time_s + t_sec
        else:
            total_driver_time = t_sec
    else:
        driver_laps = session.laps.pick_driver(str(target_number))
        total_driver_time = driver_laps["LapTime"].dropna().dt.total_seconds().sum()

    return int(target_number), float(total_driver_time), driver_name


def _build_driver_map(results: pd.DataFrame, total_race_laps: int | None = None) -> dict[str, dict[str, Any]]:
    if results is None or results.empty:
        return {}

    driver_map: dict[str, dict[str, Any]] = {}
    for _, row in results.iterrows():
        driver_number = row.get("DriverNumber")
        if driver_number is None or pd.isna(driver_number):
            continue

        number = int(driver_number)
        total_time_value = row.get("TotalTime")
        if total_time_value is None or pd.isna(total_time_value):
            total_time_value = row.get("Time")

        finish_position_value = pd.to_numeric(row.get("Position"), errors="coerce")
        if pd.isna(finish_position_value) or finish_position_value <= 0:
            finish_position = int(driver_map.__len__()) + 1
        else:
            finish_position = int(finish_position_value)

        team_name = row.get("TeamName") or row.get("Team") or "Official Team"
        team_name = str(team_name).strip() or "Official Team"
        status_value = row.get("Status")
        status_text = str(status_value).strip() if status_value is not None and not pd.isna(status_value) else "Finished"
        laps_completed = _get_laps_completed(row)
        is_partial_race = _is_partial_race_driver(row, total_race_laps)
        if is_partial_race and status_text.upper() in {"FINISHED", "F"}:
            status_text = "DNF"

        driver_map[str(number)] = {
            "driver_number": number,
            "driver_name": str(row.get("Abbreviation") or row.get("Name") or row.get("FullName") or f"Driver {number}"),
            "team_name": team_name,
            "finish_position": int(finish_position),
            "total_time_seconds": float(_seconds_from_value(total_time_value) or 0.0),
            "status": status_text,
            "is_dnf": bool(is_partial_race),
            "laps_completed": laps_completed,
            "is_partial_race": bool(is_partial_race),
            "compound_base_paces": {},
            "compound_deg_rates": {},
        }

    return driver_map


def _build_race_classification(
    results: pd.DataFrame,
    laps: pd.DataFrame | None = None,
    total_race_laps: int | None = None,
) -> list[dict[str, Any]]:
    if results is None or results.empty:
        return []

    ordered_results = results.copy()
    if "Position" in ordered_results.columns:
        ordered_results["_position"] = pd.to_numeric(ordered_results["Position"], errors="coerce")
    else:
        ordered_results["_position"] = pd.Series(float("nan"), index=ordered_results.index)
    if total_race_laps is None and laps is not None and not laps.empty and "LapNumber" in laps.columns:
        total_race_laps = int(pd.to_numeric(laps["LapNumber"], errors="coerce").max() or 0)

    lap_rows = laps.copy() if laps is not None else pd.DataFrame()
    if not lap_rows.empty and "LapTime" in lap_rows.columns:
        lap_rows["_lap_time_s"] = pd.to_timedelta(lap_rows["LapTime"], errors="coerce").dt.total_seconds()
    if not lap_rows.empty and "DriverNumber" in lap_rows.columns:
        lap_rows["DriverNumber"] = lap_rows["DriverNumber"].astype(str)
    lap_elapsed_by_driver = {}
    lap_count_by_driver = {}
    if not lap_rows.empty and "_lap_time_s" in lap_rows.columns and "DriverNumber" in lap_rows.columns:
        lap_elapsed_by_driver = lap_rows.groupby("DriverNumber")["_lap_time_s"].sum(min_count=1).dropna().to_dict()
        if "LapNumber" in lap_rows.columns:
                lap_count_by_driver = lap_rows.groupby("DriverNumber")["LapNumber"].max().fillna(0).astype(int).to_dict()

    if total_race_laps is None:
        total_race_laps = max(lap_count_by_driver.values(), default=0)
    if "DriverNumber" in ordered_results.columns:
        ordered_results["DriverNumber"] = ordered_results["DriverNumber"].astype(str)
    ordered_results["_is_dnf"] = ordered_results.apply(
        lambda row: _is_partial_race_driver(row, total_race_laps), axis=1
    )
    ordered_results["_laps_completed"] = ordered_results["DriverNumber"].map(lap_count_by_driver) if "DriverNumber" in ordered_results.columns else 0
    ordered_results["_position_sort"] = ordered_results["_position"].fillna(float("inf"))
    ordered_results = ordered_results.sort_values(
        ["_is_dnf", "_position_sort", "_laps_completed"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    classified_rows = ordered_results[~ordered_results["_is_dnf"]]
    if classified_rows.empty:
        return []

    winner_row = classified_rows.iloc[0]
    winner_time = _seconds_from_value(winner_row.get("TotalTime"))
    winner_result_time = _seconds_from_value(winner_row.get("Time"))
    if winner_time is None or not math.isfinite(winner_time) or winner_time < 600:
        winner_time = winner_result_time if winner_result_time is not None and winner_result_time >= 600 else None
    winner_key = str(winner_row.get("DriverNumber", ""))
    if winner_time is None or winner_time < 600:
        winner_time = lap_elapsed_by_driver.get(winner_key)
    if winner_time is None or not math.isfinite(winner_time) or winner_time <= 0:
        winner_time = 0.0

    average_lap_time = 90.0
    lap_times = lap_rows["_lap_time_s"] if "_lap_time_s" in lap_rows.columns else pd.Series(dtype=float)
    lap_times = lap_times[lap_times.between(45, 180)]
    if not lap_times.empty:
        average_lap_time = float(lap_times.median())
    winner_driver_number = str(winner_row.get("DriverNumber", ""))
    winner_lap_count = lap_count_by_driver.get(winner_driver_number, 0)

    classification: list[dict[str, Any]] = []
    previous_classified_time = winner_time
    for _, row in ordered_results.iterrows():
        driver_number = row.get("DriverNumber")
        if driver_number is None or pd.isna(driver_number):
            continue
        is_dnf = bool(row["_is_dnf"])
        official_position = int(row["_position"]) if pd.notna(row["_position"]) and row["_position"] > 0 else None
        position = len(classification) + 1
        driver_key = str(driver_number)
        completed_laps = lap_count_by_driver.get(driver_key, 0)
        dnf_lap_value = (
            pd.to_numeric(lap_rows.loc[lap_rows["DriverNumber"] == driver_key, "LapNumber"], errors="coerce").max()
            if is_dnf and not lap_rows.empty and "LapNumber" in lap_rows.columns
            else None
        )
        dnf_lap = max(1, int(dnf_lap_value)) if pd.notna(dnf_lap_value) and dnf_lap_value > 0 else (1 if is_dnf else None)

        reported_total_time = _seconds_from_value(row.get("TotalTime"))
        result_time = _seconds_from_value(row.get("Time"))
        if reported_total_time is not None and not math.isfinite(reported_total_time):
            reported_total_time = None
        if result_time is not None and not math.isfinite(result_time):
            result_time = None
        raw_gap = row.get("Time")
        raw_gap_text = str(raw_gap).strip() if raw_gap is not None and not pd.isna(raw_gap) else ""

        if is_dnf:
            total_time = lap_elapsed_by_driver.get(driver_key)
            if total_time is None or not math.isfinite(float(total_time)):
                missing_laps = max(0, winner_lap_count - completed_laps)
                total_time = winner_time + missing_laps * average_lap_time
            gap = "DNF"
        elif position == 1:
            total_time = winner_time
            gap = "LEADER"
        else:
            maximum_reasonable_gap = max(600.0, average_lap_time * 5)
            laps_behind = max(0, winner_lap_count - completed_laps)
            if result_time is not None and 0 <= result_time < maximum_reasonable_gap:
                if laps_behind > 0:
                    total_time = previous_classified_time + result_time
                else:
                    total_time = winner_time + result_time
                gap = f"+{max(0.0, total_time - winner_time):.3f}s"
            elif reported_total_time is not None and winner_time - 5 <= reported_total_time <= winner_time + average_lap_time * 20:
                total_time = reported_total_time
                gap = f"+{max(0.0, total_time - winner_time):.3f}s"
            elif result_time is not None and winner_time - 5 <= result_time <= winner_time + average_lap_time * 20:
                total_time = result_time
                gap = f"+{max(0.0, total_time - winner_time):.3f}s"
            else:
                lap_gap = re.match(r"\+?\s*(\d+)\s+laps?\b", raw_gap_text, re.IGNORECASE)
                if lap_gap:
                    laps_behind = int(lap_gap.group(1))
                    total_time = winner_time + laps_behind * average_lap_time
                    gap = raw_gap_text
                else:
                    driver_number_key = str(int(driver_number))
                    completed_laps = lap_count_by_driver.get(driver_number_key, 0)
                    if winner_lap_count and completed_laps and completed_laps < winner_lap_count:
                        laps_behind = winner_lap_count - completed_laps
                        total_time = winner_time + laps_behind * average_lap_time
                    else:
                        lap_elapsed = lap_elapsed_by_driver.get(driver_number_key)
                        if lap_elapsed is not None and winner_time - 5 <= lap_elapsed <= winner_time + average_lap_time * 20:
                            total_time = lap_elapsed
                        else:
                            total_time = winner_time + max(position - 1, 1) * 0.001
                    gap = f"+{total_time - winner_time:.3f}s"

        if total_time is None or not math.isfinite(total_time):
            continue
        if not is_dnf:
            previous_classified_time = float(total_time)

        abbreviation = row.get("Abbreviation") or row.get("Code") or row.get("Name") or f"Driver {driver_number}"
        driver_name = row.get("FullName") or row.get("DriverName") or row.get("Name")
        if not driver_name:
            driver_name = " ".join(
                str(row.get(column)).strip()
                for column in ("FirstName", "LastName")
                if row.get(column) is not None and not pd.isna(row.get(column))
            ) or abbreviation
        team_name = row.get("TeamName") or row.get("Team") or "Official Team"
        driver_status = str(row.get("Status") or ("DNF" if is_dnf else "Finished"))
        classification.append(
            {
                "position": official_position or position,
                "actual_pos": official_position or position,
                "official_position": official_position,
                "driver_number": int(driver_number),
                "code": str(abbreviation).strip(),
                "name": str(driver_name).strip(),
                "team": str(team_name).strip() or "Official Team",
                "actual_time": float(total_time),
                "total_time": float(total_time),
                "total_time_s": float(total_time),
                "gap": gap,
                "status": driver_status,
                "is_dnf": is_dnf,
                "dnf_lap": dnf_lap,
                "laps_completed": completed_laps,
            }
        )

    return classification


def _pit_duration_seconds(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        duration = float(value)
    else:
        duration = _seconds_from_value(value)
    return duration if duration is not None and math.isfinite(duration) and duration >= 0 else None


def _extract_pit_stop_anomalies(
    result_row: pd.Series,
    driver_laps: pd.DataFrame,
    pit_stops: list[dict[str, Any]],
    normal_pit_loss_seconds: float,
) -> tuple[list[dict[str, Any]], float]:
    anomalies: list[dict[str, Any]] = []
    adjustment_seconds = 0.0
    lane_transit_seconds = max(normal_pit_loss_seconds - 2.5, 0.0)

    normalized_columns = {str(column).lower().replace("_", ""): column for column in driver_laps.columns}
    direct_duration_columns = [
        normalized_columns[column]
        for column in ("pitduration", "pitstopduration", "stationarypitduration", "wingchangeduration", "frontwingduration")
        if column in normalized_columns
    ]
    result_incident_text = " ".join(
        str(value)
        for column, value in result_row.items()
        if any(term in str(column).lower() for term in ("wing", "incident", "damage"))
        and value is not None and not pd.isna(value)
    )
    lap_column = normalized_columns.get("lapnumber")
    ordered_laps = driver_laps.copy()
    if lap_column is not None:
        ordered_laps[lap_column] = pd.to_numeric(ordered_laps[lap_column], errors="coerce")

    for stop in pit_stops:
        stop_lap = int(stop["lap"])
        stop_rows = ordered_laps[ordered_laps[lap_column] == stop_lap] if lap_column is not None else pd.DataFrame()
        stationary_duration = None
        incident_text = result_incident_text

        for _, stop_row in stop_rows.iterrows():
            row_incidents = [
                str(value)
                for column, value in stop_row.items()
                if any(term in str(column).lower() for term in ("wing", "incident", "damage"))
                and value is not None and not pd.isna(value)
            ]
            incident_text = f"{incident_text} {' '.join(row_incidents)}"
            for column in direct_duration_columns:
                stationary_duration = _pit_duration_seconds(stop_row.get(column))
                if stationary_duration is not None:
                    break
            if stationary_duration is not None:
                break

            pit_in_column = normalized_columns.get("pitintime")
            pit_out_column = normalized_columns.get("pitouttime")
            if pit_in_column is not None and pit_out_column is not None:
                pit_in_seconds = next(
                    (
                        _pit_duration_seconds(value)
                        for value in stop_rows[pit_in_column].tolist()
                        if _pit_duration_seconds(value) is not None
                    ),
                    None,
                )
                pit_out_rows = ordered_laps[ordered_laps[lap_column] >= stop_lap] if lap_column is not None else ordered_laps
                pit_out_seconds = next(
                    (
                        _pit_duration_seconds(value)
                        for value in pit_out_rows[pit_out_column].tolist()
                        if _pit_duration_seconds(value) is not None
                    ),
                    None,
                )
                if pit_in_seconds is not None and pit_out_seconds is not None and pit_out_seconds >= pit_in_seconds:
                    pit_lane_elapsed = pit_out_seconds - pit_in_seconds
                    stationary_duration = max(0.0, pit_lane_elapsed - lane_transit_seconds)
                    break

        if stationary_duration is not None and stationary_duration >= 7.0:
            excess_stationary = stationary_duration - 2.5
            adjustment_seconds += excess_stationary
            if "wing" in incident_text.lower():
                label = f"Front Wing Change: +{excess_stationary:.1f}s"
                incident_type = "WING_CHANGE"
            else:
                label = f"Slow Pit Stop: +{excess_stationary:.1f}s"
                incident_type = "SLOW_PIT_STOP"
            anomalies.append({
                "type": incident_type,
                "lap": stop_lap,
                "stationary_duration_seconds": round(stationary_duration, 1),
                "time_loss_seconds": round(excess_stationary, 1),
                "label": label,
            })

    penalty_text = " ".join(
        str(value)
        for column, value in result_row.items()
        if ("penalt" in str(column).lower() or str(column).lower() == "status")
        and value is not None and not pd.isna(value)
    )
    penalty_amounts = {float(match) for match in re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\s*(?:time\s*)?penalt(?:y|ies)",
        penalty_text,
        re.IGNORECASE,
    )}
    penalty_amounts.update(
        float(match)
        for match in re.findall(r"penalt(?:y|ies)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s?\b", penalty_text, re.IGNORECASE)
    )
    penalty_lap = int(pit_stops[-1]["lap"]) if pit_stops else None
    for penalty_seconds in sorted(penalty_amounts):
        adjustment_seconds += penalty_seconds
        anomalies.append({
            "type": "TIME_PENALTY",
            "lap": penalty_lap,
            "time_loss_seconds": penalty_seconds,
            "label": f"+{penalty_seconds:.1f}s Penalty Served",
        })

    return anomalies, round(adjustment_seconds, 1)


def _extract_flag_events(laps: pd.DataFrame) -> list[dict[str, Any]]:
    if laps is None or laps.empty or "LapNumber" not in laps.columns or "TrackStatus" not in laps.columns:
        return []

    lap_numbers = pd.to_numeric(laps["LapNumber"], errors="coerce").dropna()
    if lap_numbers.empty:
        return []

    status_types = {
        "SC": "SAFETY_CAR",
        "VSC": "VSC",
        "YELLOW": "YELLOW_FLAG",
        "RED_FLAG": "RED_FLAG",
    }
    status_by_lap = _build_track_status_by_lap(laps, int(lap_numbers.max()))
    flagged_events: list[dict[str, Any]] = []
    for lap, status in enumerate(status_by_lap, start=1):
        normalized_status = status_types.get(status)
        if normalized_status:
            flagged_events.append({
                "lap": lap,
                "type": normalized_status,
                "pit_loss": 0.0 if normalized_status == "RED_FLAG" else 12.5,
            })

    return flagged_events


def _extract_race_event_ranges(laps: pd.DataFrame) -> dict[str, list[list[int]]]:
    empty_ranges = {
        "safety_car_laps": [],
        "yellow_flag_laps": [],
        "vsc_laps": [],
        "red_flag_laps": [],
    }
    if laps is None or laps.empty or "LapNumber" not in laps.columns or "TrackStatus" not in laps.columns:
        return empty_ranges

    def _group_consecutive_laps(status_laps: list[int]) -> list[list[int]]:
        if not status_laps:
            return []

        sorted_laps = sorted({int(lap) for lap in status_laps if pd.notna(lap)})
        windows: list[list[int]] = []
        for _, group in groupby(enumerate(sorted_laps), lambda item: item[0] - item[1]):
            lap_group = list(map(itemgetter(1), group))
            windows.append([int(lap_group[0]), int(lap_group[-1])])
        return windows

    valid_lap_numbers = pd.to_numeric(laps["LapNumber"], errors="coerce").dropna()
    if valid_lap_numbers.empty:
        return empty_ranges
    lap_count = int(valid_lap_numbers.max())
    status_by_lap = _build_track_status_by_lap(laps, lap_count)
    sc_laps = [lap for lap, status in enumerate(status_by_lap, start=1) if status == "SC"]
    vsc_laps = [lap for lap, status in enumerate(status_by_lap, start=1) if status == "VSC"]
    yellow_laps = [lap for lap, status in enumerate(status_by_lap, start=1) if status == "YELLOW"]
    red_flag_laps = [lap for lap, status in enumerate(status_by_lap, start=1) if status == "RED_FLAG"]

    return {
        "safety_car_laps": _group_consecutive_laps(sc_laps),
        "yellow_flag_laps": _group_consecutive_laps(yellow_laps),
        "vsc_laps": _group_consecutive_laps(vsc_laps),
        "red_flag_laps": _group_consecutive_laps(red_flag_laps),
    }


def _aggregate_driver_stints(driver_laps: pd.DataFrame) -> list[dict[str, Any]]:
    if driver_laps is None or driver_laps.empty or "LapNumber" not in driver_laps.columns:
        return []

    ordered = driver_laps.copy()
    ordered["LapNumber"] = pd.to_numeric(ordered["LapNumber"], errors="coerce")
    if "Stint" in ordered.columns:
        ordered["Stint"] = pd.to_numeric(ordered["Stint"], errors="coerce")
    if "TyreLife" in ordered.columns:
        ordered["_tyre_life"] = pd.to_numeric(ordered["TyreLife"], errors="coerce")
    ordered = ordered.dropna(subset=["LapNumber"]).sort_values("LapNumber", kind="mergesort")
    if ordered.empty:
        return []

    def has_event(row: pd.Series, column: str) -> bool:
        return column in ordered.columns and pd.notna(row.get(column))

    groups: list[list[pd.Series]] = []
    current_group: list[pd.Series] = []
    pit_cluster_split = False
    for _, row in ordered.iterrows():
        if not current_group:
            current_group = [row]
            continue

        previous = current_group[-1]
        previous_stint = previous.get("Stint")
        current_stint = row.get("Stint")
        stint_incremented = (
            pd.notna(previous_stint)
            and pd.notna(current_stint)
            and float(current_stint) != float(previous_stint)
        )
        previous_compound = _normalize_compound(previous.get("Compound"))
        current_compound = _normalize_compound(row.get("Compound"))
        compound_changed = (
            previous_compound is not None
            and current_compound is not None
            and previous_compound != current_compound
        )
        previous_event = has_event(previous, "PitInTime") or has_event(previous, "PitOutTime")
        current_event = has_event(row, "PitInTime") or has_event(row, "PitOutTime")
        adjacent_pit_event = has_event(previous, "PitInTime") or (
            has_event(row, "PitOutTime") and not has_event(row, "PitInTime")
        )
        pit_cluster_continues = previous_event and current_event
        should_split = stint_incremented or compound_changed
        if pit_cluster_continues and pit_cluster_split:
            should_split = False
        if should_split:
            groups.append(current_group)
            current_group = [row]
            if adjacent_pit_event:
                pit_cluster_split = True
        else:
            current_group.append(row)
        if not previous_event and not current_event:
            pit_cluster_split = False

    if current_group:
        groups.append(current_group)

    actual_stints: list[dict[str, Any]] = []
    for group in groups:
        stint_laps = pd.DataFrame(group)
        valid_compounds = [
            compound
            for value in stint_laps.get("Compound", pd.Series(dtype=object)).tolist()
            if (compound := _normalize_compound(value)) is not None
        ]
        compound = Counter(valid_compounds).most_common(1)[0][0] if valid_compounds else "UNKNOWN"
        start_lap = int(stint_laps["LapNumber"].min())
        end_lap = int(stint_laps["LapNumber"].max())
        actual_stints.append({
            "stint": len(actual_stints) + 1,
            "compound": compound,
            "start_lap": start_lap,
            "end_lap": end_lap,
            "total_laps": end_lap - start_lap + 1,
        })

    return actual_stints


def _build_stint_transition_pit_stops(
    stints: list[dict[str, Any]],
    driver_laps: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Build pit stops only for normalized stint transitions, ignoring orphan markers."""
    if len(stints) < 2:
        return []

    return [
        {
            "lap": max(1, int(previous_stint["end_lap"])),
            "compound": str(next_stint["compound"]).upper(),
        }
        for previous_stint, next_stint in zip(stints, stints[1:])
    ]


def _extract_driver_actual_strategy(driver_laps: pd.DataFrame) -> list[dict[str, Any]]:
    return _aggregate_driver_stints(driver_laps)


def _extract_driver_lap_baseline(driver_laps: pd.DataFrame, total_laps: int) -> list[dict[str, Any]]:
    """Return one normalized telemetry record for every race lap."""
    if total_laps <= 0:
        return []

    laps = driver_laps.copy()
    if not laps.empty and "LapNumber" in laps.columns:
        laps["_lap_number"] = pd.to_numeric(laps["LapNumber"], errors="coerce")
    else:
        laps["_lap_number"] = pd.Series(dtype=float)

    if not laps.empty and "LapTime" in laps.columns:
        laps["_lap_time_seconds"] = pd.to_timedelta(laps["LapTime"], errors="coerce").dt.total_seconds()
    else:
        laps["_lap_time_seconds"] = pd.Series(dtype=float)

    def has_marker(row: pd.Series, column: str) -> bool:
        return column in row.index and pd.notna(row[column])

    clean_times = [
        float(row["_lap_time_seconds"])
        for _, row in laps.iterrows()
        if pd.notna(row["_lap_time_seconds"])
        and 45.0 <= float(row["_lap_time_seconds"]) <= 180.0
        and not has_marker(row, "PitInTime")
        and not has_marker(row, "PitOutTime")
    ]
    valid_times = [
        float(value) for value in laps["_lap_time_seconds"].dropna().tolist()
        if 45.0 <= float(value) <= 180.0
    ]
    median_lap_time = float(pd.Series(clean_times or valid_times or [90.0]).median())

    by_lap: dict[int, pd.Series] = {}
    if not laps.empty:
        for _, row in laps.dropna(subset=["_lap_number"]).iterrows():
            lap_number = int(row["_lap_number"])
            if 1 <= lap_number <= total_laps:
                by_lap[lap_number] = row

    def lap_start_seconds(row: pd.Series | None) -> float | None:
        if row is None or "LapStartTime" not in row.index:
            return None
        value = row.get("LapStartTime")
        if pd.isna(value):
            return None
        try:
            seconds = float(pd.to_timedelta(value).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None
        return seconds if math.isfinite(seconds) else None

    compound_by_lap: dict[int, str] = {}
    stint_by_lap: dict[int, int] = {}
    tyre_age_by_lap: dict[int, float] = {}
    previous_compound = "MEDIUM"
    previous_stint_id = 1
    derived_stint_id = 1
    derived_age = 0.0
    for lap_number in range(1, total_laps + 1):
        row = by_lap.get(lap_number)
        if row is not None:
            compound = _normalize_compound(row.get("Compound")) or previous_compound
            supplied_stint = row.get("Stint")
            stint_id = int(supplied_stint) if pd.notna(supplied_stint) else derived_stint_id
            if compound != previous_compound and lap_number > 1:
                derived_stint_id += 1
                derived_age = 0.0
                if pd.isna(supplied_stint):
                    stint_id = derived_stint_id
            supplied_age = pd.to_numeric(row.get("TyreLife"), errors="coerce")
            tyre_age = max(0.0, float(supplied_age) - 1.0) if pd.notna(supplied_age) else derived_age
        else:
            compound = previous_compound
            stint_id = previous_stint_id
            derived_age += 1.0
            tyre_age = derived_age

        compound_by_lap[lap_number] = compound
        stint_by_lap[lap_number] = stint_id
        tyre_age_by_lap[lap_number] = tyre_age
        previous_compound = compound
        previous_stint_id = stint_id
        derived_age = tyre_age + 1.0

    baseline: list[dict[str, Any]] = []
    for lap_number in range(1, total_laps + 1):
        row = by_lap.get(lap_number)
        raw_lap_time = row.get("_lap_time_seconds") if row is not None else None
        actual_time = float(raw_lap_time) if raw_lap_time is not None and pd.notna(raw_lap_time) else math.nan
        if not math.isfinite(actual_time) or not 45.0 <= actual_time <= 240.0:
            start_time = lap_start_seconds(row)
            next_start_time = lap_start_seconds(by_lap.get(lap_number + 1))
            elapsed_time = (
                next_start_time - start_time
                if start_time is not None and next_start_time is not None
                else None
            )
            if elapsed_time is None and row is not None and "Time" in row.index:
                end_time = row.get("Time")
                if pd.notna(end_time) and start_time is not None:
                    try:
                        elapsed_time = float(pd.to_timedelta(end_time).total_seconds()) - start_time
                    except (TypeError, ValueError, OverflowError):
                        elapsed_time = None
            actual_time = (
                elapsed_time
                if elapsed_time is not None and math.isfinite(elapsed_time) and 45.0 <= elapsed_time <= 240.0
                else median_lap_time
            )
        baseline.append({
            "lap": lap_number,
            "actual_lap_time": actual_time,
            "actual_compound": compound_by_lap[lap_number],
            "actual_tyre_age": tyre_age_by_lap[lap_number],
            "is_pit_in": has_marker(row, "PitInTime") if row is not None else False,
            "is_pit_out": has_marker(row, "PitOutTime") if row is not None else False,
            "actual_stint_id": stint_by_lap[lap_number],
        })
    return baseline


def _compute_compound_sector_profiles(laps: pd.DataFrame) -> dict[str, dict[str, float]]:
    if laps is None or laps.empty:
        return {}

    sector_columns = ["Sector1Time", "Sector2Time", "Sector3Time"]
    profiles: dict[str, dict[str, float]] = {}
    for compound_name in ("SOFT", "MEDIUM", "HARD"):
        matched = laps[laps["Compound"].map(_normalize_compound) == compound_name].copy()
        if matched.empty:
            continue
        profile: dict[str, float] = {}
        for sector_name in sector_columns:
            if sector_name not in matched.columns:
                continue
            values = pd.to_numeric(matched[sector_name], errors="coerce").dropna()
            if values.empty:
                continue
            median_value = values.median()
            profile[sector_name] = clean_sector_time(median_value)
        if profile:
            profiles[compound_name] = profile

    return profiles


def _build_driver_race_summary(
    results: pd.DataFrame,
    laps: pd.DataFrame,
    total_race_laps: int | None = None,
    normal_pit_loss_seconds: float = 24.0,
) -> list[dict[str, Any]]:
    if results is None or results.empty:
        return []

    baseline_classification = _build_race_classification(results, laps, total_race_laps)
    baseline_by_driver = {int(entry["driver_number"]): entry for entry in baseline_classification}
    event_ranges = _extract_race_event_ranges(laps)
    race_flags: list[dict[str, Any]] = []
    for flag_type, ranges in (
        ("SAFETY_CAR", event_ranges.get("safety_car_laps", [])),
        ("YELLOW_FLAG", event_ranges.get("yellow_flag_laps", [])),
        ("VSC", event_ranges.get("vsc_laps", [])),
        ("RED_FLAG", event_ranges.get("red_flag_laps", [])),
    ):
        for start, end in ranges:
            race_flags.append({"type": flag_type, "lap_start": int(start), "lap_end": int(end)})

    driver_summary: list[dict[str, Any]] = []
    ordered_results = results.sort_values(["Position"], ascending=True, kind="mergesort").copy()
    winner_mask = ordered_results["Position"].astype(str).str.lower().isin({"1", "1st", "p1"})
    winner_row = ordered_results.loc[winner_mask].iloc[0] if winner_mask.any() else ordered_results.iloc[0]
    winner_time_value = winner_row.get("Time") if "Time" in winner_row.index else winner_row.get("TotalTime")
    winner_time_s = _seconds_from_value(winner_time_value) or 0.0

    for _, row in ordered_results.iterrows():
        driver_number = row.get("DriverNumber")
        if driver_number is None or pd.isna(driver_number):
            continue

        number = int(driver_number)
        driver_status = str(row.get("Status") or "Finished").strip() or "Finished"
        is_partial_race = _is_partial_race_driver(row, total_race_laps)
        driver_laps = pd.DataFrame()
        if laps is not None and not laps.empty and "DriverNumber" in laps.columns:
            driver_laps = laps[laps["DriverNumber"].astype(str) == str(number)].copy()
        if not driver_laps.empty:
            driver_laps = driver_laps.sort_values("LapNumber", kind="mergesort").copy()
            if "Compound" in driver_laps.columns:
                driver_laps["Compound"] = driver_laps["Compound"].map(_normalize_compound).fillna("UNKNOWN")
                driver_laps["Compound"] = driver_laps["Compound"].str.upper()
        laps_completed = _get_laps_completed(row)
        if not driver_laps.empty and "LapNumber" in driver_laps.columns:
            observed_laps_completed = pd.to_numeric(driver_laps["LapNumber"], errors="coerce").max()
            if pd.notna(observed_laps_completed):
                laps_completed = float(observed_laps_completed)
        dnf_lap = None
        if is_partial_race and not driver_laps.empty and "LapNumber" in driver_laps.columns:
            dnf_lap_value = pd.to_numeric(driver_laps["LapNumber"], errors="coerce").max()
            dnf_lap = int(dnf_lap_value) if pd.notna(dnf_lap_value) and dnf_lap_value > 0 else 1
        elif is_partial_race:
            completed_laps = _get_laps_completed(row)
            dnf_lap = int(completed_laps) if completed_laps and completed_laps > 0 else 1
        if laps_completed is None:
            laps_completed = dnf_lap if is_partial_race else total_race_laps

        compound_sequence: list[str] = []
        stints: list[dict[str, Any]] = []
        pit_stops: list[dict[str, Any]] = []

        if not driver_laps.empty:
            stints = _aggregate_driver_stints(driver_laps)
            compound_sequence = [stint["compound"] for stint in stints]
            pit_stops = _build_stint_transition_pit_stops(stints, driver_laps)

        driver_flags = []
        if not driver_laps.empty and "LapNumber" in driver_laps.columns:
            lap_min = int(driver_laps["LapNumber"].min())
            lap_max = int(driver_laps["LapNumber"].max())
            for flag in race_flags:
                if flag["lap_start"] <= lap_max and flag["lap_end"] >= lap_min:
                    driver_flags.append(flag)

        time_val = row.get("Time") if "Time" in row.index else row.get("TotalTime")
        if time_val is None or pd.isna(time_val):
            time_val = row.get("TotalTime")

        if is_partial_race:
            dnf_lap_times = pd.to_timedelta(driver_laps["LapTime"], errors="coerce").dt.total_seconds() if not driver_laps.empty and "LapTime" in driver_laps.columns else pd.Series(dtype=float)
            dnf_lap_times = dnf_lap_times[dnf_lap_times.between(45, 180)]
            total_driver_time = float(dnf_lap_times.sum()) if not dnf_lap_times.empty else 0.0
        elif hasattr(time_val, "total_seconds"):
            t_sec = time_val.total_seconds()
            if t_sec < 600 and row.get("Position") != 1:
                total_driver_time = winner_time_s + t_sec
            else:
                total_driver_time = t_sec
        else:
            total_driver_time = _seconds_from_value(time_val)
            if total_driver_time is None:
                driver_laps_for_total = laps[laps["DriverNumber"].astype(str) == str(number)] if laps is not None and not laps.empty and "DriverNumber" in laps.columns else pd.DataFrame()
                if not driver_laps_for_total.empty and "LapTime" in driver_laps_for_total.columns:
                    total_driver_time = driver_laps_for_total["LapTime"].dropna().dt.total_seconds().sum()
                else:
                    total_driver_time = 0.0

        pit_anomalies, incident_adjustment_seconds = _extract_pit_stop_anomalies(
            row,
            driver_laps,
            pit_stops,
            normal_pit_loss_seconds,
        )
        if is_partial_race:
            driver_team = str(row.get("TeamName") or row.get("Team") or "").strip().lower()
            teammate_benchmarks = [
                entry for entry in baseline_classification
                if not entry.get("is_dnf") and str(entry.get("team", "")).strip().lower() == driver_team
            ]
            classified_benchmarks = [entry for entry in baseline_classification if not entry.get("is_dnf")]
            clean_benchmark = (teammate_benchmarks or classified_benchmarks)
            clean_driver_time = float(clean_benchmark[0]["total_time"]) if clean_benchmark else float(winner_time_s)
        else:
            clean_driver_time = max(float(total_driver_time) - incident_adjustment_seconds, 0.0)

        position_value = pd.to_numeric(row.get("Position"), errors="coerce")
        finish_position = int(position_value) if pd.notna(position_value) and position_value > 0 else len(driver_summary) + 1

        driver_summary.append(
            {
                "position": finish_position,
                "driver_number": number,
                "driver_name": str(row.get("Abbreviation") or row.get("Name") or row.get("FullName") or f"Driver {number}"),
                "total_time_seconds": float(total_driver_time),
                "driver_clean_race_time_seconds": float(clean_driver_time),
                "incident_adjustment_seconds": float(incident_adjustment_seconds),
                "pit_anomalies": pit_anomalies,
                "status": "DNF" if is_partial_race else driver_status,
                "is_dnf": bool(is_partial_race),
                "dnf_lap": dnf_lap,
                "laps_completed": int(laps_completed) if laps_completed is not None else 0,
                "is_partial_race": bool(is_partial_race),
                "strategy": {
                    "compound_sequence": compound_sequence,
                    "pit_stops": pit_stops,
                    "stints": stints,
                },
                "race_flags": driver_flags,
            }
        )

    return driver_summary


def _fit_compound_model(
    compound_laps: pd.DataFrame,
    fallback_base_pace: float | None = None,
    compound_name: str | None = None,
    lap_length_km: float = 5.0,
) -> dict[str, float]:
    compound = str(compound_name or (compound_laps["Compound"].iloc[0] if not compound_laps.empty else "MEDIUM")).upper()
    default_model = DEFAULT_COMPOUND_MODELS.get(compound, DEFAULT_COMPOUND_MODELS["MEDIUM"])
    fallback_rate_per_km = sum(COMPOUND_DEGRADATION_RANGES_PER_KM.get(compound, (0.015, 0.020))) / 2

    def fallback_model() -> dict[str, float]:
        return {
            "base_pace": float(fallback_base_pace or default_model["base_pace"]),
            "deg_rate": fallback_rate_per_km * lap_length_km,
            "deg_rate_per_km": fallback_rate_per_km,
        }

    if compound_laps.empty:
        return fallback_model()

    if len(compound_laps) < 3:
        return fallback_model()

    if "TyreAge" not in compound_laps.columns:
        return fallback_model()

    tyre_age = pd.to_numeric(compound_laps["TyreAge"], errors="coerce")
    y = compound_laps["FuelCorrectedLapTimeSeconds"].astype(float)
    valid = tyre_age.notna() & y.notna()
    tyre_age = tyre_age[valid]
    y = y[valid]
    if len(tyre_age) < 3:
        return fallback_model()

    model = LinearRegression()
    model.fit(tyre_age.to_frame(), y)
    min_deg_rate, max_deg_rate = COMPOUND_DEGRADATION_RANGES_PER_KM.get(compound, (0.015, 0.020))
    slope_per_km = float(model.coef_[0]) / lap_length_km

    if not pd.notna(slope_per_km):
        slope_per_km = fallback_rate_per_km
    slope_per_km = min(max(slope_per_km, min_deg_rate), max_deg_rate)
    slope_per_lap = slope_per_km * lap_length_km
    intercept = float((y - slope_per_lap * tyre_age).median())
    if not pd.notna(intercept):
        intercept = float(fallback_base_pace or default_model["base_pace"])

    return {
        "base_pace": max(intercept, 0.0),
        "deg_rate": float(slope_per_lap),
        "deg_rate_per_km": float(slope_per_km),
    }


def _normalize_circuit_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def _fallback_green_flag_pit_loss_seconds(circuit_name: str | None) -> float:
    normalized_name = _normalize_circuit_name(circuit_name)
    if normalized_name:
        for canonical_name, profile in CIRCUIT_DATABASE.items():
            normalized_canonical = _normalize_circuit_name(canonical_name)
            if normalized_canonical in normalized_name:
                return float(profile["pit_loss"])
        for alias, canonical_name in {**CIRCUIT_ALIASES, **FALLBACK_CIRCUIT_ALIASES}.items():
            normalized_alias = _normalize_circuit_name(alias)
            if normalized_alias and normalized_alias in normalized_name:
                profile = CIRCUIT_DATABASE.get(canonical_name)
                if profile is not None:
                    return float(profile["pit_loss"])
    return 21.0


def _fallback_circuit_length_km(circuit_name: str | None) -> float:
    normalized_name = _normalize_circuit_name(circuit_name)
    if not normalized_name:
        return 5.0

    canonical_lengths = {
        _normalize_circuit_name(name): length
        for name, length in FALLBACK_CIRCUIT_LENGTHS_KM.items()
    }
    if normalized_name in canonical_lengths:
        return canonical_lengths[normalized_name]

    for alias, canonical_name in FALLBACK_CIRCUIT_ALIASES.items():
        normalized_alias = _normalize_circuit_name(alias)
        if normalized_alias and (normalized_name == normalized_alias or normalized_alias in normalized_name):
            return canonical_lengths.get(_normalize_circuit_name(canonical_name), 5.0)
    return 5.0


def _derive_lap_length_km(session: Any, circuit_name: str | None = None) -> float:
    event = getattr(session, "event", None)
    resolved_circuit_name = circuit_name
    if event is not None:
        if not resolved_circuit_name:
            event_name = event.get("EventName") if hasattr(event, "get") else None
            resolved_circuit_name = str(event_name) if event_name is not None else None
        for key in ("CircuitLengthKm", "CircuitLength_km", "CircuitLength"):
            value = event.get(key) if hasattr(event, "get") else None
            if value is None or pd.isna(value):
                continue
            match = re.search(r"\d+(?:\.\d+)?", str(value))
            if not match:
                continue
            length = float(match.group())
            if "m" in str(value).lower() and "km" not in str(value).lower():
                length /= 1000.0
            elif length > 100:
                length /= 1000.0
            if length > 0:
                return length

    laps = getattr(session, "laps", None)
    distances: list[float] = []
    if laps is not None and not laps.empty:
        quick_laps = laps.pick_quicklaps().sort_values("LapTime").head(12)
        for lap_index in quick_laps.index:
            try:
                lap = laps.loc[lap_index]
                telemetry = lap.get_telemetry()
                distance_km = float(pd.to_numeric(telemetry["Distance"], errors="coerce").max()) / 1000.0
                if math.isfinite(distance_km) and distance_km > 0:
                    distances.append(distance_km)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue

    if distances:
        return float(pd.Series(distances).median())
    return _fallback_circuit_length_km(resolved_circuit_name)


def _derive_green_flag_pit_loss_seconds(
    laps: pd.DataFrame,
    fallback_seconds: float = 21.0,
) -> float:
    empirical_pit_lane_loss = _derive_empirical_pit_lane_loss_seconds(laps)
    if (
        laps is None
        or laps.empty
        or "PitInTime" not in laps.columns
        or "PitOutTime" not in laps.columns
        or "LapTime" not in laps.columns
        or "LapNumber" not in laps.columns
    ):
        return (
            empirical_pit_lane_loss
            if empirical_pit_lane_loss is not None
            else float(fallback_seconds)
        )

    ordered = laps.copy()
    if "DriverNumber" in ordered.columns:
        ordered["DriverNumber"] = ordered["DriverNumber"].astype(str)
    ordered["LapNumber"] = pd.to_numeric(ordered.get("LapNumber"), errors="coerce")
    ordered["_lap_time_seconds"] = pd.to_timedelta(ordered["LapTime"], errors="coerce").dt.total_seconds()
    elapsed_losses: list[float] = []
    group_column = "DriverNumber" if "DriverNumber" in ordered.columns else None
    groups = ordered.groupby(group_column, sort=False) if group_column else [(None, ordered)]
    for _, driver_laps in groups:
        driver_laps = driver_laps.sort_values("LapNumber", kind="mergesort")
        clean_laps = driver_laps[
            driver_laps["PitInTime"].isna()
            & driver_laps["PitOutTime"].isna()
            & driver_laps["_lap_time_seconds"].between(45.0, 180.0)
        ]
        pit_in_rows = driver_laps[driver_laps["PitInTime"].notna()]
        for _, pit_in_row in pit_in_rows.iterrows():
            if _normalize_track_status(pit_in_row.get("TrackStatus")) != "GREEN":
                continue
            pit_in_lap = int(pit_in_row["LapNumber"])
            pit_in_lap_time = float(pit_in_row["_lap_time_seconds"]) if pd.notna(pit_in_row["_lap_time_seconds"]) else None
            if pit_in_lap_time is None or not 45.0 <= pit_in_lap_time <= 180.0:
                continue
            next_pit_out = driver_laps[
                (driver_laps["LapNumber"] >= pit_in_row["LapNumber"])
                & driver_laps["PitOutTime"].notna()
            ]
            for _, pit_out_row in next_pit_out.iterrows():
                if _normalize_track_status(pit_out_row.get("TrackStatus")) != "GREEN":
                    continue
                pit_out_lap_time = float(pit_out_row["_lap_time_seconds"]) if pd.notna(pit_out_row["_lap_time_seconds"]) else None
                if pit_out_lap_time is None or not 45.0 <= pit_out_lap_time <= 180.0:
                    continue

                pit_out_lap = int(pit_out_row["LapNumber"])
                reference_laps = clean_laps[
                    clean_laps["LapNumber"].between(pit_in_lap - 3, pit_out_lap + 3)
                ]["_lap_time_seconds"]
                if reference_laps.empty:
                    reference_laps = clean_laps["_lap_time_seconds"]
                if reference_laps.empty:
                    break
                clean_pace = float(reference_laps.median())
                pit_loss = pit_in_lap_time + pit_out_lap_time - (2.0 * clean_pace)
                if 10.0 <= pit_loss <= 60.0:
                    elapsed_losses.append(pit_loss)
                break

    derived_loss = (
        float(pd.Series(elapsed_losses).median())
        if len(elapsed_losses) >= 3
        else float(fallback_seconds)
    )
    return (
        empirical_pit_lane_loss
        if empirical_pit_lane_loss is not None
        else derived_loss
    )


def _derive_empirical_pit_lane_loss_seconds(
    laps: pd.DataFrame | None,
) -> float | None:
    """Estimate normal pit-lane loss from this race's non-neutralized stops."""
    required_columns = {"PitInTime", "PitOutTime", "LapNumber"}
    if laps is None or laps.empty or not required_columns.issubset(laps.columns):
        return None

    ordered = laps.copy()
    if "DriverNumber" in ordered.columns:
        ordered["DriverNumber"] = ordered["DriverNumber"].astype(str)
    ordered["LapNumber"] = pd.to_numeric(ordered["LapNumber"], errors="coerce")
    group_column = "DriverNumber" if "DriverNumber" in ordered.columns else None
    groups = ordered.groupby(group_column, sort=False) if group_column else [(None, ordered)]
    durations: list[float] = []
    for _, driver_laps in groups:
        driver_laps = driver_laps.sort_values("LapNumber", kind="mergesort")
        for _, pit_in_row in driver_laps[driver_laps["PitInTime"].notna()].iterrows():
            if _normalize_track_status(pit_in_row.get("TrackStatus")) in {
                "SC",
                "VSC",
                "RED_FLAG",
            }:
                continue
            pit_lap_value = pd.to_numeric(pit_in_row.get("LapNumber"), errors="coerce")
            if pd.isna(pit_lap_value):
                continue
            pit_lap = float(pit_lap_value)
            pit_out_rows = driver_laps[
                (driver_laps["LapNumber"] >= pit_lap)
                & driver_laps["PitOutTime"].notna()
            ]
            if pit_out_rows.empty:
                continue
            pit_out_row = pit_out_rows.iloc[0]
            if _normalize_track_status(pit_out_row.get("TrackStatus")) in {
                "SC",
                "VSC",
                "RED_FLAG",
            }:
                continue
            pit_in_seconds = _pit_duration_seconds(pit_in_row.get("PitInTime"))
            pit_out_seconds = _pit_duration_seconds(pit_out_row.get("PitOutTime"))
            if pit_in_seconds is None or pit_out_seconds is None:
                continue
            duration = pit_out_seconds - pit_in_seconds
            if 10.0 <= duration <= 60.0:
                durations.append(duration)

    if len(durations) < 3:
        return None
    return float(pd.Series(durations).quantile(0.5))


def process_completed_race(
    year: int,
    round_or_gp: str | int,
    target_driver_number: int | None = None,
    target_driver_code: str | None = None,
    load_telemetry: bool = True,
) -> dict[str, Any]:
    """Load a finished race from FastF1, fit degradation models, and return model metadata."""
    _enable_fastf1_cache()

    if isinstance(round_or_gp, int):
        race_key = round_or_gp
    else:
        race_key = str(round_or_gp).strip()

    try:
        session = fastf1.get_session(year, _normalize_session_race_identifier(race_key), "R")
        session.load(telemetry=load_telemetry, laps=True, weather=True, messages=False)
    except Exception as exc:
        raise ValueError(
            "No completed race telemetry found for this session."
        ) from exc

    session_laps = getattr(session, "laps", None)
    session_results = getattr(session, "results", None)
    if session_laps is None or session_laps.empty or session_results is None or session_results.empty:
        raise ValueError("No completed race telemetry found for this session.")

    event = getattr(session, "event", None)
    event_name = event.get("EventName") if event is not None and hasattr(event, "get") else None
    circuit_name = str(event_name or race_key)
    lap_length_km = (
        _derive_lap_length_km(session, circuit_name)
        if load_telemetry
        else _fallback_circuit_length_km(circuit_name)
    )
    green_flag_pit_loss_seconds = _derive_green_flag_pit_loss_seconds(
        session.laps,
        _fallback_green_flag_pit_loss_seconds(circuit_name),
    )

    if target_driver_code:
        driver_code_column = "Abbreviation" if "Abbreviation" in session.results.columns else "Code"
        matching_rows = session.results[
            session.results[driver_code_column].astype(str).str.upper() == target_driver_code.strip().upper()
        ]
        if matching_rows.empty:
            raise ValueError(f"Driver code {target_driver_code!r} was not found in {year} {circuit_name}.")
        target_driver_number = int(matching_rows.iloc[0]["DriverNumber"])

    if "DriverNumber" in session.laps.columns:
        session.laps["DriverNumber"] = session.laps["DriverNumber"].astype(str)
    if "DriverNumber" in session.results.columns:
        session.results["DriverNumber"] = session.results["DriverNumber"].astype(str)

    quick_laps = session.laps.pick_quicklaps().copy()
    if quick_laps.empty:
        raise ValueError("No completed race telemetry found for this session.")

    quick_laps["Compound"] = quick_laps["Compound"].map(_normalize_compound)
    quick_laps = quick_laps[quick_laps["Compound"].isin({"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"})].copy()

    if "IsAccurate" in quick_laps.columns:
        quick_laps = quick_laps[quick_laps["IsAccurate"].fillna(True)]

    if "TrackStatus" in quick_laps.columns:
        track_status_mask = ~quick_laps["TrackStatus"].astype(str).str.upper().isin({"VSC", "SC", "YELLOW"})
        quick_laps = quick_laps[track_status_mask].copy()

    if quick_laps.empty:
        quick_laps = session.laps.pick_quicklaps().copy()
        quick_laps["Compound"] = quick_laps["Compound"].map(_normalize_compound)
        quick_laps = quick_laps[quick_laps["Compound"].isin({"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"})].copy()

    quick_laps["LapTime"] = pd.to_timedelta(quick_laps["LapTime"])
    quick_laps["LapTimeSeconds"] = quick_laps["LapTime"].dt.total_seconds()
    quick_laps["LapNumber"] = pd.to_numeric(quick_laps["LapNumber"], errors="coerce")
    inferred_age_keys = [column for column in ("DriverNumber", "Stint") if column in quick_laps.columns]
    if inferred_age_keys:
        ordered_laps = quick_laps.sort_values([*inferred_age_keys, "LapNumber"])
        inferred_tyre_age = ordered_laps.groupby(inferred_age_keys, dropna=False, sort=False).cumcount()
    else:
        inferred_tyre_age = pd.Series(range(len(quick_laps)), index=quick_laps.index)

    if "TyreLife" in quick_laps.columns:
        quick_laps["TyreAge"] = (pd.to_numeric(quick_laps["TyreLife"], errors="coerce") - 1).clip(lower=0)
        quick_laps["TyreAge"] = quick_laps["TyreAge"].fillna(inferred_tyre_age)
    else:
        quick_laps["TyreAge"] = inferred_tyre_age

    total_race_laps = int(session.total_laps or quick_laps["LapNumber"].max())
    compound_config = get_compound_config(total_race_laps, lap_length_km, circuit_name)
    calibrated_physics = calibrate_session_physics(
        session,
        {
            "year": year,
            "grand_prix": circuit_name,
            "event_name": circuit_name,
            "circuit": circuit_name,
            "lap_length_km": lap_length_km,
            "total_laps": total_race_laps,
            "wear_multiplier": float(CIRCUIT_DATABASE.get(circuit_name, {}).get("soft_deg_scale", 1.0)),
        },
        compound_config,
    )
    midpoint_lap = (total_race_laps + 1) / 2
    quick_laps["FuelCorrectedLapTimeSeconds"] = quick_laps["LapTimeSeconds"] + (quick_laps["LapNumber"] - midpoint_lap) * 0.06

    expected_degradation = quick_laps["Compound"].map({
        compound: sum(COMPOUND_DEGRADATION_RANGES_PER_KM[compound]) / 2 * lap_length_km
        for compound in COMPOUND_DEGRADATION_RANGES_PER_KM
    })
    representative_base_pace = float(
        (quick_laps["FuelCorrectedLapTimeSeconds"] - expected_degradation * quick_laps["TyreAge"]).median()
    )
    compound_base_offsets = {
        "SOFT": -0.7,
        "MEDIUM": 0.0,
        "HARD": 1.0,
        "INTERMEDIATE": 4.0,
        "WET": 9.0,
    }

    compound_models: dict[str, dict[str, float]] = {}
    for compound in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
        compound_laps = quick_laps[quick_laps["Compound"] == compound].copy()
        compound_models[compound] = _fit_compound_model(
            compound_laps,
            fallback_base_pace=representative_base_pace + compound_base_offsets[compound],
            compound_name=compound,
            lap_length_km=lap_length_km,
        )

    target_driver_number_final, target_total_time_seconds, target_driver = _resolve_driver_total_time_seconds(
        session,
        target_driver_number,
    )

    winner_row = session.results.iloc[0]
    winner_total_time_value = winner_row.get("TotalTime")
    if winner_total_time_value is None or pd.isna(winner_total_time_value):
        winner_total_time_value = winner_row.get("Time")
    winner_total_time_seconds = _seconds_from_value(winner_total_time_value) or 0.0

    if target_total_time_seconds is None:
        target_total_time_seconds = winner_total_time_seconds

    driver_team_lookup: dict[str, str] = {}
    for _, result_row in session.results.iterrows():
        driver_number = result_row.get("DriverNumber")
        if driver_number is None or pd.isna(driver_number):
            continue
        team_name = result_row.get("TeamName") or result_row.get("Team") or "Official Team"
        driver_team_lookup[str(int(driver_number))] = str(team_name).strip() or "Official Team"

    total_race_laps = int(session.total_laps or int(quick_laps["LapNumber"].max()))
    race_event_ranges = _extract_race_event_ranges(session.laps.copy())
    track_status_by_lap = _build_track_status_by_lap(session.laps.copy(), total_race_laps)
    driver_map = _build_driver_map(session.results.copy(), total_race_laps)
    for driver_key, driver_value in driver_map.items():
        driver_value["team_name"] = driver_team_lookup.get(str(driver_key), driver_value.get("team_name", "Official Team"))
    race_summary = _build_driver_race_summary(
        session.results.copy(),
        session.laps.copy(),
        total_race_laps,
        normal_pit_loss_seconds=green_flag_pit_loss_seconds or 0.0,
    )
    target_summary = next(
        (driver for driver in race_summary if int(driver.get("driver_number", -1)) == int(target_driver_number_final or -1)),
        race_summary[0] if race_summary else {},
    )
    if target_summary:
        target_total_time_seconds = float(target_summary.get("driver_clean_race_time_seconds") or target_total_time_seconds or winner_total_time_seconds)
    weather = getattr(session, "weather_data", None)
    weather_summary = {}
    if weather is not None and not weather.empty:
        weather_summary = {
            "air_temp_c": float(weather["AirTemp"].mean()) if "AirTemp" in weather.columns else None,
            "track_temp_c": float(weather["TrackTemp"].mean()) if "TrackTemp" in weather.columns else None,
            "humidity_pct": float(weather["Humidity"].mean()) if "Humidity" in weather.columns else None,
            "pressure_hpa": float(weather["Pressure"].mean()) if "Pressure" in weather.columns else None,
            "rainfall": bool(weather["Rainfall"].fillna(False).astype(bool).any()) if "Rainfall" in weather.columns else False,
        }

    surface_state = _build_surface_state(session.laps.copy(), weather, total_race_laps)

    driver_laps = session.laps[session.laps["DriverNumber"] == str(target_driver_number_final)].copy() if target_driver_number_final is not None else session.laps.copy()
    if not driver_laps.empty:
        driver_laps["Compound"] = driver_laps["Compound"].map(_normalize_compound).fillna("UNKNOWN")
        driver_laps["Compound"] = driver_laps["Compound"].str.upper()
        for sector_column in ["Sector1Time", "Sector2Time", "Sector3Time"]:
            if sector_column in driver_laps.columns:
                driver_laps[sector_column] = driver_laps[sector_column].map(clean_sector_time)

    driver_lap_baselines: dict[str, list[dict[str, Any]]] = {}
    if "DriverNumber" in session.laps.columns:
        for driver_number, group in session.laps.groupby("DriverNumber", sort=False):
            normalized_laps = group.copy()
            if "Compound" in normalized_laps.columns:
                normalized_laps["Compound"] = normalized_laps["Compound"].map(_normalize_compound)
            driver_lap_baselines[str(driver_number)] = _extract_driver_lap_baseline(normalized_laps, total_race_laps)
    field_actual_times = {
        str(entry["driver_number"]): float(entry["total_time_seconds"])
        for entry in race_summary
        if entry.get("driver_number") is not None
        and entry.get("total_time_seconds") is not None
        and not entry.get("is_dnf")
    }
    field_cum_times_by_lap = build_field_cum_times_by_lap(
        driver_lap_baselines,
        total_race_laps,
        field_actual_times,
        target_driver_number_final,
        {
            str(entry["driver_number"]): int(entry["laps_completed"])
            for entry in race_summary
            if entry.get("driver_number") is not None and entry.get("laps_completed") is not None
        },
    )
    rival_traffic_data = build_rival_traffic_data(
        driver_lap_baselines,
        {
            str(driver_number): str(driver.get("driver_name") or driver_number)
            for driver_number, driver in driver_map.items()
        },
        total_race_laps,
        field_actual_times,
        target_driver_number_final,
        {
            str(entry["driver_number"]): int(
                entry["laps_completed"]
                if entry.get("laps_completed") is not None
                else entry["dnf_lap"]
                if entry.get("dnf_lap") is not None
                else total_race_laps
            )
            for entry in race_summary
            if entry.get("driver_number") is not None
        },
    )

    actual_strategy = _extract_driver_actual_strategy(driver_laps) if not driver_laps.empty else []
    sector_profiles = _compute_compound_sector_profiles(driver_laps) if not driver_laps.empty else {}

    target_team_name = "Official Team"
    if target_driver_number_final is not None:
        target_team_name = driver_team_lookup.get(str(target_driver_number_final), "Official Team")
    else:
        winner_driver_number = int(winner_row["DriverNumber"])
        target_team_name = driver_team_lookup.get(str(winner_driver_number), "Official Team")

    return {
        "circuit": circuit_name,
        "lap_length_km": float(lap_length_km),
        "green_flag_pit_loss_seconds": green_flag_pit_loss_seconds,
        "total_laps": int(session.total_laps or int(quick_laps["LapNumber"].max())),
        "total_distance_km": float(int(session.total_laps or int(quick_laps["LapNumber"].max())) * lap_length_km),
        "target_driver": str(target_driver or f"Driver {target_driver_number_final}" if target_driver_number_final is not None else "Winner"),
        "target_driver_number": target_driver_number_final,
        "target_driver_is_dnf": bool(target_summary.get("is_dnf", False)),
        "target_driver_dnf_lap": target_summary.get("dnf_lap"),
        "team_name": target_team_name,
        "actual_total_time_seconds": float(winner_total_time_seconds),
        "target_driver_total_time_seconds": float(target_total_time_seconds),
        "compound_models": compound_models,
        "calibrated_physics": calibrated_physics,
        "drivers": driver_map,
        "safety_car_laps": race_event_ranges["safety_car_laps"],
        "yellow_flag_laps": race_event_ranges["yellow_flag_laps"],
        "vsc_laps": race_event_ranges["vsc_laps"],
        "red_flag_laps": race_event_ranges["red_flag_laps"],
        "flag_events": _extract_flag_events(session.laps.copy()),
        "driver_actual_strategy": actual_strategy,
        "driver_lap_baselines": driver_lap_baselines,
        "driver_lap_baseline": driver_lap_baselines.get(str(target_driver_number_final), []),
        "field_cum_times_by_lap": field_cum_times_by_lap,
        "field_cum_times_target_driver_number": target_driver_number_final,
        "rival_traffic_data": rival_traffic_data,
        "rival_traffic_target_driver_number": target_driver_number_final,
        "compound_sector_profiles": sector_profiles,
        "race_summary": race_summary,
        "baseline_classification": _build_race_classification(session.results.copy(), session.laps.copy(), total_race_laps),
        "race_flags": [
            {"type": "SAFETY_CAR", "lap_start": int(start), "lap_end": int(end)}
            for start, end in race_event_ranges["safety_car_laps"]
        ] + [
            {"type": "YELLOW_FLAG", "lap_start": int(start), "lap_end": int(end)}
            for start, end in race_event_ranges["yellow_flag_laps"]
        ] + [
            {"type": "VSC", "lap_start": int(start), "lap_end": int(end)}
            for start, end in race_event_ranges["vsc_laps"]
        ] + [
            {"type": "RED_FLAG", "lap_start": int(start), "lap_end": int(end)}
            for start, end in race_event_ranges["red_flag_laps"]
        ],
        "weather_summary": weather_summary,
        "surface_state": surface_state,
        "track_status_by_lap": track_status_by_lap,
        "winner_driver_number": int(winner_row["DriverNumber"]),
        "winner_total_time_seconds": float(winner_total_time_seconds),
        "_fastf1_session": session,
    }
