from __future__ import annotations

COMPOUND_CONFIG: dict[str, dict[str, float | int | str]] = {
    "SOFT": {
        "min_laps": 12,
        "recommended_max_laps": 18,
        "max_useful_life": 22,
        "cliff_lap": 18,
        "color": "#EF4444",
    },
    "MEDIUM": {
        "min_laps": 18,
        "recommended_max_laps": 28,
        "max_useful_life": 32,
        "cliff_lap": 32,
        "color": "#FACC15",
    },
    "HARD": {
        "min_laps": 26,
        "recommended_max_laps": 40,
        "max_useful_life": 48,
        "cliff_lap": 46,
        "color": "#F8FAFC",
    },
    "INTERMEDIATE": {
        "min_laps": 12,
        "recommended_max_laps": 28,
        "max_useful_life": 32,
        "cliff_lap": 30,
        "color": "#22C55E",
    },
    "WET": {
        "min_laps": 12,
        "recommended_max_laps": 35,
        "max_useful_life": 40,
        "cliff_lap": 38,
        "color": "#3B82F6",
    },
}

DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
RAIN_COMPOUNDS = {"INTERMEDIATE", "WET"}
ALL_COMPOUNDS = tuple(COMPOUND_CONFIG)


def get_compound_config(total_laps: int, lap_length_km: float | None, circuit_name: str | None = None) -> dict[str, dict[str, float | int | str]]:
    windows = get_tyre_windows(total_laps, lap_length_km, circuit_name)
    result: dict[str, dict[str, float | int | str]] = {}
    for compound, profile in COMPOUND_CONFIG.items():
        life = windows[compound]
        result[compound] = {
            **profile,
            "min_laps": life["min_laps"],
            "recommended_max_laps": life["recommended_max_laps"],
            "max_useful_life": life["max_useful_life"],
            "cliff_lap": life["cliff_lap"],
        }
    return result


def get_tyre_windows(total_laps: int, lap_length_km: float | None, circuit_name: str | None = None) -> dict[str, dict[str, int]]:
    lap_length = float(lap_length_km or 5.4)
    abrasive_scale = max(0.82, min(1.32, lap_length / 5.4))
    lap_scale = max(0.9, min(1.2, float(total_laps or 58) / 58.0))
    normalized_circuit = str(circuit_name or "").lower()
    windows: dict[str, dict[str, int]] = {}

    for compound, profile in COMPOUND_CONFIG.items():
        scale = abrasive_scale * lap_scale
        if compound == "SOFT" and "monza" in normalized_circuit:
            scale *= 1.25
        windows[compound] = {
            "min_laps": max(8, int(round(float(profile["min_laps"]) * scale))),
            "recommended_max_laps": max(12, int(round(float(profile["recommended_max_laps"]) * scale))),
            "cliff_lap": max(16, int(round(float(profile["cliff_lap"]) * scale))),
            "max_useful_life": max(16, int(round(float(profile["max_useful_life"]) * scale))),
        }
    return windows
