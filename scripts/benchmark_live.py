from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://pitwall-ai-api.onrender.com"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "live_audit.md"
VALID_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the live Pitwall AI backend across ingested races."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Backend base URL (default: {DEFAULT_BASE_URL})",
    )
    return parser.parse_args()


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout_seconds: float = 300.0,
) -> tuple[int, float, dict[str, Any] | list[Any] | None, str | None]:
    url = f"{base_url.rstrip('/')}{path}"
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(url, data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            status = int(response.status)
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        status = int(exc.code)
        body = exc.read().decode("utf-8", errors="replace")
    except (URLError, TimeoutError, OSError) as exc:
        elapsed = (time.perf_counter() - started) * 1000.0
        return 0, elapsed, None, f"Network error: {type(exc).__name__}: {exc}"
    elapsed = (time.perf_counter() - started) * 1000.0

    try:
        parsed = json.loads(
            body,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"Non-finite JSON value: {value}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        return status, elapsed, None, f"Invalid JSON response: {exc}; body={body[:2000]}"
    if not isinstance(parsed, (dict, list)):
        return status, elapsed, None, f"Unexpected JSON root type: {type(parsed).__name__}"
    return status, elapsed, parsed, None


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def find_nonfinite_or_nan(value: Any, path: str = "$") -> str | None:
    if isinstance(value, float):
        return f"{path} is non-finite ({value!r})" if not math.isfinite(value) else None
    if isinstance(value, dict):
        for key, item in value.items():
            error = find_nonfinite_or_nan(item, f"{path}.{key}")
            if error:
                return error
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            error = find_nonfinite_or_nan(item, f"{path}[{index}]")
            if error:
                return error
    return None


def load_available_races(base_url: str) -> tuple[list[dict[str, Any]], list[str]]:
    races: list[dict[str, Any]] = []
    errors: list[str] = []
    seen: set[tuple[int, str]] = set()

    for year in range(2024, 2027):
        status, elapsed, payload, request_error = http_json(
            base_url,
            "GET",
            f"/api/sessions/available?year={year}",
        )
        if request_error:
            errors.append(f"{year}: available-sessions request failed ({elapsed:.1f} ms): {request_error}")
            continue
        if status != 200:
            detail = payload if isinstance(payload, dict) else payload
            errors.append(
                f"{year}: available-sessions HTTP {status}; "
                f"latency={elapsed:.1f} ms; body={json.dumps(detail, ensure_ascii=False)[:2000]}"
            )
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("races"), list):
            errors.append(f"{year}: available-sessions returned malformed payload")
            continue
        for race in payload["races"]:
            if not isinstance(race, dict):
                continue
            grand_prix = str(race.get("grand_prix") or "").strip()
            if not grand_prix:
                continue
            key = (year, grand_prix)
            if key not in seen:
                seen.add(key)
                races.append({"year": year, "grand_prix": grand_prix, "round": race.get("round")})
    return races, errors


def validate_loaded_session(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    total_laps = finite_number(payload.get("total_laps"))
    if total_laps is None or total_laps <= 0:
        errors.append(f"total_laps must be > 0; got {payload.get('total_laps')!r}")

    drivers = payload.get("drivers")
    if not isinstance(drivers, dict) or not drivers:
        errors.append("drivers must be a non-empty object")

    circuit = payload.get("circuit")
    race_name = payload.get("race_name")
    if not isinstance(circuit, str) or not circuit.strip():
        errors.append("circuit is missing or empty")
    if race_name is not None and (not isinstance(race_name, str) or not race_name.strip()):
        errors.append("race_name is present but empty")

    race_summary = payload.get("race_summary")
    if not isinstance(race_summary, list):
        errors.append("race_summary must be a list")
    elif not race_summary:
        errors.append("race_summary must be non-empty")

    nonfinite = find_nonfinite_or_nan(payload)
    if nonfinite:
        errors.append(f"Broken/NaN field: {nonfinite}")
    return errors


def extract_historical_strategy(
    summary: dict[str, Any],
    total_laps: int,
) -> tuple[int, str, list[dict[str, Any]]] | tuple[None, str, list[dict[str, Any]]]:
    driver_number = finite_number(summary.get("driver_number"))
    if driver_number is None:
        return None, "Missing driver_number", []
    strategy = summary.get("strategy") or {}
    if not isinstance(strategy, dict):
        return None, "Malformed strategy object", []

    stints = [
        stint for stint in (strategy.get("stints") or [])
        if isinstance(stint, dict)
    ]
    stops = [
        {"lap": int(stop["lap"]), "compound": str(stop["compound"]).upper()}
        for stop in (strategy.get("pit_stops") or [])
        if isinstance(stop, dict)
        and finite_number(stop.get("lap")) is not None
        and str(stop.get("compound", "")).upper() in VALID_COMPOUNDS
    ]

    compounds = [
        str(stint.get("compound", "")).upper()
        for stint in stints
        if str(stint.get("compound", "")).upper() in VALID_COMPOUNDS
    ]
    if not compounds and stops:
        compounds = [str(stops[0]["compound"])]
    if not compounds:
        compounds = ["MEDIUM"]
    starting_compound = compounds[0]

    if not stops and len(stints) > 1:
        stops = [
            {
                "lap": int(stints[index]["end_lap"]),
                "compound": str(stints[index + 1]["compound"]).upper(),
            }
            for index in range(len(stints) - 1)
            if finite_number(stints[index].get("end_lap")) is not None
            and str(stints[index + 1].get("compound", "")).upper() in VALID_COMPOUNDS
        ]

    valid_stops: list[dict[str, Any]] = []
    seen_laps: set[int] = set()
    for stop in sorted(stops, key=lambda item: item["lap"]):
        lap = stop["lap"]
        compound = stop["compound"]
        if 1 <= lap < total_laps and lap not in seen_laps:
            seen_laps.add(lap)
            valid_stops.append({"lap": lap, "compound": compound})

    if not valid_stops:
        return None, "Driver has no valid pit stops", []
    return int(driver_number), starting_compound, valid_stops


def select_highest_finisher_with_pit(
    race_summary: Iterable[dict[str, Any]],
    total_laps: int,
) -> tuple[dict[str, Any] | None, str | None]:
    candidates: list[tuple[int, dict[str, Any]]] = []
    for summary in race_summary:
        if not isinstance(summary, dict) or summary.get("is_dnf"):
            continue
        position = finite_number(summary.get("position"))
        if position is None:
            continue
        position_int = int(position)
        if position_int < 1:
            continue
        strategy = summary.get("strategy") or {}
        stop_count = len(strategy.get("pit_stops") or []) if isinstance(strategy, dict) else 0
        if stop_count == 0 and isinstance(strategy, dict):
            stop_count = max(len(strategy.get("stints") or []) - 1, 0)
        if stop_count > 0:
            candidates.append((position_int, summary))

    if not candidates:
        return None, "No classified finisher with at least 1 pit stop"
    candidates.sort(key=lambda item: item[0])
    summary = candidates[0][1]
    driver_number, starting_compound, stops = extract_historical_strategy(summary, total_laps)
    if driver_number is None:
        return None, starting_compound
    return {
        "summary": summary,
        "driver_number": driver_number,
        "starting_compound": starting_compound,
        "pit_stops": stops,
    }, None


def shift_one_stop(
    pit_stops: list[dict[str, Any]],
    total_laps: int,
) -> list[dict[str, Any]] | None:
    original_laps = {int(stop["lap"]) for stop in pit_stops}
    for stop in pit_stops:
        lap = int(stop["lap"])
        shifted_lap = min(lap + 2, total_laps - 1)
        if shifted_lap == lap:
            continue
        if shifted_lap not in original_laps:
            return [
                {"lap": shifted_lap if int(other["lap"]) == lap else int(other["lap"]),
                 "compound": str(other["compound"])}
                for other in pit_stops
            ]
    return None


def response_delta(payload: dict[str, Any]) -> float | None:
    for key in ("time_delta", "time_delta_seconds", "delta_seconds", "total_net_delta"):
        number = finite_number(payload.get(key))
        if number is not None:
            return number
    return None


def valid_position_distribution(payload: dict[str, Any]) -> tuple[bool, str]:
    distribution = payload.get("position_distribution")
    if not isinstance(distribution, dict) or not distribution:
        return False, "position_distribution is missing or empty"

    total = 0.0
    for key, value in distribution.items():
        if not isinstance(key, str) or not key.startswith("P"):
            return False, f"Invalid position key: {key!r}"
        number = finite_number(value)
        if number is None:
            return False, f"Position probability {key} is not finite"
        if number < 0.0 or number > 1.0:
            return False, f"Position probability {key} is outside [0, 1]"
        total += number
    if not math.isclose(total, 1.0, rel_tol=0.01, abs_tol=0.01):
        return False, f"Position probabilities sum to {total:.6f}, not 1.0"
    return True, ""


def md_code(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_report(
    base_url: str,
    results: list[dict[str, Any]],
    discovery_errors: list[str],
) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(1 for row in results if row["status"] == "PASS")
    failed = len(results) - passed

    lines = [
        "# Live Backend Audit",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Base URL: `{base_url}`",
        f"- Races audited: {len(results)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        "",
        "## Summary",
        "",
        "| Season | Grand Prix | Load ms | Sim ms | Zero-Delta | Status |",
        "|---|---|---:|---:|---|---|",
    ]

    for row in results:
        zero_delta = row["zero_delta"]
        lines.append(
            f"| {row['season']} | {md_code(row['grand_prix'])} | "
            f"{row['load_ms']:.1f} | {row['sim_ms']:.1f} | "
            f"{md_code(zero_delta)} | {row['status']} |"
        )

    if discovery_errors:
        lines.extend(["", "## Discovery Errors", ""])
        for error in discovery_errors:
            lines.append(f"- {error}")

    lines.extend(["", "## Race Details", ""])
    for row in results:
        lines.extend([
            f"### {row['season']} - {row['grand_prix']}",
            "",
            f"- Load HTTP: {row['load_status']}",
            f"- Load latency: {row['load_ms']:.1f} ms",
            f"- Selected driver: {row['driver']}",
            f"- Historical pit stops: `{json.dumps(row['historical_stops'], ensure_ascii=False)}`",
            f"- Zero-delta HTTP: {row['zero_status']}",
            f"- Zero-delta latency: {row['zero_ms']:.1f} ms",
            f"- Zero-delta: {row['zero_delta']}",
            f"- Counterfactual pit stops: `{json.dumps(row['counter_stops'], ensure_ascii=False)}`",
            f"- Counterfactual HTTP: {row['counter_status']}",
            f"- Counterfactual latency: {row['counter_ms']:.1f} ms",
            f"- Counterfactual time delta: {row['counter_delta']}",
            f"- Position distribution: `{json.dumps(row['position_distribution'], ensure_ascii=False)}`",
            f"- Status: **{row['status']}**",
            "",
        ])
        if row["errors"]:
            lines.append("Errors:")
            for error in row["errors"]:
                lines.append(f"- {error}")
        else:
            lines.append("Errors: none")
        lines.append("")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    races, discovery_errors = load_available_races(base_url)
    results: list[dict[str, Any]] = []

    print(
        f"{'Season':<6} | {'Grand Prix':<28} | {'Load ms':>8} | {'Sim ms':>8} | "
        f"{'Zero-Delta':<14} | Status"
    )
    print("-" * 6 + "-+-" + "-" * 28 + "-+-" + "-" * 8 + "-+-" + "-" * 8 + "-+-" + "-" * 14 + "-+-" + "-" * 6)

    for race in races:
        season = int(race["year"])
        grand_prix = str(race["grand_prix"])
        row: dict[str, Any] = {
            "season": season,
            "grand_prix": grand_prix,
            "load_status": 0,
            "load_ms": 0.0,
            "sim_ms": 0.0,
            "zero_status": 0,
            "zero_ms": 0.0,
            "zero_delta": "N/A",
            "counter_status": 0,
            "counter_ms": 0.0,
            "counter_delta": "N/A",
            "position_distribution": {},
            "driver": "N/A",
            "historical_stops": [],
            "counter_stops": [],
            "errors": [],
            "status": "FAIL",
        }

        status, load_ms, payload, request_error = http_json(
            base_url,
            "POST",
            "/api/sessions/load",
            {"year": season, "grand_prix": grand_prix},
        )
        row["load_status"] = status
        row["load_ms"] = load_ms
        if request_error:
            row["errors"].append(f"Load request failed: {request_error}")
        elif status != 200:
            body = json.dumps(payload, ensure_ascii=False) if payload is not None else "no JSON body"
            row["errors"].append(f"Load HTTP {status}: {body[:4000]}")
        elif not isinstance(payload, dict):
            row["errors"].append("Load returned a non-object JSON payload")
        else:
            load_errors = validate_loaded_session(payload)
            row["errors"].extend(load_errors)
            if not load_errors:
                total_laps = int(payload["total_laps"])
                race_summary = payload.get("race_summary") or []
                selected, select_error = select_highest_finisher_with_pit(
                    race_summary,
                    total_laps,
                )
                if select_error:
                    row["errors"].append(select_error)
                else:
                    assert selected is not None
                    driver_number = int(selected["driver_number"])
                    starting_compound = str(selected["starting_compound"])
                    historical_stops = selected["pit_stops"]
                    summary = selected["summary"]
                    row["driver"] = (
                        f"{summary.get('driver_name') or summary.get('code') or driver_number} "
                        f"(#{driver_number})"
                    )
                    row["historical_stops"] = historical_stops

                    zero_payload = {
                        "driver_number": driver_number,
                        "starting_compound": starting_compound,
                        "pit_stops": historical_stops,
                        "total_laps": total_laps,
                        "seed": 0,
                    }
                    zero_status, zero_ms, zero_response, zero_error = http_json(
                        base_url,
                        "POST",
                        "/api/simulate",
                        zero_payload,
                    )
                    row["zero_status"] = zero_status
                    row["zero_ms"] = zero_ms
                    if zero_error:
                        row["errors"].append(f"Zero-delta request failed: {zero_error}")
                    elif zero_status != 200:
                        body = json.dumps(zero_response, ensure_ascii=False) if zero_response is not None else "no JSON body"
                        row["errors"].append(f"Zero-delta HTTP {zero_status}: {body[:4000]}")
                    elif not isinstance(zero_response, dict):
                        row["errors"].append("Zero-delta returned a non-object JSON payload")
                    else:
                        zero_delta = response_delta(zero_response)
                        if zero_delta is None:
                            row["zero_delta"] = "N/A"
                            row["errors"].append("Zero-delta response has no finite time delta")
                        else:
                            row["zero_delta"] = f"{zero_delta:.3f}s"
                            if abs(zero_delta) > 0.1:
                                row["errors"].append(
                                    f"Zero-delta exceeds 0.1 s: abs({zero_delta:.6f})"
                                )

                    counter_stops = shift_one_stop(historical_stops, total_laps)
                    if counter_stops is None:
                        row["errors"].append(
                            "Could not shift a pit stop by +2 laps while preserving valid unique laps"
                        )
                    else:
                        row["counter_stops"] = counter_stops
                        counter_payload = {
                            "driver_number": driver_number,
                            "starting_compound": starting_compound,
                            "pit_stops": counter_stops,
                            "total_laps": total_laps,
                            "seed": 0,
                        }
                        counter_status, counter_ms, counter_response, counter_error = http_json(
                            base_url,
                            "POST",
                            "/api/simulate",
                            counter_payload,
                        )
                        row["counter_status"] = counter_status
                        row["counter_ms"] = counter_ms
                        if counter_error:
                            row["errors"].append(
                                f"Counterfactual request failed: {counter_error}"
                            )
                        elif counter_status != 200:
                            body = json.dumps(counter_response, ensure_ascii=False) if counter_response is not None else "no JSON body"
                            row["errors"].append(
                                f"Counterfactual HTTP {counter_status}: {body[:4000]}"
                            )
                        elif not isinstance(counter_response, dict):
                            row["errors"].append(
                                "Counterfactual returned a non-object JSON payload"
                            )
                        else:
                            counter_delta = response_delta(counter_response)
                            if counter_delta is None:
                                row["counter_delta"] = "N/A"
                                row["errors"].append(
                                    "Counterfactual response has no finite time delta"
                                )
                            else:
                                row["counter_delta"] = f"{counter_delta:.3f}s"
                            distribution_ok, distribution_error = valid_position_distribution(
                                counter_response
                            )
                            row["position_distribution"] = (
                                counter_response.get("position_distribution", {})
                            )
                            if not distribution_ok:
                                row["errors"].append(
                                    f"Invalid position probabilities: {distribution_error}"
                                )
                            nonfinite = find_nonfinite_or_nan(counter_response)
                            if nonfinite:
                                row["errors"].append(
                                    f"Counterfactual broken/NaN field: {nonfinite}"
                                )

        row["sim_ms"] = row["zero_ms"] + row["counter_ms"]
        if not row["errors"]:
            row["status"] = "PASS"

        print(
            f"{season:<6} | {grand_prix[:28]:<28} | {row['load_ms']:>8.1f} | "
            f"{row['sim_ms']:>8.1f} | {row['zero_delta']:>14} | {row['status']}"
        )
        results.append(row)

    write_report(base_url, results, discovery_errors)

    passed = sum(1 for row in results if row["status"] == "PASS")
    failed = len(results) - passed
    print("-" * 76)
    print(f"FINAL: {passed} PASS | {failed} FAIL | {len(results)} races")
    print(f"Report: {REPORT_PATH}")
    return 0 if failed == 0 and not discovery_errors else 1


if __name__ == "__main__":
    sys.exit(main())
