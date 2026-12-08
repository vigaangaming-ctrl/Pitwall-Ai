from __future__ import annotations

import argparse
import math
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from supabase import Client, create_client

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from engine.post_race_pipeline import process_completed_race
from engine.session_cache import normalize_race_key
from engine.supabase_config import normalize_supabase_url


def _json_safe(value: Any) -> Any:
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat() if not pd.isna(value) else None
    if isinstance(value, pd.Timedelta):
        return value.total_seconds() if not pd.isna(value) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value


def _driver_roster(session: Any) -> list[dict[str, str]]:
    results = getattr(session, "results", None)
    if results is None or results.empty:
        return []
    if "Position" in results.columns:
        results = results.sort_values("Position", kind="mergesort", na_position="last")

    roster = []
    for _, row in results.iterrows():
        code = row.get("Abbreviation") or row.get("Code")
        number = row.get("DriverNumber")
        if code is None or pd.isna(code) or number is None or pd.isna(number):
            continue
        full_name = row.get("FullName") or row.get("Name") or code
        roster.append({
            "code": str(code).strip(),
            "name": str(full_name).strip(),
            "team": str(row.get("TeamName") or row.get("Team") or "").strip(),
            "number": str(number).strip(),
        })
    return roster


def _get_supabase_client() -> Client:
    load_dotenv(REPOSITORY_ROOT / ".env")
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Missing Supabase configuration: set SUPABASE_URL and "
            "SUPABASE_SERVICE_ROLE_KEY (or SUPABASE_KEY) in .env."
        )
    return create_client(normalize_supabase_url(url), key)


def _event_name_from_cache_directory(event_directory: Path) -> str:
    name = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", event_directory.name)
    return name.replace("_", " ").strip()


def _upsert_race(client: Client, year: int, round_number: int, model: dict[str, Any]) -> str:
    race_row = {
        "round_number": round_number,
        "season": year,
        "circuit_name": str(model["circuit"]),
        "total_laps": int(model["total_laps"]),
        "pit_loss_green_ms": int(round(float(model.get("green_flag_pit_loss_seconds") or 22.5) * 1000)),
        "pit_loss_sc_ms": 12000,
        "status": "COMPLETED",
    }
    existing = (
        client.table("races")
        .select("id")
        .eq("season", year)
        .eq("round_number", round_number)
        .limit(1)
        .execute()
    )
    rows = getattr(existing, "data", None) or []
    if rows:
        race_id = rows[0]["id"]
        client.table("races").update(race_row).eq("id", race_id).execute()
        return str(race_id)

    inserted = client.table("races").insert(race_row).execute()
    rows = getattr(inserted, "data", None) or []
    if not rows or not rows[0].get("id"):
        raise RuntimeError("Supabase insert into races returned no row id.")
    return str(rows[0]["id"])


def ingest_race(client: Client, year: int, race: str) -> dict[str, Any]:
    model = process_completed_race(year=year, round_or_gp=race, load_telemetry=False)
    session = model.pop("_fastf1_session", None)
    event = getattr(session, "event", None)
    event_name_value = event.get("EventName") if event is not None and hasattr(event, "get") else None
    event_name = str(event_name_value or model.get("circuit") or race)
    round_value = event.get("RoundNumber") if event is not None and hasattr(event, "get") else None
    if round_value is None or pd.isna(round_value) or int(round_value) <= 0:
        raise ValueError(f"FastF1 did not provide a valid championship round for {year} {event_name}.")
    round_number = int(round_value)

    model["driver_roster"] = _driver_roster(session)
    race_id = _upsert_race(client, year, round_number, model)
    cache_row = {
        "race_id": race_id,
        "season": year,
        "round_number": round_number,
        "grand_prix": event_name,
        "race_key": normalize_race_key(event_name),
        "country": str(event.get("Country")) if event is not None and hasattr(event, "get") and event.get("Country") is not None else None,
        "session_type": "R",
        "session_data": _json_safe(model),
    }
    client.table("race_sessions").upsert(
        cache_row,
        on_conflict="season,round_number",
    ).execute()
    return {
        "year": year,
        "race": event_name,
        "round": round_number,
        "drivers": len(model["driver_roster"]),
    }


def _cached_races(cache_directory: Path) -> list[tuple[int, str]]:
    races: list[tuple[int, str]] = []
    for year_directory in sorted(cache_directory.iterdir()):
        if not year_directory.is_dir() or not year_directory.name.isdigit():
            continue
        year = int(year_directory.name)
        for event_directory in sorted(year_directory.iterdir()):
            if not event_directory.is_dir():
                continue
            race_sessions = [
                session_directory
                for session_directory in event_directory.iterdir()
                if session_directory.is_dir()
                and session_directory.name.endswith("_Race")
                and (session_directory / "session_info.ff1pkl").is_file()
            ]
            if race_sessions:
                races.append((year, _event_name_from_cache_directory(event_directory)))
    return races


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest completed FastF1 race sessions into Supabase."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-cache", action="store_true", help="ingest race sessions found in local f1_cache/")
    mode.add_argument("--year", type=int, help="season year for a single race")
    parser.add_argument("--race", help='race name, e.g. "Bahrain Grand Prix"')
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.from_cache and args.race:
        parser.error("--race can only be used with --year.")
    if not args.from_cache and not args.race:
        parser.error("--year requires --race.")

    cache_directory = REPOSITORY_ROOT / "f1_cache"
    if args.from_cache and not cache_directory.is_dir():
        parser.error(f"Local FastF1 cache directory not found: {cache_directory}")

    try:
        client = _get_supabase_client()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    races = _cached_races(cache_directory) if args.from_cache else [(args.year, args.race)]
    if not races:
        print(f"No cached race sessions found in {cache_directory}.")
        return 0

    failures = 0
    for year, race in races:
        try:
            result = ingest_race(client, year, race)
            print(
                "Uploaded {year} {race} (Round {round}, {drivers} drivers).".format(**result)
            )
        except Exception as exc:
            failures += 1
            print(f"ERROR {year} {race}: {exc}", file=sys.stderr)

    print(f"Finished: {len(races) - failures} uploaded, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
