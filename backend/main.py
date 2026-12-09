from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
from datetime import datetime, timezone
from typing import Any

import fastf1
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from supabase import Client, create_client
from starlette.responses import JSONResponse

from backend.radio_synthesizer import generate_radio_message
from engine.post_race_pipeline import process_completed_race
from engine.session_cache import normalize_race_key
from engine.supabase_config import normalize_supabase_url
from engine.simulator import (
    build_field_cum_times_by_lap,
    build_rival_traffic_data,
    run_monte_carlo_simulation,
    _pit_loss_for_lap,
    simulate_race_strategy,
)
from engine.tyre_config import get_compound_config, get_tyre_windows

logger = logging.getLogger("pitwall_api")

load_dotenv()
os.makedirs("f1_cache", exist_ok=True)
fastf1.Cache.enable_cache("f1_cache")

ALLOWED_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY")
SUPABASE_USER_ID = os.getenv("SUPABASE_USER_ID")

supabase_client: Client | None = None


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _sanitize_json_value(value.tolist())
    if isinstance(value, np.generic):
        return _sanitize_json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {
            _sanitize_json_value(key): _sanitize_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json_value(item) for item in value]
    return value


def _get_supabase_client() -> Client | None:
    global supabase_client

    if supabase_client is not None:
        return supabase_client

    if not SUPABASE_URL or not SUPABASE_KEY:
        logger.warning("Supabase configuration is missing; set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY or SUPABASE_KEY in the environment.")
        return None

    try:
        supabase_client = create_client(
            normalize_supabase_url(SUPABASE_URL),
            SUPABASE_KEY,
        )
        return supabase_client
    except Exception:
        logger.exception("Failed to initialize Supabase client")
        return None


def _load_supabase_session_model(year: int, grand_prix: str) -> dict[str, Any] | None:
    client = _resolve_supabase_client()
    if client is None:
        return None

    try:
        response = (
            client.table("race_sessions")
            .select("session_data")
            .eq("season", year)
            .eq("race_key", normalize_race_key(grand_prix))
            .limit(1)
            .execute()
        )
    except Exception as exc:
        logger.exception("Supabase session lookup failed for %s %s", year, grand_prix)
        raise HTTPException(
            status_code=502,
            detail=f"Supabase session lookup failed: {exc}",
        ) from exc

    rows = getattr(response, "data", None) or []
    if not rows:
        return None

    model = rows[0].get("session_data")
    if isinstance(model, str):
        try:
            model = json.loads(model)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Supabase returned invalid session JSON: {exc}",
            ) from exc
    if not isinstance(model, dict):
        raise HTTPException(
            status_code=502,
            detail="Supabase returned a race session without a valid session_data object.",
        )
    return model


def _prepare_cached_session_model(
    cached_model: dict[str, Any],
    target_driver_number: int | None = None,
    target_driver_code: str | None = None,
) -> dict[str, Any]:
    model = copy.deepcopy(cached_model)
    if target_driver_number is None and not target_driver_code:
        return model

    requested_code = target_driver_code.strip().upper() if target_driver_code else None
    selected_summary = next(
        (
            entry for entry in model.get("race_summary", []) or []
            if (
                target_driver_number is not None
                and str(entry.get("driver_number")) == str(target_driver_number)
            )
            or (
                requested_code
                and str(entry.get("driver_name") or "").strip().upper() == requested_code
            )
        ),
        None,
    )
    if selected_summary is None:
        identifier = target_driver_code or target_driver_number
        raise HTTPException(
            status_code=404,
            detail=f"Driver {identifier} was not found in the cached race session.",
        )

    driver_number = int(selected_summary["driver_number"])
    driver = (model.get("drivers") or {}).get(str(driver_number), {})
    strategy = selected_summary.get("strategy") or {}
    model.update({
        "target_driver": str(
            selected_summary.get("driver_name")
            or driver.get("driver_name")
            or f"Driver {driver_number}"
        ),
        "target_driver_number": driver_number,
        "target_driver_is_dnf": bool(selected_summary.get("is_dnf", False)),
        "target_driver_dnf_lap": selected_summary.get("dnf_lap"),
        "target_driver_total_time_seconds": (
            selected_summary.get("driver_clean_race_time_seconds")
            or selected_summary.get("total_time_seconds")
        ),
        "team_name": driver.get("team_name", "Official Team"),
        "driver_actual_strategy": strategy.get("stints", []),
        "driver_lap_baseline": (model.get("driver_lap_baselines") or {}).get(
            str(driver_number), []
        ),
    })
    return model


class PitStop(BaseModel):
    lap: int = Field(..., ge=1)
    compound: str

    @field_validator("compound")
    @classmethod
    def validate_compound(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}:
            raise ValueError("Compound must be one of: SOFT, MEDIUM, HARD, INTERMEDIATE, WET")
        return normalized


class StrategySubmission(BaseModel):
    driver_number: int = Field(..., ge=1)
    starting_compound: str
    pit_stops: list[PitStop]
    total_laps: int | None = Field(default=None, ge=40, le=120)
    seed: int | None = Field(default=None, ge=0)
    year: int | None = Field(default=None, ge=2024)
    grand_prix: str | None = Field(default=None, min_length=2)

    @field_validator("starting_compound")
    @classmethod
    def validate_starting_compound(cls, value: str) -> str:
        normalized = value.upper()
        if normalized not in {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}:
            raise ValueError("Starting compound must be one of: SOFT, MEDIUM, HARD, INTERMEDIATE, WET")
        return normalized

    @field_validator("pit_stops")
    @classmethod
    def validate_pit_stops(cls, value: list[PitStop]) -> list[PitStop]:
        if not value:
            return value

        # Validate lap ordering and uniqueness of stop lap numbers.
        lap_numbers = [stop.lap for stop in value]
        if len(lap_numbers) != len(set(lap_numbers)):
            raise ValueError("Pit stop laps must be unique.")
        if sorted(lap_numbers) != lap_numbers:
            raise ValueError("Pit stop laps must be in ascending order.")

        return value

    @model_validator(mode="after")
    def validate_compounds(self):
        _validate_strategy_compound_rules(self.starting_compound, [stop.model_dump() for stop in self.pit_stops], is_wet_track=False)
        return self


class StrategySimulationResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    laps_in_traffic: int = 0
    overtakes_completed: int = 0
    overtakes_blocked: int = 0
    pit_rejoin_traffic_cars: int = 0
    dirty_air_loss_seconds: float = 0.0
    time_lost_in_traffic: float = 0.0


class RadioRequest(BaseModel):
    driver_number: int = Field(..., ge=1)
    time_delta_seconds: float
    blunder_avoided: bool = False
    simulation_context: dict[str, Any] = Field(default_factory=dict)


class SessionLoadRequest(BaseModel):
    year: int = Field(..., ge=2024)
    grand_prix: str = Field(..., min_length=2)
    target_driver_number: int | None = Field(default=None, ge=1)


def _normalize_race_identifier(race: str | int | None) -> str | int:
    if race is None:
        return "Monza"

    if isinstance(race, (int, float)):
        return int(race)

    normalized = str(race).strip()
    if not normalized:
        return "Monza"

    if normalized.isdigit():
        return int(normalized)

    slug = normalized.lower().replace("-", " ").replace("_", " ")
    alias_map = {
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
    return alias_map.get(" ".join(slug.split()), normalized)


ACTIVE_RACE_MODEL: dict[str, Any] | None = None
RACE_TIMING_MODEL_VERSION = 4


def _ensure_field_cum_times_by_lap(
    model: dict[str, Any],
    target_driver_number: int | str | None = None,
) -> None:
    """Backfill lap-indexed field timestamps for older or cached session payloads."""
    total_laps = int(model.get("total_laps") or 0)
    baselines = model.get("driver_lap_baselines") or {}
    if total_laps <= 0 or not baselines:
        model["field_cum_times_by_lap"] = [[] for _ in range(max(total_laps, 0))]
        return

    race_summary = model.get("race_summary") or []
    actual_times = {
        str(entry["driver_number"]): float(entry["total_time_seconds"])
        for entry in race_summary
        if entry.get("driver_number") is not None
        and entry.get("total_time_seconds") is not None
        and not entry.get("is_dnf")
    }
    driver_laps_completed = {
        str(entry["driver_number"]): int(entry["laps_completed"])
        for entry in model.get("baseline_classification", []) or []
        if entry.get("driver_number") is not None
        and entry.get("laps_completed") is not None
    }
    driver_laps_completed.update({
        str(entry["driver_number"]): int(entry["laps_completed"])
        for entry in race_summary
        if entry.get("driver_number") is not None
        and entry.get("laps_completed") is not None
    })
    target_driver_number = target_driver_number or model.get("target_driver_number")
    field_times = model.get("field_cum_times_by_lap")
    if (
        isinstance(field_times, list)
        and len(field_times) == total_laps
        and model.get("field_cum_times_target_driver_number") == target_driver_number
        and model.get("field_cum_times_model_version") == RACE_TIMING_MODEL_VERSION
    ):
        return
    model["field_cum_times_by_lap"] = build_field_cum_times_by_lap(
        baselines,
        total_laps,
        actual_times,
        target_driver_number,
        driver_laps_completed,
    )
    model["field_cum_times_target_driver_number"] = target_driver_number
    model["field_cum_times_model_version"] = RACE_TIMING_MODEL_VERSION


def _ensure_rival_traffic_data(model: dict[str, Any], target_driver_number: int | str | None = None) -> None:
    total_laps = int(model.get("total_laps") or 0)
    baselines = model.get("driver_lap_baselines") or {}
    target_number = target_driver_number if target_driver_number is not None else model.get("target_driver_number")
    if total_laps <= 0 or not baselines:
        model["rival_traffic_data"] = {}
        return
    cached_rivals = model.get("rival_traffic_data")
    cached_pit_flags_match_baselines = isinstance(cached_rivals, dict) and all(
        (baseline_rows := baselines.get(str(rival.get("driver_number")))) is None
        or list(rival.get("is_pitting") or [])[:total_laps]
        == [
            bool(row.get("is_pit_in", False) or row.get("is_pit_out", False))
            for row in baseline_rows[:total_laps]
        ]
        for rival in cached_rivals.values()
        if isinstance(rival, dict)
    )
    valid_cached_rivals = (
        isinstance(cached_rivals, dict)
        and bool(cached_rivals)
        and cached_pit_flags_match_baselines
        and all(
            isinstance(rival, dict)
            and len(rival.get("rival_cum_time") or []) >= total_laps
            and len(rival.get("rival_lap_time") or []) >= total_laps
            and str(rival.get("driver_number")) != str(target_number)
            for rival in cached_rivals.values()
        )
    )
    if (
        valid_cached_rivals
        and model.get("rival_traffic_target_driver_number") is not None
        and str(model.get("rival_traffic_target_driver_number")) == str(target_number)
        and model.get("rival_traffic_model_version") == RACE_TIMING_MODEL_VERSION
    ):
        return
    actual_times = {
        str(entry["driver_number"]): float(entry["total_time_seconds"])
        for entry in model.get("race_summary", []) or []
        if entry.get("driver_number") is not None
        and entry.get("total_time_seconds") is not None
        and not entry.get("is_dnf")
    }
    driver_codes = {
        str(driver_number): str(driver.get("driver_name") or driver_number)
        for driver_number, driver in (model.get("drivers") or {}).items()
    }
    driver_laps_completed = {
        str(entry["driver_number"]): int(entry["laps_completed"])
        for entry in model.get("baseline_classification", []) or []
        if entry.get("driver_number") is not None
        and entry.get("laps_completed") is not None
    }
    for entry in model.get("race_summary", []) or []:
        if entry.get("driver_number") is None:
            continue
        completed_laps = entry.get("laps_completed")
        if completed_laps is None:
            completed_laps = entry.get("dnf_lap")
        if completed_laps is not None:
            driver_laps_completed[str(entry["driver_number"])] = int(completed_laps)
    model["rival_traffic_data"] = build_rival_traffic_data(
        baselines,
        driver_codes,
        total_laps,
        actual_times,
        target_number,
        driver_laps_completed,
    )
    model["rival_traffic_target_driver_number"] = target_number
    model["rival_traffic_model_version"] = RACE_TIMING_MODEL_VERSION


app = FastAPI(title="F1 Strategy API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://pitwall-ai-kappa.vercel.app",
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error for %s %s", request.method, request.url.path)
    origin = request.headers.get("origin")
    headers = (
        {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Credentials": "true",
            "Vary": "Origin",
        }
        if origin in ALLOWED_ORIGINS
        else None
    )
    detail = str(exc).strip() or "Internal server error"
    return JSONResponse(status_code=500, content={"detail": detail}, headers=headers)


class LiveConnectionManager:
    def __init__(self) -> None:
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self.active_connections = [connection for connection in self.active_connections if connection != websocket]

    async def broadcast(self, event: dict[str, Any]) -> None:
        payload = json.dumps(event)
        stale_connections: list[WebSocket] = []

        for connection in self.active_connections:
            try:
                await connection.send_text(payload)
            except Exception:
                stale_connections.append(connection)

        for connection in stale_connections:
            self.disconnect(connection)


live_connection_manager = LiveConnectionManager()


@app.on_event("startup")
async def start_live_ingestion_loop() -> None:
    from backend import live_ingestion

    loop = asyncio.get_running_loop()
    loop.create_task(live_ingestion.main())


async def emit_live_event(event_type: str, message: str, **extra: Any) -> None:
    event = {
        "type": event_type,
        "message": message,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        event.update(extra)
    await live_connection_manager.broadcast(event)


@app.websocket("/ws/live")
async def live_ws(websocket: WebSocket) -> None:
    await live_connection_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        live_connection_manager.disconnect(websocket)


def _resolve_supabase_client() -> Client | None:
    return _get_supabase_client()


def _require_supported_season(year: int) -> None:
    if year < 2024:
        raise HTTPException(status_code=422, detail="Season must be 2024 or later.")


def _raise_if_supabase_session_unavailable(year: int, grand_prix: str) -> None:
    if not SUPABASE_URL:
        return
    if _resolve_supabase_client() is None:
        raise HTTPException(
            status_code=502,
            detail="Supabase is configured but unavailable.",
        )
    raise HTTPException(
        status_code=404,
        detail=f"No stored race session found for {grand_prix} {year}.",
    )


def _get_default_user_id(client: Client) -> str | None:
    if SUPABASE_USER_ID:
        return SUPABASE_USER_ID

    try:
        response = client.schema("auth").table("users").select("id").limit(1).execute()
        rows = getattr(response, "data", None) or []
        if rows:
            return rows[0].get("id")
    except Exception:
        logger.exception("Unable to resolve a valid auth user id for strategy persistence")

    return None


def _ensure_race_id(client: Client) -> str | None:
    try:
        existing = (
            client.table("races")
            .select("id")
            .eq("circuit_name", "Hungaroring")
            .limit(1)
            .execute()
        )
        rows = getattr(existing, "data", None) or []
        if rows:
            return rows[0].get("id")

        race_row = {
            "round_number": 12,
            "season": 2022,
            "circuit_name": "Hungaroring",
            "total_laps": 70,
            "pit_loss_green_ms": 22500,
            "pit_loss_sc_ms": 12000,
            "status": "LIVE",
        }
        inserted = client.table("races").insert(race_row).execute()
        rows = getattr(inserted, "data", None) or []
        if rows:
            return rows[0].get("id")
    except Exception:
        logger.exception("Failed to ensure race row exists for strategy persistence")

    return None


def _find_driver_race_summary(model: dict[str, Any] | None, driver_number: int | None) -> dict[str, Any]:
    if not model:
        return {}

    race_summary = model.get("race_summary") or []
    if not race_summary:
        return {}

    if driver_number is None:
        return race_summary[0]

    for entry in race_summary:
        if int(entry.get("driver_number", -1)) == int(driver_number):
            return entry

    return {}


def _normalize_compound_name(compound: Any) -> str:
    if not isinstance(compound, str):
        return ""
    normalized = compound.strip().upper()
    return normalized if normalized in {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"} else ""


def _build_tyre_windows(total_laps: int, lap_length_km: float | None) -> dict[str, dict[str, int]]:
    return get_tyre_windows(total_laps, lap_length_km)


def _validate_strategy_compound_rules(
    starting_compound: str,
    pit_stops: list[dict[str, Any]] | list[PitStop],
    is_wet_track: bool = False,
) -> list[str]:
    compounds_in_plan = [str(starting_compound).strip().upper()]
    compounds_in_plan.extend(
        _normalize_compound_name(stop.get("compound") if isinstance(stop, dict) else stop.compound)
        for stop in pit_stops
    )
    compounds_in_plan = [compound for compound in compounds_in_plan if compound]

    dry_compounds = [compound for compound in compounds_in_plan if compound in {"SOFT", "MEDIUM", "HARD"}]
    has_rain_compound = any(compound in {"INTERMEDIATE", "WET"} for compound in compounds_in_plan)
    if not is_wet_track and not has_rain_compound and len(set(dry_compounds)) < 2:
        raise ValueError("At least two distinct dry compounds must be used across the planned pit stops.")

    hard_count = sum(1 for compound in compounds_in_plan if compound == "HARD")
    warnings = []
    if hard_count > 2:
        warnings.append(
            f"Uses >2 HARD stints ({hard_count} total; requires scrubbed set or pit-lane drive-through)."
        )
    return warnings


def _build_simulation_verdict(simulated_total_seconds: float, actual_total_seconds: float) -> tuple[str, str]:
    delta_seconds = simulated_total_seconds - actual_total_seconds

    if abs(delta_seconds) < 1.0:
        return "on-par", "The simulation is effectively on par with the real race result, within 1.0s of the actual finish."
    if simulated_total_seconds < actual_total_seconds:
        return "fast", f"Simulation is fast: it predicts the strategy would finish {abs(delta_seconds):.1f}s quicker than the actual race."
    return "slow", f"Simulation is slow: it predicts the strategy would finish {abs(delta_seconds):.1f}s slower than the actual race."


def _persist_strategy_and_result(
    payload: StrategySubmission,
    simulated_time_seconds: float,
    time_delta_seconds: float,
    blunder_avoided: bool,
    predicted_position: int,
    actual_total_time_seconds: float | None = None,
) -> None:
    client = _resolve_supabase_client()
    if client is None:
        return

    try:
        race_id = _ensure_race_id(client)
        user_id = _get_default_user_id(client)
        if race_id is None or user_id is None:
            logger.warning("Supabase strategy persistence skipped because race_id or user_id could not be resolved")
            return

        pit_plan = [
            {"lap": stop.lap, "compound": stop.compound.upper()} for stop in payload.pit_stops
        ]

        strategy_payload: dict[str, Any] = {
            "user_id": user_id,
            "race_id": race_id,
            "driver_number": payload.driver_number,
            "starting_compound": payload.starting_compound.upper(),
            "pit_plan": pit_plan,
        }
        strategy_result = client.table("user_strategies").insert(strategy_payload).execute()
        rows = getattr(strategy_result, "data", None) or []
        if not rows:
            logger.warning("Supabase insert into user_strategies returned no rows.")
            return

        strategy_id = rows[0].get("id")
        if strategy_id is None:
            logger.warning("Supabase insert into user_strategies did not return an id.")
            return

        target_finish_time = float(actual_total_time_seconds or 5988.2)
        simulation_payload = {
            "strategy_id": strategy_id,
            "simulated_total_time_ms": int(round(simulated_time_seconds * 1000)),
            "real_pitwall_time_ms": int(round(target_finish_time * 1000)),
            "time_delta_ms": int(round(time_delta_seconds * 1000)),
            "predicted_position": predicted_position,
            "blunder_avoided": bool(blunder_avoided),
        }
        client.table("simulation_results").insert(simulation_payload).execute()
        logger.info("Persisted strategy and simulation result to Supabase successfully.")
    except Exception:
        logger.exception("Supabase write failed; continuing with the simulation response")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "online"}


@app.post("/api/sessions/load")
def load_session_model(payload: SessionLoadRequest) -> dict[str, Any]:
    global ACTIVE_RACE_MODEL

    _require_supported_season(payload.year)
    model = _load_supabase_session_model(payload.year, payload.grand_prix)
    if model is not None:
        model = _prepare_cached_session_model(
            model,
            target_driver_number=payload.target_driver_number,
        )
    elif SUPABASE_URL:
        _raise_if_supabase_session_unavailable(payload.year, payload.grand_prix)
    else:
        try:
            model = process_completed_race(
                year=payload.year,
                round_or_gp=payload.grand_prix,
                target_driver_number=payload.target_driver_number,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to load session %s %s", payload.year, payload.grand_prix)
            raise HTTPException(status_code=502, detail=f"Unable to load telemetry for {payload.grand_prix} {payload.year}.") from exc
    requested_race = _normalize_race_identifier(payload.grand_prix)
    loaded_race = _normalize_race_identifier(str(model.get("circuit") or ""))
    if requested_race != loaded_race:
        logger.error(
            "FastF1 loaded %s for requested race %s (%s).",
            model.get("circuit"),
            payload.grand_prix,
            payload.year,
        )
        raise HTTPException(
            status_code=502,
            detail=f"FastF1 loaded {model.get('circuit') or 'an unexpected event'} instead of {payload.grand_prix}.",
        )

    _ensure_field_cum_times_by_lap(model)
    _ensure_rival_traffic_data(model)
    model["year"] = payload.year
    model["grand_prix"] = payload.grand_prix
    ACTIVE_RACE_MODEL = model

    total_laps = int(model["total_laps"])
    weather_summary = model.get("weather_summary", {}) or {}
    track_temp_avg = None
    if isinstance(weather_summary, dict):
        track_temp_avg = weather_summary.get("track_temp_c")

    raw_race_summary = model.get("race_summary", []) or []
    if raw_race_summary:
        actual_total_time = float(raw_race_summary[0].get("total_time_seconds") or model.get("actual_total_time_seconds") or 0.0)
    else:
        actual_total_time = float(model.get("actual_total_time_seconds") or 0.0)
    requested_driver_number = payload.target_driver_number or model.get("target_driver_number")
    target_driver_summary = next(
        (
            driver for driver in raw_race_summary
            if int(driver.get("driver_number", -1)) == int(requested_driver_number or -1)
        ),
        raw_race_summary[0] if raw_race_summary else {},
    )
    target_driver_clean_time = float(
        target_driver_summary.get("driver_clean_race_time_seconds")
        or target_driver_summary.get("total_time_seconds")
        or model.get("target_driver_total_time_seconds")
        or actual_total_time
    )

    tyre_windows = _build_tyre_windows(total_laps, model.get("lap_length_km"))
    driver_stints = {}
    for entry in raw_race_summary:
        driver_number = entry.get("driver_number")
        if driver_number is None:
            continue
        strategy = entry.get("strategy") or {}
        stints = strategy.get("stints") or []
        if stints:
            driver_stints[str(int(driver_number))] = stints

    circuit_name = str(model["circuit"])
    compound_config = get_compound_config(total_laps, model.get("lap_length_km"), circuit_name)
    return {
        "race_name": model.get("circuit") or model.get("target_driver"),
        "circuit": model["circuit"],
        "lap_length_km": model.get("lap_length_km"),
        "total_laps": total_laps,
        "total_distance_km": model.get("total_distance_km"),
        "green_flag_pit_loss_seconds": model.get("green_flag_pit_loss_seconds"),
        "track_status_by_lap": model.get("track_status_by_lap", ["GREEN"] * total_laps),
        "target_driver": model["target_driver"],
        "target_driver_is_dnf": bool(model.get("target_driver_is_dnf", False)),
        "target_driver_dnf_lap": model.get("target_driver_dnf_lap"),
        "actual_total_time_seconds": actual_total_time,
        "driver_actual_time_seconds": target_driver_clean_time,
        "target_driver_clean_race_time_seconds": target_driver_clean_time,
        "target_driver_total_time_seconds": model.get("target_driver_total_time_seconds", actual_total_time),
        "track_temp_avg": track_temp_avg,
        "compound_models": model["compound_models"],
        "calibrated_physics": model.get("calibrated_physics", {}),
        "drivers": model.get("drivers", {}),
        "safety_car_laps": model.get("safety_car_laps", []),
        "yellow_flag_laps": model.get("yellow_flag_laps", []),
        "vsc_laps": model.get("vsc_laps", []),
        "red_flag_laps": model.get("red_flag_laps", []),
        "flag_events": model.get("flag_events", []),
        "driver_actual_strategy": model.get("driver_actual_strategy", []),
        "driver_stints": driver_stints,
        "tyre_windows": tyre_windows,
        "compound_config": compound_config,
        "surface_state": model.get("surface_state", ["DRY"] * total_laps),
        "compound_sector_profiles": model.get("compound_sector_profiles", {}),
        "race_flags": model.get("race_flags", []),
        "weather_summary": weather_summary,
        "race_summary": raw_race_summary,
        "baseline_classification": model.get("baseline_classification", []),
        "winner_driver_number": model.get("winner_driver_number"),
        "winner_total_time_seconds": model.get("winner_total_time_seconds"),
    }


@app.get("/api/sessions/available")
def available_sessions(year: int) -> dict[str, Any]:
    _require_supported_season(year)
    client = _resolve_supabase_client()
    if client is not None:
        try:
            response = (
                client.table("race_sessions")
                .select("round_number,grand_prix,country")
                .eq("season", year)
                .order("round_number")
                .execute()
            )
        except Exception as exc:
            logger.exception("Supabase race listing failed for %s", year)
            raise HTTPException(
                status_code=502,
                detail=f"Supabase race listing failed: {exc}",
            ) from exc
        rows = getattr(response, "data", None) or []
        if rows:
            return {
                "year": year,
                "races": [
                    {
                        "round": int(row["round_number"]),
                        "grand_prix": str(row["grand_prix"]),
                        "country": row.get("country"),
                    }
                    for row in rows
                ],
            }
        if SUPABASE_URL:
            return {"year": year, "races": []}
    elif SUPABASE_URL:
        raise HTTPException(
            status_code=502,
            detail="Supabase is configured but unavailable.",
        )

    fastf1.Cache.enable_cache("f1_cache")
    try:
        schedule = fastf1.get_event_schedule(year)
    except Exception as exc:
        logger.exception("Failed to load event schedule for %s", year)
        raise HTTPException(status_code=502, detail=f"Unable to load the {year} event schedule from FastF1.") from exc

    races = []

    for _, row in schedule.iterrows():
        event_name = row.get("EventName")
        if event_name is None or str(event_name).strip() == "":
            continue

        races.append(
            {
                "round": int(row.get("RoundNumber", 0) or 0),
                "grand_prix": str(event_name),
                "country": row.get("Country"),
            }
        )

    return {"year": year, "races": races}


@app.get("/api/drivers")
def session_drivers(year: int, grand_prix: str) -> dict[str, Any]:
    _require_supported_season(year)
    cached_model = _load_supabase_session_model(year, grand_prix)
    if cached_model is not None:
        roster = cached_model.get("driver_roster") or []
        if not roster:
            roster = [
                {
                    "code": str(row.get("driver_name") or row.get("code") or ""),
                    "name": str(row.get("full_name") or row.get("driver_name") or row.get("code") or ""),
                    "team": str(row.get("team_name") or row.get("team") or ""),
                    "number": str(row.get("driver_number") or ""),
                }
                for row in (cached_model.get("drivers") or {}).values()
            ]
        return {
            "year": year,
            "grand_prix": str(cached_model.get("circuit") or grand_prix),
            "drivers": roster,
        }
    if SUPABASE_URL:
        _raise_if_supabase_session_unavailable(year, grand_prix)

    fastf1.Cache.enable_cache("f1_cache")
    try:
        session = fastf1.get_session(int(year), _normalize_race_identifier(grand_prix), "R")
        session.load(laps=False, telemetry=False, weather=False, messages=False)
        results = session.results
        if results is None or results.empty:
            raise HTTPException(status_code=404, detail=f"No race classification found for {year} {grand_prix}.")
        if "Position" in results.columns:
            results = results.sort_values("Position", kind="mergesort", na_position="last")

        drivers = []
        for _, row in results.iterrows():
            abbreviation = row.get("Abbreviation") or row.get("Code")
            driver_number = row.get("DriverNumber")
            if abbreviation is None or driver_number is None:
                continue
            full_name = row.get("FullName") or row.get("Name") or abbreviation
            drivers.append({
                "code": str(abbreviation).strip(),
                "name": str(full_name).strip(),
                "team": str(row.get("TeamName") or row.get("Team") or "").strip(),
                "number": str(driver_number).strip(),
            })
        return {"year": year, "grand_prix": str(session.event.get("EventName") or grand_prix), "drivers": drivers}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to load driver roster for %s %s", year, grand_prix)
        raise HTTPException(status_code=502, detail=f"Unable to load drivers for {grand_prix} {year}.") from exc


@app.get("/api/session")
def load_session_by_code(year: int, grand_prix: str, driver: str) -> dict[str, Any]:
    global ACTIVE_RACE_MODEL

    _require_supported_season(int(year))
    model = _load_supabase_session_model(int(year), grand_prix)
    if model is not None:
        model = _prepare_cached_session_model(model, target_driver_code=driver)
    elif SUPABASE_URL:
        _raise_if_supabase_session_unavailable(int(year), grand_prix)
    else:
        try:
            model = process_completed_race(
                year=int(year),
                round_or_gp=grand_prix,
                target_driver_code=driver,
            )
        except HTTPException:
            raise
        except ValueError as exc:
            logger.info("Session request rejected for %s %s: %s", year, grand_prix, exc)
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to load telemetry for %s %s (%s)", year, grand_prix, driver)
            raise HTTPException(status_code=502, detail=f"Unable to load telemetry for {grand_prix} {year}.") from exc

    try:
        _ensure_field_cum_times_by_lap(model)
        _ensure_rival_traffic_data(model)
        model["year"] = int(year)
        model["grand_prix"] = grand_prix
        ACTIVE_RACE_MODEL = model
        weather_summary = model.get("weather_summary", {}) or {}
        selected_driver = next(
            (row for row in model.get("race_summary", []) if int(row.get("driver_number", -1)) == int(model.get("target_driver_number") or -1)),
            {},
        )
        tyre_windows = _build_tyre_windows(int(model.get("total_laps") or 0), model.get("lap_length_km"))
        driver_stints = {}
        for entry in model.get("race_summary", []) or []:
            driver_number = entry.get("driver_number")
            if driver_number is None:
                continue
            strategy = entry.get("strategy") or {}
            stints = strategy.get("stints") or []
            if stints:
                driver_stints[str(int(driver_number))] = stints

        total_laps = int(model.get("total_laps") or 0)
        circuit_name = str(model.get("circuit") or "")
        compound_config = get_compound_config(total_laps, model.get("lap_length_km"), circuit_name)
        surface_state = model.get("surface_state")
        if not isinstance(surface_state, list) or len(surface_state) != total_laps:
            surface_state = ["DRY"] * total_laps
        track_status_by_lap = model.get("track_status_by_lap")
        if not isinstance(track_status_by_lap, list) or len(track_status_by_lap) != total_laps:
            track_status_by_lap = ["GREEN"] * total_laps
        return _sanitize_json_value({
            **{key: value for key, value in model.items() if key != "_fastf1_session"},
            "race_name": model.get("circuit"),
            "driver_actual_time_seconds": selected_driver.get("driver_clean_race_time_seconds") or selected_driver.get("total_time_seconds"),
            "target_driver_clean_race_time_seconds": selected_driver.get("driver_clean_race_time_seconds") or selected_driver.get("total_time_seconds"),
            "track_temp_avg": weather_summary.get("track_temp_c") if isinstance(weather_summary, dict) else None,
            "driver_stints": driver_stints,
            "tyre_windows": tyre_windows,
            "compound_config": compound_config,
            "surface_state": surface_state,
            "track_status_by_lap": track_status_by_lap,
        })
    except HTTPException:
        raise
    except ValueError as exc:
        logger.info("Session request rejected for %s %s: %s", year, grand_prix, exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to load telemetry for %s %s (%s)", year, grand_prix, driver)
        raise HTTPException(status_code=502, detail=f"Unable to load telemetry for {grand_prix} {year}.") from exc


@app.post("/api/simulate", response_model=StrategySimulationResponse)
def simulate_strategy(payload: StrategySubmission) -> dict[str, Any]:
    global ACTIVE_RACE_MODEL

    active_model = ACTIVE_RACE_MODEL or {}
    if (payload.year is None) != (payload.grand_prix is None):
        raise HTTPException(
            status_code=422,
            detail="Provide both year and grand_prix to restore a race session.",
        )

    requested_race_matches = (
        active_model
        and payload.year is not None
        and payload.grand_prix is not None
        and int(active_model.get("year") or 0) == payload.year
        and normalize_race_key(
            str(active_model.get("grand_prix") or active_model.get("circuit") or "")
        ) == normalize_race_key(payload.grand_prix)
    )
    if not active_model or (payload.year is not None and not requested_race_matches):
        if payload.year is not None and payload.grand_prix and SUPABASE_URL:
            restored_model = _load_supabase_session_model(payload.year, payload.grand_prix)
            if restored_model is None:
                _raise_if_supabase_session_unavailable(payload.year, payload.grand_prix)
            active_model = _prepare_cached_session_model(
                restored_model,
                target_driver_number=payload.driver_number,
            )
            _ensure_field_cum_times_by_lap(active_model, payload.driver_number)
            _ensure_rival_traffic_data(active_model, payload.driver_number)
            active_model["year"] = payload.year
            active_model["grand_prix"] = payload.grand_prix
            ACTIVE_RACE_MODEL = active_model
        elif not active_model:
            raise HTTPException(
                status_code=409,
                detail="Load a completed race session before simulating a strategy.",
            )
        else:
            raise HTTPException(
                status_code=409,
                detail="The loaded race does not match the selected season and Grand Prix.",
            )

    valid_compounds = {"SOFT", "MEDIUM", "HARD"}
    planned_compounds = {payload.starting_compound.upper()}
    planned_compounds.update(stop.compound.upper() for stop in payload.pit_stops)

    if len(planned_compounds & valid_compounds) < 2 and not any(shape in planned_compounds for shape in {"INTERMEDIATE", "WET"}):
        raise HTTPException(
            status_code=400,
            detail="Strategy must include at least two distinct compounds across the stint.",
        )

    try:
        _validate_strategy_compound_rules(payload.starting_compound, [stop.model_dump() for stop in payload.pit_stops], is_wet_track=bool(active_model.get("weather_summary", {}).get("rainfall", False)))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _ensure_field_cum_times_by_lap(active_model, payload.driver_number)
    _ensure_rival_traffic_data(active_model, payload.driver_number)

    driver_summary = _find_driver_race_summary(active_model, payload.driver_number)
    if not driver_summary:
        raise HTTPException(status_code=404, detail="Selected driver is not present in the loaded race session.")
    if driver_summary.get("is_dnf"):
        dnf_lap = driver_summary.get("dnf_lap") or 1
        raise HTTPException(
            status_code=400,
            detail=f"Driver retired on Lap {dnf_lap}. Select a classified driver to simulate strategy.",
        )
    actual_strategy = driver_summary.get("strategy", {}) or {}
    actual_stints = actual_strategy.get("stints", []) or []
    actual_pit_stops = actual_strategy.get("pit_stops", []) or []
    actual_stop_count = len(actual_pit_stops) if actual_pit_stops else max(len(actual_stints) - 1, 0)
    baseline_classification = copy.deepcopy(active_model.get("baseline_classification", []) or [])
    for entry in baseline_classification:
        actual_position = int(entry.get("actual_pos", entry.get("position", 0)))
        raw_total_time = entry.get("actual_time")
        if raw_total_time is None:
            raw_total_time = entry.get("total_time")
        if raw_total_time is None:
            raw_total_time = entry.get("total_time_s", 0.0)
        actual_time = float(raw_total_time) if raw_total_time is not None else None
        driver_number = int(entry.get("driver_number", -1))
        driver_metadata = (active_model.get("drivers") or {}).get(str(driver_number), {})
        status = str(entry.get("status") or driver_metadata.get("status") or "Finished")
        entry.update({
            "driver_number": driver_number,
            "code": str(entry.get("code") or driver_metadata.get("code") or driver_number),
            "name": str(entry.get("name") or driver_metadata.get("driver_name") or entry.get("code") or driver_number),
            "team": str(entry.get("team") or driver_metadata.get("team_name") or ""),
            "position": actual_position,
            "actual_pos": actual_position,
            "status": status,
            "is_dnf": bool(entry.get("is_dnf")) or status.strip().lower() in {"dnf", "retired", "disqualified", "withdrawn"},
            "actual_time": actual_time,
            "total_time": actual_time,
            "total_time_s": actual_time,
        })
    baseline_classification.sort(key=lambda entry: int(entry["actual_pos"]))

    target_entry = next(
        (entry for entry in baseline_classification if int(entry.get("driver_number", -1)) == payload.driver_number),
        None,
    )
    if target_entry is None:
        raise HTTPException(status_code=404, detail="Selected driver is missing from the official session classification.")
    target_driver_code = str(target_entry.get("code") or "").strip()
    official_target_time = target_entry["actual_time"]
    if official_target_time is None or float(official_target_time) <= 0:
        raise HTTPException(status_code=422, detail="Official finish time is unavailable for the selected driver.")
    benchmark_actual_time_seconds = float(official_target_time)
    target_laps_completed = target_entry.get("laps_completed")
    if target_laps_completed is None:
        target_laps_completed = driver_summary.get("laps_completed")
    if target_laps_completed is None:
        target_laps_completed = max(
            (
                int(stint.get("end_lap", 0))
                for stint in actual_stints
                if stint.get("end_lap") is not None
            ),
            default=int(active_model.get("total_laps") or 0),
        )
    session_laps = int(active_model.get("total_laps") or target_laps_completed)
    target_laps_completed = min(max(int(target_laps_completed), 1), session_laps)
    if target_laps_completed < session_laps:
        clean_race_time = driver_summary.get("driver_clean_race_time_seconds")
        if clean_race_time is not None and math.isfinite(float(clean_race_time)) and float(clean_race_time) > 0:
            benchmark_actual_time_seconds = float(clean_race_time)
    served_incident_time_penalty = max(0.0, float(driver_summary.get("incident_adjustment_seconds") or 0.0))

    flag_windows = [
        {
            "type": event.get("type", ""),
            "start_lap": event.get("lap_start", event.get("start_lap", 0)),
            "end_lap": event.get("lap_end", event.get("end_lap", 0)),
        }
        for event in active_model.get("race_flags", []) or []
    ]
    weather_summary = active_model.get("weather_summary", {}) or {}
    strategy_warnings = _validate_strategy_compound_rules(
        payload.starting_compound,
        [stop.model_dump() for stop in payload.pit_stops],
        is_wet_track=bool(
            weather_summary.get("rainfall", False)
            if isinstance(weather_summary, dict)
            else bool(active_model.get("is_wet_track", False))
        ),
    )
    track_temp_value = weather_summary.get("track_temp_c") if isinstance(weather_summary, dict) else None
    try:
        track_temp_c = float(track_temp_value) if track_temp_value is not None else None
    except (TypeError, ValueError):
        track_temp_c = None
    rainfall_value = weather_summary.get("rainfall", active_model.get("is_wet_track", False)) if isinstance(weather_summary, dict) else False
    if isinstance(rainfall_value, str):
        is_wet_track = rainfall_value.strip().lower() not in {"", "0", "false", "no", "none"}
    elif isinstance(rainfall_value, (int, float)) and not isinstance(rainfall_value, bool):
        is_wet_track = rainfall_value > 0
    else:
        is_wet_track = bool(rainfall_value)
    competitor_field = [
        {
            **entry,
            "laps_completed": entry.get("laps_completed") or (
                int(active_model.get("total_laps") or 0) - 1 if str(entry.get("status", "")).lower() == "lapped"
                else int(active_model.get("total_laps") or 0)
            ),
        }
        for entry in baseline_classification
        if int(entry.get("driver_number", -1)) != payload.driver_number
    ]
    all_driver_lap_baselines = active_model.get("driver_lap_baselines") or {}
    field_lap_baselines = {
        str(entry["driver_number"]): all_driver_lap_baselines[str(entry["driver_number"])]
        for entry in competitor_field
        if not entry.get("is_dnf")
        and str(entry.get("driver_number")) in all_driver_lap_baselines
    }
    target_driver_lap_baseline = all_driver_lap_baselines.get(
        str(payload.driver_number),
        active_model.get("driver_lap_baseline"),
    )
    pit_plan = [{"lap": stop.lap, "compound": stop.compound.upper()} for stop in payload.pit_stops]
    simulation_kwargs = {
        "grand_prix": str(active_model.get("circuit") or ""),
        "driver_actual_time_s": benchmark_actual_time_seconds,
        "starting_compound": payload.starting_compound.upper(),
        "pit_stops": pit_plan,
        "flag_windows": flag_windows,
        "driver_actual_stops": actual_stop_count,
        "driver_actual_stints": actual_stints,
        "driver_actual_pit_stops": actual_pit_stops,
        "served_incident_time_penalty": served_incident_time_penalty,
        "track_temp_c": track_temp_c,
        "is_wet_track": is_wet_track,
        "competitor_field": competitor_field,
        "surface_state": active_model.get("surface_state"),
        "track_status_by_lap": active_model.get("track_status_by_lap"),
        "green_flag_pit_loss_seconds": active_model.get("green_flag_pit_loss_seconds"),
        "field_lap_baselines": field_lap_baselines,
        "field_cum_times_by_lap": (
            active_model.get("field_cum_times_by_lap")
            if str(active_model.get("field_cum_times_target_driver_number")) == str(payload.driver_number)
            else None
        ),
        "rival_traffic_data": active_model.get("rival_traffic_data", {}),
        "calibrated_physics": active_model.get("calibrated_physics"),
        "driver_lap_baseline": target_driver_lap_baseline[:target_laps_completed]
        if target_driver_lap_baseline
        else None,
        "total_laps_override": target_laps_completed,
    }
    simulated_value = simulate_race_strategy(**simulation_kwargs)
    monte_carlo = run_monte_carlo_simulation(
        simulation_kwargs,
        benchmark_classification=baseline_classification,
        driver_number=payload.driver_number,
        actual_position=int(target_entry.get("actual_pos") or target_entry.get("position") or 1),
        seed=payload.seed,
        deterministic=True,
        deterministic_result=simulated_value,
    )
    normalized_status_by_lap = list(
        simulated_value.get("track_status_by_lap")
        or active_model.get("track_status_by_lap")
        or []
    )
    base_pit_loss = float(
        active_model.get("green_flag_pit_loss_seconds")
        or next(
            (
                stop.get("green_flag_pit_loss_seconds")
                for stop in simulated_value.get("pit_loss_applied", [])
                if stop.get("green_flag_pit_loss_seconds") is not None
            ),
            0.0,
        )
    )
    simulated_pit_stops = simulated_value.get("pit_loss_applied", []) or []
    simulated_total_pit_loss = sum(
        float(stop.get("pit_loss_seconds") or 0.0)
        for stop in simulated_pit_stops
    )
    simulated_sc_vsc_pit_loss = sum(
        float(stop.get("pit_loss_seconds") or 0.0)
        for stop in simulated_pit_stops
        if str(stop.get("track_status", "")).upper() in {"SC", "VSC"}
    )
    executed_pit_stops = actual_pit_stops
    if not executed_pit_stops and len(actual_stints) > 1:
        executed_pit_stops = [
            {"lap": stint.get("end_lap")}
            for stint in actual_stints[:-1]
        ]
    executed_total_pit_loss = 0.0
    actual_sc_vsc_pit_loss = 0.0
    for stop in executed_pit_stops:
        try:
            stop_lap = int(stop.get("lap", 0))
        except (TypeError, ValueError):
            continue
        if not 1 <= stop_lap <= len(normalized_status_by_lap):
            continue
        stop_status = str(normalized_status_by_lap[stop_lap - 1]).upper()
        stop_pit_loss = _pit_loss_for_lap(
            stop_lap,
            flag_windows,
            base_pit_loss,
            normalized_status_by_lap,
        )
        executed_total_pit_loss += stop_pit_loss
        if stop_status in {"SC", "VSC"}:
            actual_sc_vsc_pit_loss += stop_pit_loss

    net_pit_loss_diff_seconds = simulated_total_pit_loss - executed_total_pit_loss
    net_sc_vsc_pit_loss_diff_seconds = (
        simulated_sc_vsc_pit_loss - actual_sc_vsc_pit_loss
    )

    simulator_total_time = float(
        simulated_value.get("simulated_time_seconds", benchmark_actual_time_seconds)
    )
    total_net_delta = round(
        float(simulated_value.get("total_net_delta", simulator_total_time - benchmark_actual_time_seconds)),
        1,
    )
    simulated_total_seconds = float(target_entry["actual_time"]) + total_net_delta
    blunder_avoided = total_net_delta < 0

    sim_grid = copy.deepcopy(baseline_classification)
    target_entry_in_grid = next(
        (entry for entry in sim_grid if str(entry.get("code", "")).strip() == target_driver_code),
        None,
    )
    if target_entry_in_grid is None:
        raise HTTPException(status_code=404, detail="Selected driver code is missing from the loaded classification.")

    target_actual_time = float(target_entry_in_grid.get("actual_time") or target_entry_in_grid.get("total_time") or target_entry_in_grid.get("total_time_s") or 0.0)
    target_entry_in_grid["total_time"] = target_actual_time + total_net_delta
    target_entry_in_grid["total_time_s"] = target_entry_in_grid["total_time"]
    target_entry_in_grid["is_target"] = True

    classified_finishers = [
        entry for entry in sim_grid
        if entry.get("total_time") is not None and not entry.get("is_dnf")
    ]
    non_finishers = [entry for entry in sim_grid if entry not in classified_finishers]
    classified_finishers.sort(key=lambda entry: float(entry["total_time"]))
    non_finishers.sort(key=lambda entry: int(entry.get("actual_pos") or entry.get("position") or 9999))
    p1_time = float(classified_finishers[0]["total_time"]) if classified_finishers else 0.0
    projected_finish_position = 1
    for new_position, entry in enumerate(classified_finishers, start=1):
        actual_position = int(entry.get("actual_pos") or entry.get("position") or new_position)
        entry["new_pos"] = new_position
        entry["position"] = new_position
        entry["pos_delta"] = actual_position - new_position
        entry["pos_change"] = entry["pos_delta"]
        entry["gap_to_leader"] = round(float(entry["total_time"]) - p1_time, 3)
        entry["gap"] = "LEADER" if new_position == 1 else f"+{entry['gap_to_leader']:.3f}s"
        if entry.get("is_target"):
            projected_finish_position = new_position

    for position_offset, entry in enumerate(non_finishers, start=len(classified_finishers) + 1):
        entry["new_pos"] = position_offset
        entry["position"] = position_offset
        actual_position = int(entry.get("actual_pos") or position_offset)
        entry["pos_delta"] = actual_position - position_offset
        entry["pos_change"] = entry["pos_delta"]
        entry["gap_to_leader"] = None
        entry["gap"] = str(entry.get("status") or "DNF")

    sim_grid = classified_finishers + non_finishers
    simulated_classification = sim_grid
    simulation_status, simulation_verdict = _build_simulation_verdict(
        simulated_total_seconds,
        benchmark_actual_time_seconds,
    )
    traffic_loss_seconds = float(
        simulated_value.get(
            "time_lost_in_traffic",
            simulated_value.get("dirty_air_loss_seconds", 0.0),
        )
    )
    actual_leader = next((entry for entry in baseline_classification if not entry.get("is_dnf")), None)
    actual_leader_time = float(actual_leader["actual_time"]) if actual_leader and actual_leader.get("actual_time") is not None else 0.0
    for entry in baseline_classification:
        if entry.get("is_dnf") or entry.get("total_time") is None:
            entry["gap_to_leader"] = None
            entry["gap"] = str(entry.get("status") or "DNF")
            continue
        time_gap = round(float(entry["total_time"]) - actual_leader_time, 3)
        entry["gap_to_leader"] = time_gap
        entry["gap"] = "LEADER" if entry is actual_leader else f"+{time_gap:.3f}s"

    response_payload = {
        "simulated_time_seconds": round(simulated_total_seconds, 3),
        "simulated_total_time_seconds": round(simulated_total_seconds, 3),
        "benchmark_actual_time_seconds": round(benchmark_actual_time_seconds, 3),
        "served_incident_time_penalty": round(served_incident_time_penalty, 3),
        "strategy_warnings": strategy_warnings,
        "total_net_delta": total_net_delta,
        "delta_seconds": total_net_delta,
        "time_delta_seconds": total_net_delta,
        "predicted_position": int(projected_finish_position),
        "blunder_avoided": bool(blunder_avoided),
        "actual_total_time_seconds": benchmark_actual_time_seconds,
        "circuit": active_model.get("circuit"),
        "lap_length_km": simulated_value["lap_length_km"],
        "total_distance_km": simulated_value["total_distance_km"],
        "time_lost_in_traffic": traffic_loss_seconds,
        "dirty_air_loss_seconds": traffic_loss_seconds,
        "laps_in_traffic": int(simulated_value.get("laps_in_traffic", 0)),
        "overtakes_completed": int(simulated_value.get("overtakes_completed", 0)),
        "overtakes_blocked": int(simulated_value.get("overtakes_blocked", 0)),
        "pit_rejoin_traffic_cars": int(simulated_value.get("pit_rejoin_traffic_cars", 0)),
        "tyre_cliff_laps_hit": int(simulated_value.get("tyre_cliff_laps_hit", 0)),
        "total_cliff_penalty_seconds": float(simulated_value.get("total_cliff_penalty_seconds", 0.0)),
        "severe_wet_slick_mismatch": bool(simulated_value.get("severe_wet_slick_mismatch_laps")),
        "severe_wet_slick_mismatch_laps": simulated_value.get("severe_wet_slick_mismatch_laps", []),
        "is_wet_track": is_wet_track,
        "track_temp_c": track_temp_c,
        "track_status_by_lap": simulated_value.get(
            "track_status_by_lap",
            active_model.get("track_status_by_lap", []),
        ),
        "pit_loss_applied": simulated_value.get("pit_loss_applied", []),
        "lap_breakdown": simulated_value.get("lap_breakdown", []),
        "baseline_classification": baseline_classification,
        "simulated_classification": simulated_classification,
        "simulation_status": simulation_status,
        "simulation_verdict": simulation_verdict,
        "weather_summary": active_model.get("weather_summary", {}),
        "race_conditions": {
            "safety_car_laps": active_model.get("safety_car_laps", []),
            "yellow_flag_laps": active_model.get("yellow_flag_laps", []),
            "vsc_laps": active_model.get("vsc_laps", []),
            "red_flag_laps": active_model.get("red_flag_laps", []),
            "total_laps": simulated_value["total_laps"],
        },
        "team_strategy": {
            "driver_name": driver_summary.get("driver_name"),
            "driver_number": driver_summary.get("driver_number"),
            "position": driver_summary.get("position"),
            "strategy": driver_summary.get("strategy", {}),
            "real_race_time_seconds": driver_summary.get("total_time_seconds"),
            "clean_race_time_seconds": driver_summary.get("driver_clean_race_time_seconds", driver_summary.get("total_time_seconds")),
            "pit_anomalies": driver_summary.get("pit_anomalies", []),
            "race_flags": driver_summary.get("race_flags", []),
        },
        "original_team_strategy": driver_summary.get("strategy", {}),
        "planned_pit_stops": pit_plan,
        "is_exact_benchmark": monte_carlo["is_exact_benchmark"],
        "net_pit_loss_diff_seconds": round(net_pit_loss_diff_seconds, 4),
        "net_sc_vsc_pit_loss_diff_seconds": round(net_sc_vsc_pit_loss_diff_seconds, 4),
        "blocked_traffic_laps": sum(
            1 for row in simulated_value.get("lap_breakdown", [])
            if row.get("traffic_blocked")
        ),
        "tyre_cliff_compounds": sorted({
            str(row.get("compound", "")).upper()
            for row in simulated_value.get("lap_breakdown", [])
            if row.get("tyre_cliff_hit") and row.get("compound")
        }),
        **{
            key: value
            for key, value in monte_carlo.items()
            if key != "deterministic_run"
        },
    }

    try:
        _persist_strategy_and_result(
            payload,
            simulated_total_seconds,
            total_net_delta,
            blunder_avoided,
            predicted_position=projected_finish_position,
            actual_total_time_seconds=benchmark_actual_time_seconds,
        )
    except Exception:
        logger.exception("Simulation succeeded, but persistence failed; returning simulation payload to client")

    return _sanitize_json_value(response_payload)


@app.get("/api/leaderboard")
def leaderboard() -> dict[str, Any]:
    client = _resolve_supabase_client()
    if client is None:
        return {"leaderboard": []}

    try:
        result = (
            client.table("simulation_results")
            .select("*, user_strategies(*)")
            .order("time_delta_ms", desc=False)
            .limit(20)
            .execute()
        )
        rows = getattr(result, "data", None) or []
        return {"leaderboard": rows}
    except Exception:
        logger.exception("Failed to load leaderboard")
        return {"leaderboard": []}


@app.post("/api/radio")
def radio_strategy(payload: RadioRequest) -> dict[str, str]:
    simulation_context = dict(payload.simulation_context)
    active_model = ACTIVE_RACE_MODEL or {}
    summary = _find_driver_race_summary(active_model, payload.driver_number)
    driver = (active_model.get("drivers") or {}).get(str(payload.driver_number), {})
    if not simulation_context.get("driver_code"):
        simulation_context["driver_code"] = (
            summary.get("code")
            or driver.get("code")
            or driver.get("abbreviation")
        )
    if not simulation_context.get("driver_name"):
        simulation_context["driver_name"] = (
            summary.get("driver_name")
            or driver.get("driver_name")
            or driver.get("name")
        )
    message = generate_radio_message(
        driver_number=payload.driver_number,
        delta_seconds=payload.time_delta_seconds,
        blunder_avoided=payload.blunder_avoided,
        simulation_context=simulation_context,
    )
    return {"radio_message": message}
