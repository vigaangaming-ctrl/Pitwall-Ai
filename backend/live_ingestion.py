import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx


OPENF1_LAPS_URL = "https://api.openf1.org/v1/laps?session_key=latest"
POLL_INTERVAL_SECONDS = 3.0


async def fetch_live_laps() -> List[Dict[str, Any]]:
    """Fetch the live lap timing feed from OpenF1."""
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.get(OPENF1_LAPS_URL)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                return []
            return payload
    except httpx.HTTPStatusError as exc:
        if exc.response is not None and exc.response.status_code == 401:
            log_event("[LIVE RADAR] OpenF1 feed rejected the request (401 Unauthorized)", error=str(exc), error_type="HTTPStatusError")
            return []
        raise
    except (httpx.TimeoutException, httpx.RequestError) as exc:
        log_event("[LIVE RADAR] OpenF1 feed unavailable", error=str(exc), error_type=type(exc).__name__)
        return []


def normalize_lap(lap: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize OpenF1 lap payloads into a stable structure."""
    lap_number = lap.get("lap")
    driver_number = lap.get("driver_number")
    interval_ms = lap.get("gap_to_leader")
    if isinstance(interval_ms, str):
        try:
            interval_ms = float(interval_ms)
        except ValueError:
            interval_ms = None

    return {
        "lap": lap_number,
        "driver_number": driver_number,
        "gap_to_leader": interval_ms,
        "track_status": lap.get("track_status"),
        "position": lap.get("position"),
        "time": lap.get("time"),
    }


def identify_undercut_window(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Look for a live situation where P1-P2 gap falls below 2.0 seconds."""
    valid_rows = [row for row in rows if row.get("gap_to_leader") is not None]
    if not valid_rows:
        return None

    sorted_rows = sorted(valid_rows, key=lambda row: (row.get("lap") or 0, row.get("position") or 999))
    if len(sorted_rows) < 2:
        return None

    p1 = sorted_rows[0]
    p2 = next((row for row in sorted_rows[1:] if row.get("driver_number") != p1.get("driver_number")), None)
    if p2 is None:
        return None

    gap = p2.get("gap_to_leader")
    if gap is None:
        return None

    if gap < 2.0:
        return {
            "lap_number": p2.get("lap"),
            "driver_number": p2.get("driver_number"),
            "gap": gap,
        }

    return None


def parse_track_status(rows: List[Dict[str, Any]]) -> Optional[str]:
    """Return the active race control flag if present."""
    statuses = {str(row.get("track_status")).strip().lower() for row in rows if row.get("track_status") is not None}
    if "vsc" in statuses:
        return "VSC"
    if "sc" in statuses:
        return "SC"
    if "yellow" in statuses:
        return "YELLOW"
    return None


def get_flag_message(status: str) -> str:
    if status == "VSC":
        return "Virtual Safety Car Deployed. Pit stop loss reduced to 12.5s."
    if status == "SC":
        return "Safety Car Deployed. Pit stop loss reduced to 12.5s."
    if status == "YELLOW":
        return "Yellow flag sector warning. Track position is protected."
    return "Track status update."


def log_event(message: str, **extra: Any) -> None:
    payload = {"ts": datetime.now(timezone.utc).isoformat(), "message": message}
    if extra:
        payload.update(extra)
    print(json.dumps(payload, separators=(",", ":")))


async def push_live_event(event_type: str, message: str, **extra: Any) -> None:
    try:
        from backend.main import emit_live_event

        await emit_live_event(event_type, message, **extra)
    except Exception:
        log_event(message, type=event_type, **extra)


async def main() -> None:
    """Poll OpenF1 live laps and emit race telemetry events to the live stream."""
    last_alert_signature: Optional[tuple[str, Any]] = None

    while True:
        try:
            raw_rows = await fetch_live_laps()
            normalized = [normalize_lap(row) for row in raw_rows]

            if not normalized:
                last_alert_signature = None
                await asyncio.sleep(POLL_INTERVAL_SECONDS)
                continue

            target = identify_undercut_window(normalized)
            if target:
                signature = ("undercut", target["lap_number"], target["driver_number"])
                if signature != last_alert_signature:
                    message = "Undercut window OPEN."
                    log_event(
                        "[LIVE RADAR] Lap {lap_number} | Undercut Window OPEN for Driver {driver_number}".format(
                            lap_number=target["lap_number"],
                            driver_number=target["driver_number"],
                        ),
                        gap_to_p1=target["gap"],
                        driver_number=target["driver_number"],
                        lap_number=target["lap_number"],
                    )
                    await push_live_event(
                        "UNDERCUT_ALERT",
                        message,
                        lap=target["lap_number"],
                        driver=target["driver_number"],
                        gap_to_p1=target["gap"],
                    )
                    last_alert_signature = signature

            track_status = parse_track_status(normalized)
            if track_status:
                signature = ("flag", track_status)
                if signature != last_alert_signature:
                    message = get_flag_message(track_status)
                    log_event(
                        "[LIVE RADAR] Track status alert | {flag} deployed".format(flag=track_status),
                        track_status=track_status,
                    )
                    await push_live_event(
                        "TRACK_FLAG",
                        message,
                        status=track_status,
                    )
                    last_alert_signature = signature
            else:
                last_alert_signature = None

        except Exception as exc:
            log_event("[LIVE RADAR] Polling error", error=str(exc), error_type=type(exc).__name__)

        await asyncio.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("[LIVE RADAR] Stopped by user")
        raise SystemExit(0)
