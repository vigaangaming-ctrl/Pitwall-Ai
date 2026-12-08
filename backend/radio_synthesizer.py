import os
import re
from typing import Any

import requests


SYSTEM_PROMPT = (
    "You are the race strategist for Scuderia Ferrari on the pit wall. "
    "Convert this strategy telemetry data into an authentic, urgent, "
    "2-sentence team radio message instructing the driver on what to do "
    "and explaining the tactical reason. "
    "The time delta is measured against the benchmark: negative values mean the car is quicker than the benchmark, "
    "positive values mean the car is slower than the benchmark. Deltas within 0.3 seconds are effectively level with the benchmark, not quicker or slower. "
    "Use the supplied simulation reasons (traffic, safety-car pit window, tyre cliff, and confidence) when available; "
    "when net_pit_lane_advantage_seconds is supplied, call it a net pit-lane advantage; never invent telemetry."
)


def _fallback_radio_message(
    driver_number: int,
    delta_seconds: float,
    blunder_avoided: bool,
    simulation_context: dict[str, Any] | None = None,
) -> str:
    abs_delta = abs(delta_seconds)
    delta_text = f"{abs_delta:.1f} seconds" if abs_delta >= 1 else "a narrow margin"
    context = simulation_context or {}
    reasons: list[str] = []
    is_exact_benchmark = bool(context.get("is_exact_benchmark"))
    is_dead_heat = abs_delta <= 0.3

    traffic_loss = float(context.get("time_lost_in_traffic") or 0.0)
    traffic_laps = int(context.get("laps_in_traffic") or 0)
    if traffic_loss > 0.1 and traffic_laps:
        blocked_laps = int(context.get("blocked_traffic_laps") or 0)
        traffic_reason = f"traffic cost {traffic_loss:.1f} seconds over {traffic_laps} laps"
        if blocked_laps:
            traffic_reason += f", with {blocked_laps} blocked {'lap' if blocked_laps == 1 else 'laps'}"
        reasons.append(traffic_reason)

    sc_vsc_pit_diff = float(context.get("net_sc_vsc_pit_loss_diff_seconds") or 0.0)
    net_pit_lane_advantage = float(context.get("net_pit_lane_advantage_seconds") or 0.0)
    if net_pit_lane_advantage >= 1.0:
        reasons.append(
            f"net pit-lane advantage is {net_pit_lane_advantage:.1f} seconds versus the executed plan"
        )
    elif abs(sc_vsc_pit_diff) >= 1.0:
        if sc_vsc_pit_diff < 0:
            reasons.append(
                f"SC/VSC pit-loss advantage is {abs(sc_vsc_pit_diff):.1f} seconds versus the executed plan"
            )
        else:
            reasons.append(
                f"SC/VSC pit-loss cost is {sc_vsc_pit_diff:.1f} seconds higher than the executed plan"
            )

    cliff_penalty = float(context.get("total_cliff_penalty_seconds") or 0.0)
    cliff_laps = int(context.get("tyre_cliff_laps_hit") or 0)
    if cliff_laps:
        compounds = [
            str(compound).upper()
            for compound in context.get("tyre_cliff_compounds", [])
            if compound
        ]
        compound_label = f" on {'/'.join(compounds)} tyres" if compounds else ""
        if cliff_penalty > 0:
            reasons.append(
                f"the tyre cliff{compound_label} added {cliff_penalty:.1f} seconds across {cliff_laps} laps"
            )
        else:
            reasons.append(
                f"the tyre cliff{compound_label} was active on {cliff_laps} laps"
            )

    confidence_band = context.get("confidence_band")
    confidence = context.get("confidence_level")
    if confidence_band is not None:
        confidence_text = str(confidence or "estimated").lower()
        reasons.append(
            f"{confidence_text} confidence band: plus or minus {float(confidence_band):.1f} seconds"
        )

    if is_exact_benchmark:
        pace_text = "the plan matches the executed benchmark at 0.0 seconds delta"
        verdict = "We have the same strategy baseline; focus on clean execution."
    elif is_dead_heat:
        pace_text = "the strategy is effectively level with the benchmark"
        verdict = "No meaningful time swing; focus on clean execution."
    elif delta_seconds < 0:
        pace_text = f"we are {delta_text} quicker than the benchmark"
        if blunder_avoided:
            verdict = "This is the move that keeps us on the front foot."
        else:
            verdict = "We are still fighting, but the gap tells us this call needs discipline."
    elif delta_seconds > 0:
        pace_text = f"we are {delta_text} slower than the benchmark"
        if blunder_avoided:
            verdict = "The pace is still live, but we need the cleanest execution to recover the gap."
        else:
            verdict = "We are still fighting, but the gap tells us this call needs discipline."
    else:
        pace_text = "we are matched to the benchmark"
        if blunder_avoided:
            verdict = "This is the move that keeps us on the front foot."
        else:
            verdict = "We are stable, but a clean lap is still needed to defend the plan."

    reason_text = "; ".join(reasons) or "the lap-by-lap model is holding the strategy on plan"
    return (
        f"Driver {driver_number}, this is the pit wall: {pace_text}, with {reason_text}. "
        f"{verdict} Keep the clean line and protect the next strategic window."
    )


def generate_radio_message(
    driver_number: int,
    delta_seconds: float,
    blunder_avoided: bool,
    simulation_context: dict[str, Any] | None = None,
) -> str:
    """Generate a Ferrari-style pit-wall radio call from the strategy telemetry."""
    api_key = os.getenv("OPENAI_API_KEY")
    context = simulation_context or {}
    if (
        not api_key
        or bool(context.get("is_exact_benchmark"))
        or abs(delta_seconds) <= 0.3
        or float(context.get("net_pit_lane_advantage_seconds") or 0.0) >= 1.0
    ):
        return _fallback_radio_message(
            driver_number,
            delta_seconds,
            blunder_avoided,
            simulation_context,
        )

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Driver number: {driver_number}\n"
                    f"Time delta versus Ferrari benchmark: {delta_seconds:.1f} seconds\n"
                    f"Negative is quicker than benchmark; positive is slower than benchmark.\n"
                    f"Blunder avoided: {str(blunder_avoided).lower()}\n"
                    f"Simulation reasons: {simulation_context or {}}"
                ),
            },
        ],
        "temperature": 0.8,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]["content"].strip()
        if not message:
            return _fallback_radio_message(
                driver_number,
                delta_seconds,
                blunder_avoided,
                simulation_context,
            )
        lowered_message = message.lower()
        mentions_neutralization = any(
            phrase in lowered_message
            for phrase in ("safety car", "virtual safety car", "sc/vsc", "vsc", "sc pit")
        ) or bool(re.search(r"\bsc\b", lowered_message))
        if abs(float(context.get("net_sc_vsc_pit_loss_diff_seconds") or 0.0)) < 1.0 and mentions_neutralization:
            return _fallback_radio_message(
                driver_number,
                delta_seconds,
                blunder_avoided,
                simulation_context,
            )
        if int(context.get("tyre_cliff_laps_hit") or 0) and "cliff" not in lowered_message:
            return _fallback_radio_message(
                driver_number,
                delta_seconds,
                blunder_avoided,
                simulation_context,
            )
        if (
            float(context.get("time_lost_in_traffic") or 0.0) > 0.1
            and "traffic" not in lowered_message
        ):
            return _fallback_radio_message(
                driver_number,
                delta_seconds,
                blunder_avoided,
                simulation_context,
            )
        if context.get("confidence_band") is not None and not any(
            marker in lowered_message for marker in ("confidence", "±", "plus or minus")
        ):
            return _fallback_radio_message(
                driver_number,
                delta_seconds,
                blunder_avoided,
                simulation_context,
            )
        return message
    except Exception:
        return _fallback_radio_message(
            driver_number,
            delta_seconds,
            blunder_avoided,
            simulation_context,
        )


def synthesize_radio_message(strategy_data: dict[str, str | float | int]) -> str:
    """Backward-compatible wrapper for older telemetry payloads."""
    driver_number = int(strategy_data.get("driver_number", 16))
    delta_seconds = float(strategy_data.get("time_delta_seconds", 0.0))
    blunder_avoided = bool(strategy_data.get("blunder_avoided", False))
    return generate_radio_message(driver_number, delta_seconds, blunder_avoided)
