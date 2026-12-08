from typing import Dict


def calculate_rejoin_position(
    driver_total_time: float,
    pit_loss_seconds: float = 22.5,
    rivals_times_dict: Dict[str, float] | None = None,
) -> Dict[str, float | int | bool]:
    """
    Estimate the projected race position after a pit stop.

    Parameters
    ----------
    driver_total_time : float
        The driver's total race time before the pit stop.
    pit_loss_seconds : float, default 22.5
        Time added for the stop. Use 12.5 for VSC/SC situations.
    rivals_times_dict : dict[str, float] | None
        Mapping of rival names to cumulative times on track.

    Returns
    -------
    dict
        Contains projected_position, rejoin_gap, and in_dirty_air.
    """
    if rivals_times_dict is None:
        rivals_times_dict = {}

    adjusted_driver_time = driver_total_time + pit_loss_seconds
    ordered_rivals = sorted(rivals_times_dict.items(), key=lambda item: item[1])

    projected_position = 1
    rejoin_gap = 0.0
    in_dirty_air = False

    for _, rival_time in ordered_rivals:
        if adjusted_driver_time > rival_time:
            projected_position += 1
        else:
            break

    for _, rival_time in ordered_rivals:
        gap = rival_time - adjusted_driver_time
        if gap > 0 and gap <= 1.5:
            in_dirty_air = True
            rejoin_gap = gap
            break

    if not in_dirty_air and ordered_rivals:
        nearest_rival = min(ordered_rivals, key=lambda item: abs(item[1] - adjusted_driver_time))
        rejoin_gap = abs(nearest_rival[1] - adjusted_driver_time)

    if not ordered_rivals:
        projected_position = 1
        rejoin_gap = 0.0
        in_dirty_air = False

    return {
        "projected_position": projected_position,
        "rejoin_gap": float(rejoin_gap),
        "in_dirty_air": bool(in_dirty_air),
    }


def apply_dirty_air_penalty(
    rejoin_result: Dict[str, float | int | bool],
    penalty_seconds: float = 0.8,
    laps_affected: int = 2,
) -> Dict[str, float | int | bool]:
    """Apply a dirty-air pace penalty over the next 2 laps when the driver rejoins close to a rival."""
    result = dict(rejoin_result)

    if result.get("in_dirty_air"):
        result["dirty_air_penalty_seconds"] = penalty_seconds
        result["laps_affected"] = laps_affected
        result["total_dirty_air_penalty_seconds"] = penalty_seconds * laps_affected
    else:
        result["dirty_air_penalty_seconds"] = 0.0
        result["laps_affected"] = 0
        result["total_dirty_air_penalty_seconds"] = 0.0

    return result
