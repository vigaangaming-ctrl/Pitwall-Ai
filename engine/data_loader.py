from pathlib import Path

import fastf1


def main() -> None:
    cache_dir = Path("f1_cache")
    cache_dir.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    session = fastf1.get_session(2022, "Hungary", "R")
    session.load(telemetry=False, laps=True, weather=True)

    laps = session.laps.pick_quicklaps()
    driver_laps = laps[laps["DriverNumber"].astype(str) == "16"].copy()

    output_path = Path("data") / "leclerc_2022_hungary_quicklaps.csv"
    output_path.parent.mkdir(exist_ok=True)
    driver_laps[["LapNumber", "Compound", "LapTime", "Stint"]].to_csv(
        output_path,
        index=False,
    )

    print(f"Total quick laps collected for Charles Leclerc: {len(driver_laps)}")
    print(
        driver_laps[["LapNumber", "Compound", "LapTime", "Stint"]]
        .head(5)
    )
    print(f"Saved quick-lap data to: {output_path}")


if __name__ == "__main__":
    main()
