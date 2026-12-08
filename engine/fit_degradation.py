from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression


def load_filtered_laps() -> pd.DataFrame:
    csv_path = Path("data") / "leclerc_2022_hungary_quicklaps.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Filtered laps file not found: {csv_path}. Run engine/data_loader.py first."
        )

    df = pd.read_csv(csv_path)
    if "LapTime" not in df.columns or "LapNumber" not in df.columns:
        raise ValueError("Expected LapTime and LapNumber columns in filtered laps data.")

    return df


def main() -> None:
    df = load_filtered_laps().copy()

    df["LapTime"] = pd.to_timedelta(df["LapTime"])
    df["LapTimeSeconds"] = df["LapTime"].dt.total_seconds()
    df["FuelCorrectedLapTimeSeconds"] = df["LapTimeSeconds"] - (0.06 * df["LapNumber"])

    compounds = ["MEDIUM", "HARD"]
    slopes = {}

    plt.figure(figsize=(10, 6))

    for compound in compounds:
        compound_laps = df[df["Compound"] == compound].copy()
        if compound_laps.empty:
            continue

        X = compound_laps[["LapNumber"]]
        y = compound_laps["FuelCorrectedLapTimeSeconds"]

        model = LinearRegression()
        model.fit(X, y)

        slope = model.coef_[0]
        slopes[compound] = float(slope)

        y_pred = model.predict(X)
        plt.scatter(X["LapNumber"], y, label=f"{compound} laps", alpha=0.65)
        plt.plot(X["LapNumber"], y_pred, label=f"{compound} fit: {slope:.6f} s/lap")

    plt.title("Hungary 2022 - Charles Leclerc Degradation")
    plt.xlabel("LapNumber")
    plt.ylabel("Fuel-corrected lap time (s)")
    plt.legend()
    plt.tight_layout()

    output_path = Path("hungary_degradation.png")
    plt.savefig(output_path)
    plt.close()

    print("Degradation slopes (seconds lost per lap):")
    for compound in compounds:
        if compound in slopes:
            print(f"{compound}: {slopes[compound]:.6f} s/lap")

    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()
