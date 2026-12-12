from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "outputs" / "module5" / "anomaly_results.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "module6"

HIGH_CUMULATIVE_PERCENT = 80.0
MEDIUM_CUMULATIVE_PERCENT = 95.0


def run_module6():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Module 5 output not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)
    required = [
        "machine_id",
        "machine_type",
        "excess_co2_kg",
        "excess_energy_kwh",
        "is_anomaly",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Module 5 output is missing columns: {missing}"
        )

    if df.empty:
        raise ValueError("Module 5 output contains no records.")

    df = df.dropna(subset=["machine_id", "machine_type"]).copy()

    if df.empty:
        raise ValueError(
            "No records have valid machine_id and machine_type values."
        )

    for col in ["excess_co2_kg", "excess_energy_kwh"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[["excess_co2_kg", "excess_energy_kwh"]] = (
        df[["excess_co2_kg", "excess_energy_kwh"]]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
        .clip(lower=0)
    )

    df["is_anomaly"] = (
        df["is_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    aggregation = {
        "observations": ("machine_id", "size"),
        "anomaly_count": ("is_anomaly", "sum"),
        "excess_co2_kg": ("excess_co2_kg", "sum"),
        "excess_energy_kwh": ("excess_energy_kwh", "sum"),
    }

    if "co2_actual_kg" in df.columns:
        df["co2_actual_kg"] = pd.to_numeric(
            df["co2_actual_kg"], errors="coerce"
        )
        aggregation["actual_co2_kg"] = ("co2_actual_kg", "sum")

    if "expected_co2_kg" in df.columns:
        df["expected_co2_kg"] = pd.to_numeric(
            df["expected_co2_kg"], errors="coerce"
        )
        aggregation["expected_co2_kg"] = ("expected_co2_kg", "sum")

    summary = df.groupby(
        ["machine_id", "machine_type"],
        as_index=False,
        dropna=False,
    ).agg(**aggregation)

    if summary.empty:
        raise ValueError("Machine aggregation produced no ranking records.")

    summary["anomaly_rate_percent"] = (
        100 * summary["anomaly_count"] / summary["observations"]
    )

    total_excess_co2 = summary["excess_co2_kg"].sum()

    summary = summary.sort_values(
        ["excess_co2_kg", "anomaly_count", "excess_energy_kwh"],
        ascending=False,
    ).reset_index(drop=True)

    if total_excess_co2 > 0:
        summary["emission_contribution_percent"] = (
            100 * summary["excess_co2_kg"] / total_excess_co2
        )

        summary["cumulative_contribution_percent"] = (
            summary["emission_contribution_percent"].cumsum()
        )

        previous = (
            summary["cumulative_contribution_percent"]
            - summary["emission_contribution_percent"]
        )

        summary["hotspot_level"] = np.select(
            [
                previous < HIGH_CUMULATIVE_PERCENT,
                previous < MEDIUM_CUMULATIVE_PERCENT,
            ],
            ["High", "Medium"],
            default="Low",
        )

        summary["ranking_basis"] = "Excess CO2 emissions"

    else:
        summary["emission_contribution_percent"] = 0.0
        summary["cumulative_contribution_percent"] = 0.0
        summary["hotspot_level"] = "Review - no excess CO2"
        summary["ranking_basis"] = "Anomaly count; no excess CO2"

        summary = summary.sort_values(
            ["anomaly_count", "excess_energy_kwh"],
            ascending=False,
        ).reset_index(drop=True)

    summary["rank"] = np.arange(1, len(summary) + 1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ranking_path = OUTPUT_DIR / "hotspot_ranking.csv"
    report_path = OUTPUT_DIR / "hotspot_summary.csv"

    summary.to_csv(ranking_path, index=False)

    report_columns = [
        "rank",
        "machine_id",
        "machine_type",
        "hotspot_level",
        "excess_co2_kg",
        "emission_contribution_percent",
        "cumulative_contribution_percent",
        "excess_energy_kwh",
        "anomaly_count",
        "anomaly_rate_percent",
    ]

    summary[report_columns].to_csv(report_path, index=False)

    print("Ranked machines:", len(summary))
    print(f"Total excess CO2: {total_excess_co2:,.2f} kg")
    print("Ranking saved:", ranking_path)
    print("Summary saved:", report_path)
    print("Module 6 completed successfully.")

    return summary


if __name__ == "__main__":
    run_module6()