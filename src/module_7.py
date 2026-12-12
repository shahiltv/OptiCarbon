
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "outputs" / "module5" / "anomaly_results.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "module7"

CARBON_PRICE_INR_PER_TONNE = 2000.0
ENERGY_PRICE_INR_PER_KWH = 8.0

DETAIL_OUTPUT_PATH = OUTPUT_DIR / "financial_valuation.csv"
RANKING_OUTPUT_PATH = OUTPUT_DIR / "financial_ranking.csv"
SUMMARY_OUTPUT_PATH = OUTPUT_DIR / "financial_summary.csv"


def run_module7():
    for name, value in [
        ("CARBON_PRICE_INR_PER_TONNE", CARBON_PRICE_INR_PER_TONNE),
        ("ENERGY_PRICE_INR_PER_KWH", ENERGY_PRICE_INR_PER_KWH),
    ]:
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Module 5 output not found: {INPUT_PATH}. "
            "Run Module 5 first."
        )

    df = pd.read_csv(INPUT_PATH)

    if df.empty:
        raise ValueError("Module 5 output contains no records.")

    required = [
        "machine_id",
        "machine_type",
        "excess_co2_kg",
        "excess_energy_kwh",
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["source_record_number"] = np.arange(1, len(df) + 1)

    for col in ["machine_id", "machine_type"]:
        df[col] = df[col].astype("string").str.strip()

    invalid_machine = (
        df["machine_id"].isna()
        | df["machine_type"].isna()
        | df["machine_id"].eq("")
        | df["machine_type"].eq("")
    )

    if invalid_machine.any():
        raise ValueError(
            f"{int(invalid_machine.sum())} records have invalid machine IDs "
            "or machine types."
        )

    numeric_columns = ["excess_co2_kg", "excess_energy_kwh"]
    invalid_counts = {}

    for col in numeric_columns:
        values = pd.to_numeric(df[col], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)

        invalid_counts[col] = int(values.isna().sum())
        df[col] = values.fillna(0).clip(lower=0)

    df["excess_co2_tonnes"] = df["excess_co2_kg"] / 1000

    df["carbon_value_inr"] = (
        df["excess_co2_tonnes"] * CARBON_PRICE_INR_PER_TONNE
    )

    df["excess_energy_cost_inr"] = (
        df["excess_energy_kwh"] * ENERGY_PRICE_INR_PER_KWH
    )

    df["estimated_total_financial_impact_inr"] = (
        df["carbon_value_inr"] + df["excess_energy_cost_inr"]
    )

    df["carbon_price_inr_per_tonne"] = CARBON_PRICE_INR_PER_TONNE
    df["energy_price_inr_per_kwh"] = ENERGY_PRICE_INR_PER_KWH

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DETAIL_OUTPUT_PATH, index=False)

    ranking = df.groupby(
        ["machine_id", "machine_type"],
        as_index=False,
        dropna=False,
    ).agg(
        observations=("machine_id", "size"),
        excess_co2_kg=("excess_co2_kg", "sum"),
        excess_co2_tonnes=("excess_co2_tonnes", "sum"),
        excess_energy_kwh=("excess_energy_kwh", "sum"),
        carbon_value_inr=("carbon_value_inr", "sum"),
        excess_energy_cost_inr=("excess_energy_cost_inr", "sum"),
        estimated_total_financial_impact_inr=(
            "estimated_total_financial_impact_inr", "sum"
        ),
    )

    if "is_anomaly" in df.columns:
        anomaly_flag = (
            df["is_anomaly"]
            .astype("string")
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes", "y"])
        )

        df["_anomaly_flag"] = anomaly_flag.astype(int)

        anomaly_summary = df.groupby(
            ["machine_id", "machine_type"],
            as_index=False,
        ).agg(
            anomaly_count=("_anomaly_flag", "sum")
        )

        ranking = ranking.merge(
            anomaly_summary,
            on=["machine_id", "machine_type"],
            how="left",
            validate="one_to_one",
        )

        ranking["anomaly_rate_percent"] = (
            100 * ranking["anomaly_count"] / ranking["observations"]
        )
    else:
        ranking["anomaly_count"] = 0
        ranking["anomaly_rate_percent"] = 0.0

    ranking = ranking.sort_values(
        [
            "estimated_total_financial_impact_inr",
            "carbon_value_inr",
            "excess_energy_cost_inr",
        ],
        ascending=False,
    ).reset_index(drop=True)

    ranking["financial_rank"] = np.arange(1, len(ranking) + 1)

    total_impact = ranking[
        "estimated_total_financial_impact_inr"
    ].sum()

    if total_impact > 0:
        ranking["financial_contribution_percent"] = (
            100 * ranking["estimated_total_financial_impact_inr"]
            / total_impact
        )

        ranking["cumulative_financial_contribution_percent"] = (
            ranking["financial_contribution_percent"].cumsum()
        )
    else:
        ranking["financial_contribution_percent"] = 0.0
        ranking["cumulative_financial_contribution_percent"] = 0.0

    ranking.to_csv(RANKING_OUTPUT_PATH, index=False)

    summary = pd.DataFrame([{
        "records_analysed": len(df),
        "machines_ranked": ranking["machine_id"].nunique(),
        "carbon_price_inr_per_tonne": CARBON_PRICE_INR_PER_TONNE,
        "energy_price_inr_per_kwh": ENERGY_PRICE_INR_PER_KWH,
        "total_excess_co2_kg": df["excess_co2_kg"].sum(),
        "total_excess_co2_tonnes": df["excess_co2_tonnes"].sum(),
        "total_excess_energy_kwh": df["excess_energy_kwh"].sum(),
        "estimated_carbon_value_inr": df["carbon_value_inr"].sum(),
        "estimated_excess_energy_cost_inr": (
            df["excess_energy_cost_inr"].sum()
        ),
        "estimated_total_financial_impact_inr": total_impact,
        "records_with_invalid_or_missing_excess_co2": (
            invalid_counts["excess_co2_kg"]
        ),
        "records_with_invalid_or_missing_excess_energy": (
            invalid_counts["excess_energy_kwh"]
        ),
        "valuation_note": (
            "Scenario estimate only; not necessarily a realized loss, "
            "tax liability, or carbon-credit revenue."
        ),
    }])

    summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

    print("Module 7 financial valuation completed.")
    print(f"Estimated total impact: ₹{total_impact:,.2f}")
    print(f"Saved: {DETAIL_OUTPUT_PATH}")
    print(f"Saved: {RANKING_OUTPUT_PATH}")
    print(f"Saved: {SUMMARY_OUTPUT_PATH}")

    return summary, ranking, df


if __name__ == "__main__":
    run_module7()
