from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(r"D:\Project -CO2\OptiCarbon")
HISTORY_PATH = (BASE_DIR / "data" / "preprocessed" / "co2_plant_processed.csv")
INPUT_PATH = (BASE_DIR / "outputs" / "module4" / "next_hour_results.csv")
OUTPUT_DIR = BASE_DIR / "outputs" / "module5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ENERGY_LIMIT_PERCENT = 10.0
CO2_LIMIT_PERCENT = 10.0

CONTEXT_FEATURES = [
    "load_percent",
    "temperature_c",
    "efficiency_percent",
]

LOWER_QUANTILE = 0.01
UPPER_QUANTILE = 0.99
MIN_GROUP_SAMPLES = 30


def run_module5():
    for path in (HISTORY_PATH, INPUT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
    history = pd.read_csv(HISTORY_PATH)
    df = pd.read_csv(INPUT_PATH)

    required = [
    "machine_id",
    "machine_type",
    "expected_energy_kwh_eq",
    "energy_residual_kwh",
    "excess_energy_percent",
    "expected_co2_kg",
    "co2_residual_kg",
    "excess_co2_percent",

    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Module 4 output is missing columns: {missing}")
    
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )

    df = df.dropna(subset=["machine_id", "machine_type"]).copy()

    if df.empty:
        raise ValueError("No valid Module 4 records are available.")

    NUMERIC_COLUMNS = [
        "energy_residual_kwh",
        "excess_energy_percent",
        "co2_residual_kg",
        "excess_co2_percent",
    ]

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )


    df["energy_deviation_anomaly"] = (
        df["excess_energy_percent"] > ENERGY_LIMIT_PERCENT
    ).fillna(False)

    df["co2_deviation_anomaly"] = (
        df["excess_co2_percent"] > CO2_LIMIT_PERCENT
    ).fillna(False)


   
    history["machine_type"] = history["machine_type"].astype("string")
    df["machine_type"] = df["machine_type"].astype("string")

    available_features = [
        col for col in CONTEXT_FEATURES
        if col in history.columns and col in df.columns
    ]

    for col in available_features:
        history[col] = pd.to_numeric(history[col], errors="coerce")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    history = history.replace([np.inf, -np.inf], np.nan)

    context_flags = []

    for feature in available_features:
        valid_history = history.dropna(
            subset=["machine_type", feature]
        )

        if valid_history.empty:
            print(f"Skipping {feature}: no valid historical values.")
            continue

        global_low = valid_history[feature].quantile(LOWER_QUANTILE)
        global_high = valid_history[feature].quantile(UPPER_QUANTILE)

        group_stats = valid_history.groupby("machine_type")[feature].agg(
            ["count", lambda s: s.quantile(LOWER_QUANTILE),
            lambda s: s.quantile(UPPER_QUANTILE)]
        )

        group_stats.columns = ["count", "low", "high"]

        low_map = {}
        high_map = {}

        for machine_type, row in group_stats.iterrows():
            if row["count"] >= MIN_GROUP_SAMPLES:
                low_map[machine_type] = row["low"]
                high_map[machine_type] = row["high"]
            else:
                low_map[machine_type] = global_low
                high_map[machine_type] = global_high

        lower = df["machine_type"].map(low_map).fillna(global_low)
        upper = df["machine_type"].map(high_map).fillna(global_high)

        flag_name = f"{feature}_anomaly"

        df[flag_name] = (
            df[feature].notna()
            & ((df[feature] < lower) | (df[feature] > upper))
        )

        context_flags.append(flag_name)


    flag_columns = [
        "energy_deviation_anomaly",
        "co2_deviation_anomaly",
    ] + context_flags

    df["anomaly_count"] = df[flag_columns].sum(axis=1)

    df["is_anomaly"] = df["anomaly_count"] > 0

    df["anomaly_reasons"] = df.apply(
        lambda row: "; ".join(
            col.replace("_anomaly", "").replace("_", " ").title()
            for col in flag_columns
            if bool(row[col])
        ) or "Normal",
        axis=1,
    )

    if available_features:
        df["missing_context_count"] = df[
            available_features
        ].isna().sum(axis=1)
    else:
        df["missing_context_count"] = 0

    df["anomaly_status"] = np.where(
        df["is_anomaly"], "Anomaly", "Normal"
    )
    df["excess_energy_kwh"] = (
        pd.to_numeric(df["energy_residual_kwh"], errors="coerce")
        .clip(lower=0)
    )

    df["excess_co2_kg"] = (
        pd.to_numeric(df["co2_residual_kg"], errors="coerce")
        .clip(lower=0)
    )
    metrics_to_clean = [
        "expected_energy_kwh_eq",
        "energy_residual_kwh",
        "excess_energy_percent",
        "expected_co2_kg",
        "co2_residual_kg",
        "excess_co2_percent",
    ]

    for col in metrics_to_clean:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    detail_path = OUTPUT_DIR / "anomaly_results.csv"
    df.to_csv(detail_path, index=False)


    summary = df.groupby(
        ["machine_id", "machine_type"], as_index=False
    ).agg(
        observations=("machine_id", "size"),
        anomaly_count=("is_anomaly", "sum"),
        energy_deviation_anomalies=("energy_deviation_anomaly", "sum"),
        co2_deviation_anomalies=("co2_deviation_anomaly", "sum"),
        excess_energy_kwh=("excess_energy_kwh", "sum"),
        excess_co2_kg=("excess_co2_kg", "sum"),
    )

    summary["anomaly_rate_percent"] = (
        100 * summary["anomaly_count"] / summary["observations"]
    )

    summary_path = OUTPUT_DIR / "machine_anomaly_summary.csv"
    summary.to_csv(summary_path, index=False)


    total = len(df)
    anomalies = int(df["is_anomaly"].sum())
    normal = total - anomalies

    print("\n" + "=" * 65)
    print("OPTICARBON - MODULE 5: ANOMALY DETECTION")
    print("=" * 65)

    print(f"Records analysed : {total:,}")
    print(f"Anomalies found  : {anomalies:,}")
    print(f"Normal records   : {normal:,}")

    print(
        f"Anomaly rate     : "
        f"{anomalies / total * 100:.2f}%"
        if total else "Anomaly rate     : 0.00%"
    )

    print("\nAnomaly reasons:")

    if anomalies:
        print(
            df.loc[
                df["is_anomaly"], "anomaly_reasons"
            ].value_counts().to_string()
        )
    else:
        print("No anomalies detected.")

    print("\nSaved files:")
    print(f"Detailed results : {detail_path}")
    print(f"Machine summary  : {summary_path}")

    print("\nModule 5 completed successfully.")

    return df, summary


if __name__ == "__main__":
    run_module5()