from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
                
#Paths
BASE_DIR = Path(r"D:\Project -CO2\OptiCarbon")
HISTORY_PATH = BASE_DIR / "data" / "preprocessed" / "co2_plant_processed.csv"
MODEL_PATH = BASE_DIR / "models" / "module3" / "module_3_models.joblib"
OUTPUT_DIR = BASE_DIR / "outputs" / "module4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOLERANCE_PERCENT = 5.0
ENERGY_TARGET = "total_energy_kwh_eq"
CARBON_TARGET = "co2_actual_kg"


def run_module4(incoming):
    incoming = incoming.copy()
    
    history = pd.read_csv(HISTORY_PATH)
    history["timestamp"] = pd.to_datetime(
        history["timestamp"],
        errors="coerce",
        utc=True
    )
    history = history.dropna(subset=["timestamp"]).copy()
    
    if history.empty:
        raise ValueError("Historical data contains no valid timestamps.")

    models = joblib.load(MODEL_PATH)

    for target in (ENERGY_TARGET, CARBON_TARGET):
        if target not in models:
            raise KeyError(f"Saved model bundle is missing '{target}'.")

    def prepare_data(data, label):
        data = data.copy()
        required = ["timestamp", "machine_id", "machine_type", ENERGY_TARGET]
        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"{label} data is missing columns: {missing}")

        if CARBON_TARGET not in data.columns:
            if "co2_emission_kg" in data.columns:
                data[CARBON_TARGET] = data["co2_emission_kg"]
            else:
                raise ValueError(
                    f"{label} data needs '{CARBON_TARGET}' or 'co2_emission_kg'."
                )

        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce",
            utc=True
        )
        data["machine_id"] = data["machine_id"].astype("string")
        data["machine_type"] = data["machine_type"].astype("string")
        for col in (ENERGY_TARGET, CARBON_TARGET):
            data[col] = pd.to_numeric(data[col], errors="coerce")

        data = data.dropna(
            subset=["timestamp", "machine_id", "machine_type", ENERGY_TARGET, CARBON_TARGET]
        ).copy()
        
        if data.empty:
            raise ValueError(f"{label} data has no valid rows or unparseable timestamps.")
        return data

    incoming = prepare_data(incoming, "Incoming").reset_index(drop=True)

    if "record_id" not in incoming.columns:
        incoming["record_id"] = [f"M4-{i:06d}" for i in range(1, len(incoming) + 1)]
    else:
        incoming["record_id"] = incoming["record_id"].astype("string")

    incoming["machine_id"] = incoming["machine_id"].astype(str)
    incoming["machine_type"] = incoming["machine_type"].astype(str)
    incoming["_source_row"] = np.arange(len(incoming))
    incoming["_is_incoming"] = 1

    history["machine_id"] = history["machine_id"].astype(str)
    history["machine_type"] = history["machine_type"].astype(str)
    history["_source_row"] = -1
    history["_is_incoming"] = 0

    history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce", utc=True)
    incoming["timestamp"] = pd.to_datetime(incoming["timestamp"], errors="coerce", utc=True)

    history = history.dropna(subset=["timestamp"]).copy()
    incoming = incoming.dropna(subset=["timestamp"]).copy()

    if incoming.empty:
        raise ValueError("Incoming data contains no valid timestamps.")
    if history.empty:
        raise ValueError("Historical data contains no valid timestamps.")

    first_input_time = incoming["timestamp"].min()

    print("\nTIMESTAMP VALIDATION")
    print("History dtype:", history["timestamp"].dtype)
    print("Incoming dtype:", incoming["timestamp"].dtype)
    print("First input timestamp:", first_input_time)

    history = history.loc[
        history["timestamp"] < first_input_time
    ].copy()

    if history.empty:
        raise ValueError(
            "No historical rows precede the incoming timestamps. "
            "Check the input dates."
        )
    combined = pd.concat([history, incoming], ignore_index=True, sort=False)
    combined = combined.sort_values(
        ["machine_id", "timestamp", "_is_incoming"], kind="stable"
    ).reset_index(drop=True)

    
    ts = combined["timestamp"]

    combined["hour"] = ts.dt.hour
    combined["day_of_week"] = ts.dt.dayofweek
    combined["day_of_month"] = ts.dt.day
    combined["month"] = ts.dt.month
    combined["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)

    combined["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    combined["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    combined["day_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    combined["day_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)

    energy = combined.groupby("machine_id", sort=False)[ENERGY_TARGET]

    combined["energy_lag1"] = energy.shift(1)
    combined["energy_lag24"] = energy.shift(24)

    combined["energy_roll24h"] = energy.transform(
        lambda s: s.shift(1).rolling(24, min_periods=1).mean()
    )

    combined["energy_roll7d"] = energy.transform(
        lambda s: s.shift(1).rolling(168, min_periods=1).mean()
    )

    carbon = combined.groupby("machine_id", sort=False)[CARBON_TARGET]

    combined["co2_lag1"] = carbon.shift(1)
    combined["co2_lag24"] = carbon.shift(24)

    combined["co2_roll24h"] = carbon.transform(
        lambda s: s.shift(1).rolling(24, min_periods=1).mean()
    )

    combined["co2_roll7d"] = carbon.transform(
        lambda s: s.shift(1).rolling(168, min_periods=1).mean()
    )
    combined["_original_machine_id"] = combined["machine_id"]
    combined["_original_machine_type"] = combined["machine_type"]

    combined = pd.get_dummies(
        combined,
        columns=["machine_id", "machine_type"],
        dtype=int
    )

    prediction_data = combined.loc[
        combined["_is_incoming"] == 1
    ].copy()

    prediction_data["machine_id"] = prediction_data["_original_machine_id"]
    prediction_data["machine_type"] = prediction_data["_original_machine_type"]
    if prediction_data.empty:
        raise ValueError("No incoming records remain after feature preparation.")

 
    print("\nMODULE 4 FEATURE CHECK")
    print("day_of_month in prediction_data:",
          "day_of_month" in prediction_data.columns)
    print(
        prediction_data[
            ["timestamp", "day_of_month"]
        ].head()
    )
    print(
        "Missing day_of_month values:",
        prediction_data["day_of_month"].isna().sum()
    )



    for target in (ENERGY_TARGET, CARBON_TARGET):
        model = models[target]
        if not hasattr(model, "feature_names_in_"):
            raise ValueError(
                f"Model '{target}' has no feature_names_in_. Use the feature list "
                "from the original Module 3 training script."
            )

        features = list(model.feature_names_in_)

        X = prediction_data.reindex(columns=features, fill_value=0)

        X = X.replace([np.inf, -np.inf], np.nan)

        if X.isna().any().any():
            missing_columns = X.columns[X.isna().any()].tolist()
            raise ValueError(
                f"Missing or invalid values in model features for '{target}': "
                f"{missing_columns}"
            )

        prediction = model.predict(X)
        if not np.isfinite(prediction).all():
            raise ValueError(f"Non-finite predictions produced for '{target}'.")
        prediction = np.maximum(prediction, 0)

        if target == ENERGY_TARGET:
            prediction_data["expected_energy_kwh_eq"] = prediction
        else:
            prediction_data["expected_co2_kg"] = prediction
    
 
    # Actual vs expected 
    prediction_data["energy_residual_kwh"] = (
        prediction_data[ENERGY_TARGET] - prediction_data["expected_energy_kwh_eq"]
    )
    prediction_data["co2_residual_kg"] = (
        prediction_data[CARBON_TARGET] - prediction_data["expected_co2_kg"]
    )
    prediction_data["excess_energy_kwh"] = prediction_data["energy_residual_kwh"].clip(lower=0)
    prediction_data["excess_co2_kg"] = prediction_data["co2_residual_kg"].clip(lower=0)

    prediction_data["excess_energy_percent"] = np.where(
        prediction_data["expected_energy_kwh_eq"] > 1e-10,
        100 * prediction_data["energy_residual_kwh"] / prediction_data["expected_energy_kwh_eq"],
        np.nan,
    )
    prediction_data["excess_co2_percent"] = np.where(
        prediction_data["expected_co2_kg"] > 1e-10,
        100 * prediction_data["co2_residual_kg"] / prediction_data["expected_co2_kg"],
        np.nan,
    )

    threshold = prediction_data["expected_co2_kg"].abs() * TOLERANCE_PERCENT / 100
    prediction_data["performance_status"] = np.select(
        [
            prediction_data["co2_residual_kg"] > threshold,
            prediction_data["co2_residual_kg"] < -threshold,
        ],
        ["Worse than expected", "Better than expected"],
        default="Near expected",
    )


    all_model_features = set()
    for target in (ENERGY_TARGET, CARBON_TARGET):
        all_model_features.update(getattr(models[target], "feature_names_in_", []))
    for column, prefix in (("machine_id", "machine_id_"), ("machine_type", "machine_type_")):
        known = {name[len(prefix):] for name in all_model_features if name.startswith(prefix)}
        unseen = sorted(set(incoming[column].astype(str)) - known) if known else []
        if unseen:
            warnings.warn(
                f"Unseen {column} value(s): {unseen}. The corresponding one-hot columns "
                "will be zero; predictions may be less reliable.",
                UserWarning,
            )


    source_columns = [
        col for col in incoming.columns
        if not col.startswith("_") and col in prediction_data.columns
    ]
    calculated_columns = [
        "expected_energy_kwh_eq", "energy_residual_kwh", "excess_energy_kwh",
        "excess_energy_percent", "expected_co2_kg", "co2_residual_kg",
        "excess_co2_kg", "excess_co2_percent", "performance_status",
    ]
    for optional in ("is_anomaly_ground_truth", "anomaly_type"):
        if optional in prediction_data.columns:
            calculated_columns.append(optional)

    detail_columns = list(dict.fromkeys(source_columns + calculated_columns))
    detail = prediction_data[detail_columns].copy()
    detail_path = OUTPUT_DIR / "next_hour_results.csv"
    detail.to_csv(detail_path, index=False)



    summary = detail.groupby(["machine_id", "machine_type"], as_index=False).agg(
        observations=("record_id", "count"),
        actual_energy_kwh=(ENERGY_TARGET, "sum"),
        expected_energy_kwh=("expected_energy_kwh_eq", "sum"),
        energy_residual_kwh=("energy_residual_kwh", "sum"),
        excess_energy_kwh=("excess_energy_kwh", "sum"),
        actual_co2_kg=(CARBON_TARGET, "sum"),
        expected_co2_kg=("expected_co2_kg", "sum"),
        co2_residual_kg=("co2_residual_kg", "sum"),
        excess_co2_kg=("excess_co2_kg", "sum"),
    )
    summary["performance_status"] = np.select(
        [
            summary["co2_residual_kg"] > summary["expected_co2_kg"].abs() * TOLERANCE_PERCENT / 100,
            summary["co2_residual_kg"] < -summary["expected_co2_kg"].abs() * TOLERANCE_PERCENT / 100,
        ],
        ["Worse than expected", "Better than expected"],
        default="Near expected",
    )
    summary_path = OUTPUT_DIR / "machine_summary.csv"
    summary.to_csv(summary_path, index=False)
    return detail

def print_module4_report(detail, summary, history_rows, model_names,
                         detail_path, summary_path):
    print("\n" + "=" * 72)
    print("OPTICARBON - MODULE 4: ACTUAL VS EXPECTED")
    print("=" * 72)
    print(f"Historical rows used : {history_rows:,}")
    print(f"Incoming rows scored : {len(detail):,}")
    print(f"Saved models loaded  : {model_names}")
    print("\nPerformance status:")
    print(detail["performance_status"].value_counts().to_string())
    print("\nMachine summary:")
    print(summary.round(3).to_string(index=False))
    print(f"\nDetailed results: {detail_path}")
    print(f"Machine summary : {summary_path}")
