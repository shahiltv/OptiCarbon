from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib


BASE_DIR = Path(r"D:\Project -CO2\OptiCarbon")
DATA_PATH = BASE_DIR / "data" / "preprocessed" / "co2_plant_processed.csv"
MODEL_DIR = BASE_DIR / "models" / "module3" 
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TEST_SIZE = 0.20
RANDOM_STATE = 42

TARGETS = [
    "total_energy_kwh_eq",
    "co2_actual_kg"
]

ENERGY_TARGET = "total_energy_kwh_eq"
CARBON_TARGET = "co2_actual_kg"

CURRENT_MEASUREMENT_FEATURES = [
    "electricity_kwh",
    "natural_gas_m3",
    "compressed_air_m3",
    "diesel_liters",
    "operating_hours",
    "load_percent",
    "temperature_c",
    "emission_factor_kgco2_per_kwh"
]

SAFE_BASE_FEATURES = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "energy_lag1",
    "energy_lag24",
    "energy_roll24h",
    "energy_roll7d",
]

SAFE_CO2_HISTORY_FEATURES = [
    "co2_lag1",
    "co2_lag24",
    "co2_roll24h",
    "co2_roll7d",
]
df = pd.read_csv(DATA_PATH)


if "timestamp" not in df.columns:
    raise ValueError("The dataset must contain a 'timestamp' column.")


#Chronological train/test split
unique_timestamps = np.sort(df["timestamp"].unique())
split_index = int(len(unique_timestamps) * (1 - TEST_SIZE))
test_start = unique_timestamps[split_index]
train_df = df[df["timestamp"] < test_start].copy()
test_df = df[df["timestamp"] >= test_start].copy()

print("\nTrain rows:", len(train_df))
print("Test rows:", len(test_df))
print("Test starts:", test_start)



categorical_columns = [
    col for col in ["machine_id", "machine_type"]
    if col in df.columns
]

encoded_df = pd.get_dummies(
    df,
    columns=categorical_columns,
    dtype=int
)

train_encoded = encoded_df[encoded_df["timestamp"] < test_start].copy()
test_encoded = encoded_df[encoded_df["timestamp"] >= test_start].copy()

machine_features = [
    col for col in encoded_df.columns
    if col.startswith("machine_id_") or col.startswith("machine_type_")
]


# Feature groups
available_current_features = [
    col for col in CURRENT_MEASUREMENT_FEATURES
    if col in encoded_df.columns
]

available_safe_features = [
    col for col in SAFE_BASE_FEATURES
    if col in encoded_df.columns
]

available_co2_history = [
    col for col in SAFE_CO2_HISTORY_FEATURES
    if col in encoded_df.columns
]

energy_current_features = [
    col for col in available_current_features
    if col != "emission_factor_kgco2_per_kwh"
]

co2_current_features = available_current_features

energy_full_features = (
    available_safe_features
    + machine_features
    + energy_current_features
)

co2_full_features = (
    available_safe_features
    + available_co2_history
    + machine_features
    + co2_current_features
)

energy_safe_features = (
    available_safe_features
    + machine_features
)

co2_safe_features = (
    available_safe_features
    + available_co2_history
    + machine_features
)


#metrics  
def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    nonzero_mask = y_true != 0
    mape = (
        np.mean(
            np.abs(
                (y_true[nonzero_mask] - y_pred[nonzero_mask])
                / y_true[nonzero_mask]
            )
        ) * 100
        if nonzero_mask.any()
        else np.nan
    )

    wape_denominator = np.sum(np.abs(y_true))
    wape = (
        np.sum(np.abs(y_true - y_pred)) / wape_denominator * 100
        if wape_denominator != 0
        else np.nan
    )

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAPE_%": mape,
        "WAPE_%": wape,
    }


results = []
saved_models = {}


def evaluate_model(target, feature_columns):
    feature_columns = [
        col for col in feature_columns
        if col in train_encoded.columns and col in test_encoded.columns
    ]

    if not feature_columns:
        print(f"\nSkipping {target}: no features available.")
        return

    train_data = train_encoded.dropna(subset=[target])
    test_data = test_encoded.dropna(subset=[target])

    X_train = train_data[feature_columns].fillna(0)
    y_train = train_data[target]

    X_test = test_data[feature_columns].fillna(0)
    y_test = test_data[target]

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    saved_models[target] = model
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_metrics = calculate_metrics(y_train, train_pred)
    test_metrics = calculate_metrics(y_test, test_pred)

    results.append({
        "Target": target,
        "Features": len(feature_columns),
        "Train_RMSE": train_metrics["RMSE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Train_R2": train_metrics["R2"],
        "Test_R2": test_metrics["R2"],
        "Test_MAE": test_metrics["MAE"],
        "Test_WAPE_%": test_metrics["WAPE_%"],
    })

    print(f"\n{'=' * 65}")
    print("Feature count:", len(feature_columns))
    print("Train metrics:", train_metrics)
    print("Test metrics: ", test_metrics)


for target in TARGETS:
    if target not in encoded_df.columns:
        print(f"Target missing: {target}")
        continue

    if target == ENERGY_TARGET:
        evaluate_model(
            target,
            energy_full_features        )

    elif target == CARBON_TARGET:
        evaluate_model(
            target,
            co2_full_features
        )

MODEL_PATH = MODEL_DIR / "module_3_models.joblib"
joblib.dump(saved_models, MODEL_PATH)

print("\nAll models saved successfully!")
print("Saved location:", MODEL_PATH)
print("Models:", list(saved_models.keys()))