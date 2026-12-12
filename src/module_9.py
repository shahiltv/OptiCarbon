from pathlib import Path
import json
import logging
import re

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingRegressor

BASE_DIR = Path(__file__).resolve().parent.parent

HISTORY_PATH = (
    BASE_DIR / "data" / "preprocessed"
    / "co2_plant_processed.csv"
)

ANOMALY_PATH = (
    BASE_DIR / "outputs" / "module5"
    / "anomaly_results.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "module3"
    / "module_3_models.joblib"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "module9"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIME_COLUMN = "timestamp"
MACHINE_COLUMN = "machine_id"

ENERGY_TARGET = "total_energy_kwh_eq"
CO2_TARGET = "co2_actual_kg"

TARGETS = {
    "energy": ENERGY_TARGET,
    "co2": CO2_TARGET,
}

TOP_FEATURES = 3
BACKGROUND_SIZE = 50
RANDOM_STATE = 42

# PermutationExplainer needs at least 2n+1 evaluations. A multiplier
# above 1 averages over more permutations and gives steadier values.
SHAP_EVAL_MULTIPLIER = 2

LOWER_QUANTILE = 0.01
UPPER_QUANTILE = 0.99
MIN_GROUP_SAMPLES = 30

# Minimum history rows needed to train a machine-specific (or
# machine-type-specific) root-cause model. Below this the pooled
# model is used.
MIN_ROOT_CAUSE_SAMPLES = 100

logger = logging.getLogger(__name__)


# ============================================================
# FEATURE ROLES
# ============================================================
# Roles let downstream modules (Module 10) separate things the plant
# can act on from outcomes, calendar effects and autoregressive terms.

EXPLICIT_ROLES = {
    "load_percent": "demand_condition",
    "temperature_c": "process_condition",
    "efficiency_percent": "outcome",
    "operating_hours": "cumulative",
}

CALENDAR_FEATURES = {
    "hour", "day_of_week", "day_of_month", "month", "is_weekend",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
}

CARRIER_HINTS = (
    "_kwh", "_m3", "_liter", "_litre", "_mj", "gas", "diesel",
    "fuel", "electricity", "steam", "compressed_air",
)


def feature_role(name):

    n = str(name).lower()

    if n in EXPLICIT_ROLES:
        return EXPLICIT_ROLES[n]

    if n.startswith(("machine_id_", "machine_type_")):
        return "identity"

    if n in CALENDAR_FEATURES:
        return "calendar"

    if re.search(r"(^|_)(lag|roll)", n):
        return "autoregressive"

    if any(h in n for h in CARRIER_HINTS):
        return "energy_carrier"

    return "other"


# ============================================================
# RECORD IDENTITY
# ============================================================

def make_record_id(machine, timestamp):
    # Same scheme is used in Module 10, so every table joins on it.
    ts = pd.to_datetime(timestamp, errors="coerce", utc=True)
    stamp = "" if pd.isna(ts) else ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{str(machine).strip()}|{stamp}"


# ============================================================
# HELPERS
# ============================================================

def _normalise_flag(series):
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def _find_column(df, candidates):

    lookup = {
        str(column).lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def _filter_energy_co2_anomalies(anomalies):

    df = anomalies.copy()

    energy_flags = [
        "energy_deviation_anomaly",
        "energy_anomaly",
        "energy_consumption_anomaly",
        "total_energy_kwh_eq_anomaly",
    ]

    co2_flags = [
        "co2_deviation_anomaly",
        "co2_anomaly",
        "co2_emission_anomaly",
        "co2_actual_kg_anomaly",
    ]

    available_flags = [
        col for col in energy_flags + co2_flags
        if col in df.columns
    ]

    flag_mask = pd.Series(False, index=df.index)

    for col in available_flags:
        flag_mask |= _normalise_flag(df[col]).fillna(False)

    reason_mask = pd.Series(False, index=df.index)

    reason_col = _find_column(
        df,
        ["anomaly_reasons", "anomaly_reason"],
    )

    if reason_col:
        reasons = (
            df[reason_col]
            .astype("string")
            .str.lower()
        )

        reason_mask = reasons.str.contains(
            r"energy|co2|carbon dioxide",
            regex=True,
            na=False,
        )

    if not available_flags and reason_col is None:
        raise ValueError(
            "Cannot identify energy/CO2 anomalies. "
            "Check the anomaly flag or anomaly reason columns "
            "in Module 5 output."
        )

    mask = flag_mask | reason_mask

    filtered = df.loc[mask].copy()

    if filtered.empty:
        raise ValueError(
            "No energy or CO2 anomalies found. "
            "Operating-condition-only anomalies were excluded."
        )

    logger.info(
        "Energy/CO2 anomalies selected: %s out of %s",
        len(filtered),
        len(df),
    )

    return filtered


def _load_anomalies():

    if not ANOMALY_PATH.exists():
        raise FileNotFoundError(
            f"Module 5 output not found: {ANOMALY_PATH}"
        )

    df = pd.read_csv(ANOMALY_PATH)

    required = [
        TIME_COLUMN,
        MACHINE_COLUMN,
        "machine_type",
        ENERGY_TARGET,
        CO2_TARGET,
        "is_anomaly",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Module 5 output is missing columns: {missing}"
        )

    df = df.copy().reset_index(drop=True)

    df["_source_row"] = np.arange(len(df))

    df[TIME_COLUMN] = pd.to_datetime(
        df[TIME_COLUMN],
        errors="coerce",
        utc=True,
    )

    df[MACHINE_COLUMN] = (
        df[MACHINE_COLUMN].astype("string").str.strip()
    )

    df["machine_type"] = (
        df["machine_type"].astype("string").str.strip()
    )

    df = df.dropna(
        subset=[TIME_COLUMN, MACHINE_COLUMN, "machine_type"]
    ).copy()

    if df.empty:
        raise ValueError(
            "Module 5 contains no valid incoming records."
        )

    # Stable, deterministic identity shared with Module 10.
    if "record_id" in df.columns:
        df["source_record_id"] = df["record_id"]

    df["record_id"] = [
        make_record_id(machine, timestamp)
        for machine, timestamp in zip(
            df[MACHINE_COLUMN], df[TIME_COLUMN]
        )
    ]

    df["_is_anomaly"] = _normalise_flag(
        df["is_anomaly"]
    ).fillna(False)

    # Keep ALL Module 5 anomalies.
    all_anomalies = df.loc[df["_is_anomaly"]].copy()

    if all_anomalies.empty:
        raise ValueError(
            "Module 5 contains no anomalous records."
        )

    all_anomalies = all_anomalies.sort_values(
        "_source_row"
    ).reset_index(drop=True)

    logger.info(
        "Module 5 records: %s | Total anomalies: %s",
        len(df),
        len(all_anomalies),
    )

    return df, all_anomalies


def _prepare_combined_data(history, incoming):

    history = history.copy().reset_index(drop=True)
    incoming = incoming.copy().reset_index(drop=True)

    required_history = [
        TIME_COLUMN,
        MACHINE_COLUMN,
        "machine_type",
        ENERGY_TARGET,
        CO2_TARGET,
    ]

    missing = [
        column for column in required_history
        if column not in history.columns
    ]

    if missing:
        raise ValueError(
            f"Historical data is missing columns: {missing}"
        )

    history[TIME_COLUMN] = pd.to_datetime(
        history[TIME_COLUMN],
        errors="coerce",
        utc=True,
    )

    history[MACHINE_COLUMN] = history[MACHINE_COLUMN].astype(str)
    history["machine_type"] = history["machine_type"].astype(str)

    history = history.dropna(
        subset=[TIME_COLUMN, MACHINE_COLUMN]
    ).copy()

    incoming = incoming.copy()

    incoming[MACHINE_COLUMN] = incoming[MACHINE_COLUMN].astype(str)
    incoming["machine_type"] = incoming["machine_type"].astype(str)

    incoming[TIME_COLUMN] = pd.to_datetime(
        incoming[TIME_COLUMN],
        errors="coerce",
        utc=True,
    )

    incoming = incoming.dropna(
        subset=[TIME_COLUMN, MACHINE_COLUMN]
    ).copy()

    if history.empty or incoming.empty:
        raise ValueError(
            "Historical or incoming data is empty."
        )

    first_input_time = incoming[TIME_COLUMN].min()

    history = history.loc[
        history[TIME_COLUMN] < first_input_time
    ].copy()

    if history.empty:
        raise ValueError(
            "No historical records precede the incoming batch."
        )

    history["_is_incoming"] = 0
    history["_source_row"] = -1

    incoming["_is_incoming"] = 1

    combined = pd.concat(
        [history, incoming],
        ignore_index=True,
        sort=False,
    )

    combined = combined.sort_values(
        [MACHINE_COLUMN, TIME_COLUMN, "_is_incoming"],
        kind="stable",
    ).reset_index(drop=True)

    ts = combined[TIME_COLUMN]

    combined["hour"] = ts.dt.hour
    combined["day_of_week"] = ts.dt.dayofweek
    combined["day_of_month"] = ts.dt.day
    combined["month"] = ts.dt.month
    combined["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)

    combined["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    combined["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    combined["day_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    combined["day_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)

    energy = combined.groupby(MACHINE_COLUMN, sort=False)[ENERGY_TARGET]

    combined["energy_lag1"] = energy.shift(1)
    combined["energy_lag24"] = energy.shift(24)

    combined["energy_roll24h"] = energy.transform(
        lambda s: s.shift(1).rolling(24, min_periods=1).mean()
    )

    combined["energy_roll7d"] = energy.transform(
        lambda s: s.shift(1).rolling(168, min_periods=1).mean()
    )

    carbon = combined.groupby(MACHINE_COLUMN, sort=False)[CO2_TARGET]

    combined["co2_lag1"] = carbon.shift(1)
    combined["co2_lag24"] = carbon.shift(24)

    combined["co2_roll24h"] = carbon.transform(
        lambda s: s.shift(1).rolling(24, min_periods=1).mean()
    )

    combined["co2_roll7d"] = carbon.transform(
        lambda s: s.shift(1).rolling(168, min_periods=1).mean()
    )

    return combined


def _build_model_features(data, model):

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Saved model does not contain feature_names_in_."
        )

    expected = list(model.feature_names_in_)

    df = data.copy()

    categorical = [
        column
        for column in ["machine_id", "machine_type"]
        if column in df.columns
    ]

    if categorical:
        df = pd.get_dummies(
            df,
            columns=categorical,
            dtype=int,
        )

    for feature in expected:

        if (
            feature not in df.columns
            and feature.startswith(("machine_id_", "machine_type_"))
        ):
            df[feature] = 0

    missing = [
        feature for feature in expected
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            "Required model features could not be reconstructed: "
            + ", ".join(missing)
        )

    X = df[expected].copy()

    for column in X.columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    return X


# ============================================================
# APPROACH 1: SHAP ON THE MODULE 3 MODELS
# ============================================================

def _explain_model(model, X, background, anomalies, target_name):

    if X.empty:
        raise ValueError(
            f"No anomaly records available for {target_name}."
        )

    explainer = shap.PermutationExplainer(
        model.predict,
        background,
    )

    explanation = explainer(
        X,
        max_evals=SHAP_EVAL_MULTIPLIER * (2 * X.shape[1] + 1),
    )

    shap_values = np.squeeze(np.asarray(explanation.values))

    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    predictions = model.predict(X)

    base_values = np.asarray(explanation.base_values).reshape(-1)

    details = []
    summaries = []

    for i in range(len(X)):

        values = shap_values[i]

        ranking = np.argsort(np.abs(values))[::-1]

        anomaly = anomalies.iloc[i]

        machine = anomaly[MACHINE_COLUMN]

        record_id = anomaly.get(
            "record_id",
            make_record_id(machine, anomaly[TIME_COLUMN]),
        )

        top_features = []

        for rank, feature_index in enumerate(
            ranking[:TOP_FEATURES],
            start=1,
        ):

            feature = X.columns[feature_index]
            impact = float(values[feature_index])

            direction = (
                "Positive" if impact > 0
                else "Negative" if impact < 0
                else "Neutral"
            )

            effect = (
                "Increases prediction" if impact > 0
                else "Decreases prediction" if impact < 0
                else "No effect"
            )

            item = {
                "rank": rank,
                "feature": feature,
                "role": feature_role(feature),
                "feature_value": float(X.iloc[i, feature_index]),
                "shap_value": impact,
                "direction": direction,
                "impact": effect,
            }

            top_features.append(item)

            details.append({
                "record_id": record_id,
                "machine_id": machine,
                "target": target_name,
                **item,
            })

        base = (
            float(base_values[i])
            if i < len(base_values)
            else float(base_values[0])
        )

        summaries.append({
            "record_id": record_id,
            "machine_id": machine,
            "machine_type": anomaly.get("machine_type", ""),
            "timestamp": str(anomaly[TIME_COLUMN]),
            "target": target_name,
            "prediction": float(predictions[i]),
            "baseline": base,
            "top_features": top_features,
        })

    return details, summaries, shap_values


# ============================================================
# APPROACH 2: STATISTICAL REFERENCE RANGES
# ============================================================

def _statistical_analysis(history, anomalies):

    results = []

    parameters = {
        "temperature": {
            "column": "temperature_c",
            "flag": "temperature_c_anomaly",
            "unit": "°C",
        },
        "efficiency": {
            "column": "efficiency_percent",
            "flag": "efficiency_percent_anomaly",
            "unit": "%",
        },
    }

    if history.empty or anomalies.empty:
        logger.warning(
            "Approach 2 skipped: history=%s, anomalies=%s",
            len(history), len(anomalies),
        )
        return results

    reason_col = _find_column(
        anomalies,
        ["anomaly_reasons", "anomaly_reason"],
    )

    for name, config in parameters.items():

        column = config["column"]
        flag = config["flag"]

        if column not in history.columns:
            logger.warning("Missing historical column: %s", column)
            continue

        if column not in anomalies.columns:
            logger.warning("Missing anomaly column: %s", column)
            continue

        reference = history[["machine_type", column]].copy()

        reference[column] = pd.to_numeric(
            reference[column], errors="coerce"
        )

        reference = reference.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if reference.empty:
            logger.warning("No historical reference for %s", name)
            continue

        grouped = reference.groupby("machine_type")[column].agg(
            count="count",
            lower=lambda x: x.quantile(LOWER_QUANTILE),
            upper=lambda x: x.quantile(UPPER_QUANTILE),
        )

        global_lower = float(reference[column].quantile(LOWER_QUANTILE))
        global_upper = float(reference[column].quantile(UPPER_QUANTILE))

        for _, anomaly in anomalies.iterrows():

            detected = False

            if flag in anomalies.columns:
                detected = bool(
                    _normalise_flag(
                        pd.Series([anomaly[flag]])
                    ).fillna(False).iloc[0]
                )

            if not detected and reason_col:
                reason = str(anomaly[reason_col]).lower()
                detected = name in reason

            if not detected:
                continue

            actual = pd.to_numeric(
                pd.Series([anomaly[column]]),
                errors="coerce",
            ).iloc[0]

            if pd.isna(actual):
                continue

            machine_type = str(anomaly["machine_type"]).strip()

            if (
                machine_type in grouped.index
                and grouped.loc[machine_type, "count"]
                >= MIN_GROUP_SAMPLES
            ):
                lower = float(grouped.loc[machine_type, "lower"])
                upper = float(grouped.loc[machine_type, "upper"])
                source = "Machine-type historical reference"
            else:
                lower = global_lower
                upper = global_upper
                source = "Global historical reference"

            if actual > upper:
                deviation = actual - upper
                direction = "Above normal range"
            elif actual < lower:
                deviation = actual - lower
                direction = "Below normal range"
            else:
                deviation = 0.0
                direction = "Within normal range"

            normal_range = upper - lower

            deviation_percent = (
                abs(deviation) / normal_range * 100
                if normal_range > 0 else 0.0
            )

            if deviation == 0:
                severity = "Normal"
            elif deviation_percent < 10:
                severity = "Low"
            elif deviation_percent < 25:
                severity = "Moderate"
            else:
                severity = "High"

            results.append({
                "record_id": anomaly.get(
                    "record_id",
                    make_record_id(
                        anomaly[MACHINE_COLUMN],
                        anomaly[TIME_COLUMN],
                    ),
                ),
                "machine_id": anomaly[MACHINE_COLUMN],
                "machine_type": machine_type,
                "timestamp": str(anomaly[TIME_COLUMN]),
                "anomaly_category": name,
                "actual_value": float(actual),
                "normal_lower_limit": lower,
                "normal_upper_limit": upper,
                "deviation": float(deviation),
                "deviation_percent": round(deviation_percent, 2),
                "direction": direction,
                "severity": severity,
                "unit": config["unit"],
                "reference_source": source,
            })

    logger.info(
        "Approach 2 completed: %s statistical explanations",
        len(results),
    )

    return results


# ============================================================
# APPROACH 3: ROOT CAUSE OF THE ACTUAL VALUE
# ============================================================
# A diagnostic model per machine (or machine type, or pooled as a
# last resort) so SHAP values reflect what is unusual for THAT
# machine, not the size difference between machines.

ROOT_CAUSE_FEATURES = [
    "load_percent",
    "efficiency_percent",
    "temperature_c",
    "operating_hours",
]


def _root_cause_matrix(frame, features):

    X = frame[features].copy()

    for col in features:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    return X.replace([np.inf, -np.inf], np.nan)


def _fit_diagnostic_model(X, y):

    model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )

    model.fit(X, y)

    return model


def _scoped_training(train, features, machine_id, machine_type, target):
    # machine -> machine type; returns None when neither has enough data.

    for column, value, label in (
        ("machine_id", machine_id, "machine"),
        ("machine_type", machine_type, "machine_type"),
    ):

        subset = train[train[column] == value]

        if len(subset) < MIN_ROOT_CAUSE_SAMPLES:
            continue

        X = _root_cause_matrix(subset, features)

        usable = [
            c for c in features
            if X[c].notna().any() and X[c].nunique(dropna=True) > 1
        ]

        if len(usable) < 2:
            continue

        X = X[usable]
        medians = X.median()

        return (
            X.fillna(medians),
            subset[target],
            usable,
            medians,
            f"{label}:{value}",
        )

    return None


def _actual_root_cause_analysis(history, anomalies):

    results = []

    available_features = [
        col for col in ROOT_CAUSE_FEATURES
        if col in history.columns and col in anomalies.columns
    ]

    if len(available_features) < 2:
        raise ValueError(
            "Approach 3 requires at least two available "
            "operating-condition columns."
        )

    history = history.copy()
    history[MACHINE_COLUMN] = history[MACHINE_COLUMN].astype(str).str.strip()
    history["machine_type"] = history["machine_type"].astype(str).str.strip()

    anomalies = anomalies.reset_index(drop=True).copy()
    anomalies[MACHINE_COLUMN] = anomalies[MACHINE_COLUMN].astype(str).str.strip()
    anomalies["machine_type"] = anomalies["machine_type"].astype(str).str.strip()

    for target in TARGETS.values():

        logger.info("Approach 3: analysing actual %s", target)

        if target not in history.columns or target not in anomalies.columns:
            logger.warning(
                "Skipping %s: target column is unavailable.", target
            )
            continue

        train = history[
            available_features + [target, MACHINE_COLUMN, "machine_type"]
        ].copy()

        for col in available_features + [target]:
            train[col] = pd.to_numeric(train[col], errors="coerce")

        train = train.replace([np.inf, -np.inf], np.nan)
        train = train.dropna(subset=[target])

        if len(train) < MIN_GROUP_SAMPLES:
            logger.warning(
                "Skipping %s: insufficient historical records.", target
            )
            continue

        features = [
            col for col in available_features
            if train[col].notna().any()
        ]

        if len(features) < 2:
            logger.warning(
                "Skipping %s: insufficient valid root-cause features.",
                target,
            )
            continue

        # Pooled model: fallback when a machine/type has too little data.
        pooled_X = _root_cause_matrix(train, features)
        pooled_medians = pooled_X.median()
        pooled_X = pooled_X.fillna(pooled_medians)
        pooled_model = _fit_diagnostic_model(pooled_X, train[target])

        scope_cache = {}

        for machine_id, positions in anomalies.groupby(
            MACHINE_COLUMN
        ).indices.items():

            group = anomalies.iloc[positions]
            machine_type = str(group["machine_type"].iloc[0])

            scoped = _scoped_training(
                train, features, machine_id, machine_type, target
            )

            if scoped is None:
                model = pooled_model
                X_train = pooled_X
                group_features = features
                medians = pooled_medians
                scope = "pooled"
            else:
                X_train, y_train, group_features, medians, scope = scoped

                if scope not in scope_cache:
                    scope_cache[scope] = _fit_diagnostic_model(
                        X_train, y_train
                    )

                model = scope_cache[scope]

            anomaly_X = _root_cause_matrix(
                group, group_features
            ).fillna(medians)

            background = X_train.sample(
                n=min(BACKGROUND_SIZE, len(X_train)),
                random_state=RANDOM_STATE,
            )

            explainer = shap.PermutationExplainer(
                model.predict,
                background,
            )

            explanation = explainer(
                anomaly_X,
                max_evals=SHAP_EVAL_MULTIPLIER
                * (2 * len(group_features) + 1),
            )

            shap_values = np.asarray(explanation.values)

            if shap_values.ndim == 1:
                shap_values = shap_values.reshape(1, -1)

            predictions = model.predict(anomaly_X)

            base_values = np.asarray(
                explanation.base_values
            ).reshape(-1)

            for i in range(len(anomaly_X)):

                anomaly = group.iloc[i]
                values = shap_values[i]

                positive_total = float(np.maximum(values, 0).sum())

                ranking = np.argsort(np.abs(values))[::-1]

                baseline = (
                    float(base_values[i])
                    if i < len(base_values)
                    else float(base_values[0])
                )

                actual_value = pd.to_numeric(
                    pd.Series([anomaly[target]]),
                    errors="coerce",
                ).iloc[0]

                record_id = anomaly.get(
                    "record_id",
                    make_record_id(machine_id, anomaly[TIME_COLUMN]),
                )

                for rank, feature_index in enumerate(ranking, start=1):

                    feature = group_features[feature_index]
                    shap_value = float(values[feature_index])

                    contribution_pct = (
                        shap_value / positive_total * 100
                        if shap_value > 0 and positive_total > 0
                        else 0.0
                    )

                    if shap_value > 0:
                        direction = "Increases actual-value estimate"
                    elif shap_value < 0:
                        direction = "Reduces actual-value estimate"
                    else:
                        direction = "No meaningful contribution"

                    results.append({
                        "record_id": record_id,
                        "machine_id": machine_id,
                        "machine_type": anomaly.get("machine_type", ""),
                        "timestamp": str(anomaly[TIME_COLUMN]),
                        "target": target,
                        "actual_value": (
                            float(actual_value)
                            if pd.notna(actual_value)
                            else np.nan
                        ),
                        "diagnostic_prediction": float(predictions[i]),
                        "baseline": baseline,
                        "rank": rank,
                        "feature": feature,
                        "role": feature_role(feature),
                        "feature_value": float(
                            anomaly_X.iloc[i, feature_index]
                        ),
                        "typical_value": float(medians[feature]),
                        "shap_value": shap_value,
                        "direction": direction,
                        "contribution_pct": round(contribution_pct, 2),
                        "model_scope": scope,
                    })

    return results


# ============================================================
# SAVE
# ============================================================

def _save_results(
    details,
    summaries,
    importance,
    statistical_results,
    root_cause_results,
    summary,
):

    pd.DataFrame(
        details,
        columns=[
            "record_id", "machine_id", "target", "rank", "feature",
            "role", "feature_value", "shap_value", "direction", "impact",
        ],
    ).to_csv(OUTPUT_DIR / "shap_explanations.csv", index=False)

    with open(
        OUTPUT_DIR / "explanation_summary.json", "w", encoding="utf-8"
    ) as file:
        json.dump(summaries, file, indent=2, default=str)

    pd.DataFrame(
        importance,
        columns=["target", "feature", "role", "mean_absolute_shap"],
    ).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    pd.DataFrame(
        statistical_results,
        columns=[
            "record_id", "machine_id", "machine_type", "timestamp",
            "anomaly_category", "actual_value", "normal_lower_limit",
            "normal_upper_limit", "deviation", "deviation_percent",
            "direction", "severity", "unit", "reference_source",
        ],
    ).to_csv(OUTPUT_DIR / "statistical_explanations.csv", index=False)

    stat_path = OUTPUT_DIR / "statistical_explanations.csv"
    check = pd.read_csv(stat_path)
    logger.info("SAVED STATISTICAL FILE: %s", stat_path.resolve())
    logger.info("SAVED STATISTICAL ROWS: %s", len(check))

    pd.DataFrame(
        root_cause_results,
        columns=[
            "record_id", "machine_id", "machine_type", "timestamp",
            "target", "actual_value", "diagnostic_prediction", "baseline",
            "rank", "feature", "role", "feature_value", "typical_value",
            "shap_value", "direction", "contribution_pct", "model_scope",
        ],
    ).to_csv(OUTPUT_DIR / "actual_root_cause.csv", index=False)

    with open(
        OUTPUT_DIR / "run_info.json", "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)


# ============================================================
# MAIN
# ============================================================

def run_module9():

    logger.info("Starting Module 9 Explainable AI")

    try:
        if not HISTORY_PATH.exists():
            raise FileNotFoundError(
                f"Historical data not found: {HISTORY_PATH}"
            )

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Saved models not found: {MODEL_PATH}"
            )

        history = pd.read_csv(HISTORY_PATH)

        incoming, all_anomalies = _load_anomalies()

        energy_co2_anomalies = _filter_energy_co2_anomalies(
            all_anomalies
        )

        statistical_anomalies = all_anomalies.copy()

        models = joblib.load(MODEL_PATH)

        if not isinstance(models, dict):
            raise ValueError(
                "Module 3 model artifact must be a dictionary."
            )

        combined = _prepare_combined_data(history, incoming)

        incoming_rows = combined.loc[
            combined["_is_incoming"] == 1
        ].sort_values("_source_row")

        anomaly_source_rows = energy_co2_anomalies[
            "_source_row"
        ].tolist()

        available_rows = set(incoming_rows["_source_row"].tolist())

        missing_rows = [
            row for row in anomaly_source_rows
            if row not in available_rows
        ]

        if missing_rows:
            raise ValueError(
                f"{len(missing_rows)} Module 5 anomaly rows "
                "were lost during data preparation."
            )

        anomaly_data = (
            energy_co2_anomalies
            .sort_values("_source_row")
            .reset_index(drop=True)
        )

        all_details = []
        all_summaries = []
        all_importance = []

        for key, target in TARGETS.items():

            logger.info("Running SHAP for %s", target)

            if target not in models:
                raise KeyError(f"Saved model missing: {target}")

            model = models[target]

            X_combined = _build_model_features(combined, model)

            source_to_index = dict(
                zip(
                    incoming_rows["_source_row"],
                    incoming_rows.index,
                )
            )

            anomaly_indices = [
                source_to_index[row] for row in anomaly_source_rows
            ]

            X_anomalies = X_combined.loc[
                anomaly_indices
            ].reset_index(drop=True)

            history_indices = combined.index[
                combined["_is_incoming"] == 0
            ]

            X_history = X_combined.loc[history_indices]

            if X_history.empty:
                raise ValueError(
                    "No historical background data available for SHAP."
                )

            background = X_history.sample(
                n=min(BACKGROUND_SIZE, len(X_history)),
                random_state=RANDOM_STATE,
            )

            details, summaries, shap_values = _explain_model(
                model,
                X_anomalies,
                background,
                anomaly_data,
                target,
            )

            all_details.extend(details)
            all_summaries.extend(summaries)

            mean_importance = np.abs(shap_values).mean(axis=0)

            for feature, value in zip(
                X_anomalies.columns, mean_importance
            ):
                all_importance.append({
                    "target": target,
                    "feature": feature,
                    "role": feature_role(feature),
                    "mean_absolute_shap": float(value),
                })

        historical_reference = combined.loc[
            combined["_is_incoming"] == 0
        ].copy()

        logger.info("MODULE 9 OUTPUT DIRECTORY: %s", OUTPUT_DIR.resolve())
        logger.info("HISTORY RECORDS: %s", len(historical_reference))
        logger.info("ALL ANOMALIES: %s", len(all_anomalies))

        statistical_results = _statistical_analysis(
            historical_reference,
            statistical_anomalies,
        )

        # Root cause covers ALL anomalies so every record that Module 10
        # processes has drivers, including operating-condition anomalies.
        root_cause_results = _actual_root_cause_analysis(
            historical_reference,
            all_anomalies,
        )

        summary = {
            "total_module5_records": len(incoming),
            "total_anomalies": len(all_anomalies),
            "energy_co2_anomalies": len(energy_co2_anomalies),
            "statistical_anomaly_records": len(statistical_anomalies),
            "energy_explanations": len([
                item for item in all_summaries
                if item["target"] == ENERGY_TARGET
            ]),
            "co2_explanations": len([
                item for item in all_summaries
                if item["target"] == CO2_TARGET
            ]),
            "statistical_explanations": len(statistical_results),
            "root_cause_explanations": len(root_cause_results),
            "status": "completed",
        }

        _save_results(
            all_details,
            all_summaries,
            all_importance,
            statistical_results,
            root_cause_results,
            summary,
        )

        logger.info("Module 9 completed successfully: %s", summary)

        return summary

    except Exception:

        logger.exception("Module 9 execution failed")

        raise


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    print(run_module9())
