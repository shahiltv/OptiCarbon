# Run from the project root:   python -m src.sensitivity_check
# Shows how the saved models actually respond to each candidate lever.

import numpy as np
import pandas as pd

from src.module_10 import (
    ANOMALY_PATH, CO2_TARGET, ENERGY_TARGET, HISTORY_PATH, OUTPUT_DIR,
    build_model_frame, build_parameter_set, feature_names, load_models,
    normalize_anomalies, normalize_timestamps, predict, read_csv,
    supported_bounds,
)

SWEEP_POINTS = 9
FLAT_THRESHOLD = 0.001   # <0.1 % total range = effectively flat


def main():
    history = normalize_timestamps(read_csv(HISTORY_PATH))
    anomalies = normalize_anomalies(normalize_timestamps(read_csv(ANOMALY_PATH)))
    models = load_models()
    parameters = build_parameter_set(models, history)

    energy_f = set(feature_names(models[ENERGY_TARGET]))
    co2_f = set(feature_names(models[CO2_TARGET]))

    rows = []
    for _, anomaly in anomalies.iterrows():
        Xe = build_model_frame(anomaly, history, models[ENERGY_TARGET])
        Xc = build_model_frame(anomaly, history, models[CO2_TARGET])
        base_e, base_c = predict(models, Xe, Xc)

        for parameter in parameters:
            if parameter not in energy_f or parameter not in co2_f:
                continue
            try:
                lo, hi = supported_bounds(parameter, history)
            except Exception:
                continue

            energies, co2s = [], []
            for value in np.linspace(lo, hi, SWEEP_POINTS):
                a, b = Xe.copy(), Xc.copy()
                a.loc[:, parameter] = value
                b.loc[:, parameter] = value
                e, c = predict(models, a, b)
                energies.append(e)
                co2s.append(c)

            e_range = (max(energies) - min(energies)) / max(base_e, 1.0)
            c_range = (max(co2s) - min(co2s)) / max(base_c, 1.0)

            rows.append({
                "machine_id": anomaly.get("machine_id"),
                "parameter": parameter,
                "current": float(Xe.iloc[0][parameter]),
                "support_min": lo,
                "support_max": hi,
                "energy_min_kwh": min(energies),
                "energy_max_kwh": max(energies),
                "co2_min_kg": min(co2s),
                "co2_max_kg": max(co2s),
                "energy_range_pct": e_range * 100,
                "co2_range_pct": c_range * 100,
                "verdict": (
                    "FLAT - model barely responds"
                    if e_range < FLAT_THRESHOLD and c_range < FLAT_THRESHOLD
                    else "responsive"
                ),
            })

    out = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_DIR / "sensitivity_check.csv", index=False)

    if out.empty:
        print("No parameters could be swept.")
        return

    print(out.sort_values(["machine_id", "energy_range_pct"], ascending=[True, False])
             .to_string(index=False))
    print("\nSaved to", OUTPUT_DIR / "sensitivity_check.csv")


if __name__ == "__main__":
    main()
