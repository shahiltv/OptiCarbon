"""
OptiCarbon Module 11 - Industrial What-If Simulation (rewritten)

Uses the saved Module 3 models; never retrains them.
Decision-support simulator, not a machine controller.

Layout:
  src/module_11.py
  models/module3/module_3_models.joblib
  data/preprocessed/co2_plant_processed.csv
  outputs/module5/anomaly_results.csv          (optional, for batch/anomaly baselines)
  config/module11/whatif_levers.json           (optional overrides, see DEFAULT_LEVERS)
  outputs/module11/
"""
from __future__ import annotations

import copy
import json
import logging
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
HISTORY_PATH = BASE_DIR / "data" / "preprocessed" / "co2_plant_processed.csv"
MODEL_PATH = BASE_DIR / "models" / "module3" / "module_3_models.joblib"
MODULE5_PATH = BASE_DIR / "outputs" / "module5" / "anomaly_results.csv"
LEVER_PATH = BASE_DIR / "config" / "module11" / "whatif_levers.json"
OUTPUT_DIR = BASE_DIR / "outputs" / "module11"
RESULTS_PATH = OUTPUT_DIR / "whatif_results.csv"
SWEEP_PATH = OUTPUT_DIR / "sensitivity_results.csv"
SAVED_PATH = OUTPUT_DIR / "saved_scenarios.json"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("OPTICARBON.MODULE11")
TIME_COL, MACHINE_COL = "timestamp", "machine_id"
UNITS_COL = "units_produced"
PLANT_TZ = "Asia/Kolkata"          # used only to decide which hours are "peak"
MAX_ROWS = 6000                    # newest rows kept per simulation (keeps it fast)
MAX_SWEEP_POINTS = 31
MAX_COMPARE = 10

DEFAULT_ECONOMICS = {"energy_price_inr_per_kwh": 8.0, "carbon_price_inr_per_tonne": 2000.0}
DEFAULT_PEAK = {"peak_hours": [18, 19, 20, 21], "peak_premium_percent": 20.0}

SOURCES = [
    {"value": "latest_batch", "label": "Latest batch (Module 5)"},
    {"value": "anomalies", "label": "Anomalous records only"},
    {"value": "history_7", "label": "History - last 7 days"},
    {"value": "history_30", "label": "History - last 30 days"},
    {"value": "history_90", "label": "History - last 90 days"},
]

# kind:
#   feature         -> changes a model input column, then the SAVED MODELS re-predict
#   energy_overlay  -> removes a share of predicted energy (column kWh if present, else default_share)
#   peak_shift      -> cost-only: moves energy out of peak-tariff hours
#   co2_overlay     -> scales predicted CO2 (cleaner grid / fuel mix)
# `feature` names must match columns used by your Module 3 models; remap them in
# config/module11/whatif_levers.json if your column names differ.
DEFAULT_LEVERS = {
    "load_change": {"label": "Load Change", "unit": "%", "kind": "feature", "feature": "load_percent",
                    "mode": "relative", "min": -30, "max": 15, "step": 1,
                    "clip_min": 0, "clip_max": 100, "engineering_approved": False},
    "temperature_change": {"label": "Temperature Change", "unit": "°C", "kind": "feature",
                           "feature": "temperature_c", "mode": "absolute", "min": -10, "max": 10,
                           "step": 0.5, "engineering_approved": False},
    "efficiency_improvement": {"label": "Efficiency Improvement", "unit": "%", "kind": "feature",
                               "feature": "efficiency_percent", "mode": "relative", "min": 0, "max": 15,
                               "step": 1, "clip_max": 100, "engineering_approved": False},
    "compressed_air_reduction": {"label": "Compressed Air Reduction", "unit": "%", "kind": "energy_overlay",
                                 "column": "compressed_air_kwh", "default_share": 0.10,
                                 "min": 0, "max": 60, "step": 1},
    "idle_energy_reduction": {"label": "Idle Energy Reduction", "unit": "%", "kind": "energy_overlay",
                              "column": "idle_energy_kwh", "default_share": 0.08,
                              "min": 0, "max": 50, "step": 1},
    "peak_load_shifting": {"label": "Peak Load Shifting", "unit": "%", "kind": "peak_shift",
                           "min": 0, "max": 50, "step": 1},
    "emission_factor_reduction": {"label": "Emission Factor Reduction", "unit": "%", "kind": "co2_overlay",
                                  "min": 0, "max": 50, "step": 1},
}

DEFAULT_PRESETS = [
    {"value": "efficiency_push", "label": "Efficiency Push",
     "levers": {"efficiency_improvement": 8, "idle_energy_reduction": 10}},
    {"value": "air_leak_fix", "label": "Compressed Air Leak Fix",
     "levers": {"compressed_air_reduction": 25}},
    {"value": "peak_shaving", "label": "Peak Load Shifting", "levers": {"peak_load_shifting": 30}},
    {"value": "green_power", "label": "Greener Grid Mix", "levers": {"emission_factor_reduction": 20}},
    {"value": "lean_operation", "label": "Lean Operation",
     "levers": {"idle_energy_reduction": 25, "compressed_air_reduction": 15, "efficiency_improvement": 5}},
]


# --------------------------------------------------------------------------- helpers
def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if value is pd.NA or value is None:
        return None
    return value


def _number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be numeric.")
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite.")
    return result


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Unable to read %s", path)
        return default


def _write_json_atomic(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(_json_safe(value), indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


_cache: dict = {}


def _cached(path: Path, loader):
    mtime = path.stat().st_mtime
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    value = loader()
    _cache[path] = (mtime, value)
    return value


# --------------------------------------------------------------------------- data + models
def _load_history_uncached():
    df = pd.read_csv(HISTORY_PATH)
    if df.empty:
        raise ValueError("Historical dataset is empty.")
    missing = {MACHINE_COL, TIME_COL} - set(df.columns)
    if missing:
        raise ValueError(f"Historical data is missing columns: {sorted(missing)}")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce", utc=True)
    df = df.dropna(subset=[TIME_COL, MACHINE_COL]).copy()
    df[MACHINE_COL] = (df[MACHINE_COL].astype(str).str.strip())
    for col in df.columns:
        if col not in (TIME_COL, MACHINE_COL, "machine_type"):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().any():
                df[col] = converted
    return df.sort_values([MACHINE_COL, TIME_COL], kind="stable").reset_index(drop=True)


def _load_history():
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(f"Historical dataset not found: {HISTORY_PATH}")
    return _cached(HISTORY_PATH, _load_history_uncached)


def _flatten_models(obj, prefix=""):
    found = []
    if hasattr(obj, "predict") and hasattr(obj, "feature_names_in_"):
        found.append((prefix, obj))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            found.extend(_flatten_models(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            found.extend(_flatten_models(value, f"{prefix}[{i}]"))
    return found


def _target_hint(name):
    text = str(name).lower()
    if any(t in text for t in ("co2", "carbon", "emission")):
        return "co2"
    if any(t in text for t in ("energy", "kwh")):
        return "energy"
    return None


def _load_model_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved Module 3 model bundle not found: {MODEL_PATH}")

    def loader():
        bundle = joblib.load(MODEL_PATH)
        models = _flatten_models(bundle)
        if not models:
            raise ValueError("No estimators with predict() and feature_names_in_ found in the Module 3 bundle.")
        selected = {}
        for target in ("energy", "co2"):
            cands = [(n, m) for n, m in models if _target_hint(n) == target]
            if not cands and len(models) == 2:
                cands = [models[0 if target == "energy" else 1]]
            if not cands:
                raise ValueError(f"Could not identify the {target} model. Keys: {[n for n, _ in models]}")
            selected[target] = cands[0][1]
        return bundle, selected

    return _cached(MODEL_PATH, loader)


def _model_metadata(bundle, models):
    meta = {}
    for target, model in models.items():
        metrics = {}
        if isinstance(bundle, dict):
            for key in (f"{target}_metrics", f"{target}_evaluation", f"{target}_performance"):
                if isinstance(bundle.get(key), dict):
                    metrics.update(bundle[key])
        r2 = None
        for key in ("test_r2", "r2", "r2_score", "R2", "test_R2"):
            if key in metrics:
                try:
                    r2 = float(metrics[key])
                    break
                except (TypeError, ValueError):
                    pass
        meta[target] = {"model_class": type(model).__name__,
                        "feature_count": len(model.feature_names_in_), "r2": r2}
    return meta


def _build_X(df, model):
    """Vectorised model input. Columns already in the processed CSV (lags, rolling
    stats, calendar, one-hot) are used exactly as stored, so nothing is guessed."""
    feats = [str(f) for f in model.feature_names_in_]
    ts = df[TIME_COL]
    calendar = {"hour": ts.dt.hour, "day": ts.dt.day, "day_of_week": ts.dt.dayofweek,
                "dayofweek": ts.dt.dayofweek, "month": ts.dt.month,
                "is_weekend": (ts.dt.dayofweek >= 5).astype(int)}
    cols, missing = {}, []
    for f in feats:
        if f in df.columns:
            cols[f] = df[f]
        elif f in calendar:
            cols[f] = calendar[f]
        elif f.startswith("machine_id_"):
            cols[f] = (df[MACHINE_COL] == f[len("machine_id_"):]).astype(int)
        elif f.startswith("machine_type_") and "machine_type" in df.columns:
            cols[f] = (df["machine_type"].astype(str) == f[len("machine_type_"):]).astype(int)
        else:
            missing.append(f)
    if missing:
        raise ValueError(
            f"Model features not found in the processed dataset: {missing[:8]}. "
            "Module 11 reads the same processed file Module 3 trained on."
        )
    return pd.DataFrame(cols, index=df.index)[feats]


def _valid_rows(df, models):
    mask = pd.Series(True, index=df.index)
    for model in models.values():
        mask &= _build_X(df, model).notna().all(axis=1)
    dropped = int((~mask).sum())
    df = df[mask]
    if df.empty:
        raise ValueError("No baseline rows have complete model inputs.")
    return df, dropped


def _predict(df, models):
    out = []
    for target in ("energy", "co2"):
        raw = np.asarray(models[target].predict(_build_X(df, models[target]))).reshape(-1)
        out.append(pd.Series(np.clip(raw, 0, None), index=df.index))
    return out[0], out[1]


# --------------------------------------------------------------------------- settings
def _settings():
    cfg, presets = copy.deepcopy(DEFAULT_LEVERS), copy.deepcopy(DEFAULT_PRESETS)
    econ, peak = dict(DEFAULT_ECONOMICS), dict(DEFAULT_PEAK)
    raw = _read_json(LEVER_PATH, {})
    if isinstance(raw, dict):
        for k, v in (raw.get("levers") or {}).items():
            if k in cfg and isinstance(v, dict):
                cfg[k].update(v)
        if isinstance(raw.get("presets"), list):
            presets = raw["presets"]
        if isinstance(raw.get("economics"), dict):
            econ.update(raw["economics"])
        if isinstance(raw.get("peak"), dict):
            peak.update(raw["peak"])
    return cfg, presets, econ, peak


def _availability(cfg, models, history):
    model_feats = set()
    for m in models.values():
        model_feats |= {str(f) for f in m.feature_names_in_}
    avail = {}
    for name, c in cfg.items():
        if c.get("enabled", True) is False:
            avail[name] = (False, "Disabled in configuration.")
        elif c["kind"] == "feature":
            col = c["feature"]
            if col not in history.columns:
                avail[name] = (False, f"Column '{col}' is not in the processed dataset.")
            elif col not in model_feats:
                avail[name] = (False, f"'{col}' is not an input of the saved Module 3 models.")
            else:
                avail[name] = (True, "")
        else:
            avail[name] = (True, "")
    return avail


def _context(economics_in):
    history = _load_history()
    bundle, models = _load_model_bundle()
    cfg, presets, econ0, peak = _settings()
    econ = dict(econ0)
    if economics_in:
        if not isinstance(economics_in, dict):
            raise ValueError("Economics must be an object.")
        for key in DEFAULT_ECONOMICS:
            if key in economics_in:
                econ[key] = _number(economics_in[key], key)
                if econ[key] < 0:
                    raise ValueError(f"{key} cannot be negative.")
    return {
        "history": history, "bundle": bundle, "models": models, "cfg": cfg, "presets": presets,
        "econ": econ, "peak_hours": list(peak["peak_hours"]),
        "peak_premium": float(peak["peak_premium_percent"]) / 100.0,
        "metadata": _model_metadata(bundle, models),
        "avail": _availability(cfg, models, history),
    }


def _clean_values(raw, ctx, require=True):
    cfg, avail = ctx["cfg"], ctx["avail"]
    if not isinstance(raw, dict):
        raise ValueError("levers must be an object.")
    out = {}
    for name, v in raw.items():
        if name not in cfg:
            raise ValueError(f"Unknown lever: {name}.")
        c = cfg[name]
        x = _number(v, c["label"])
        if not c["min"] <= x <= c["max"]:
            raise ValueError(f"{c['label']} must be between {c['min']} and {c['max']} {c['unit']}.")
        if x == 0:
            continue
        if not avail[name][0]:
            raise ValueError(f"{c['label']} is unavailable: {avail[name][1]}")
        out[name] = x
    if require and not out:
        raise ValueError("Move at least one operating parameter away from zero.")
    return out


# --------------------------------------------------------------------------- baseline rows
def _anomaly_keys():
    if not MODULE5_PATH.is_file():
        raise FileNotFoundError("Module 5 output not found. Run anomaly detection first.")
    m5 = pd.read_csv(MODULE5_PATH)
    if MACHINE_COL not in m5.columns or TIME_COL not in m5.columns:
        raise ValueError("Module 5 output needs machine_id and timestamp columns.")
    m5[TIME_COL] = pd.to_datetime(m5[TIME_COL], errors="coerce", utc=True)
    m5[MACHINE_COL] = (m5[MACHINE_COL].astype(str).str.strip())
    return m5

ENERGY_T = "total_energy_kwh_eq"
CARBON_T = "co2_actual_kg"
EF_COL = "emission_factor_kgco2_per_kwh"
CURRENT_COLS = [
    "electricity_kwh", "natural_gas_m3", "compressed_air_m3", "diesel_liters",
    "operating_hours", "load_percent", "temperature_c", EF_COL,
]
HISTORY_TAIL_ROWS = 200   # per machine: covers lag24 and the 168-row rolling window


def _machine_reference(history, col, how):
    """One reference value per machine from history."""
    s = history[[MACHINE_COL, TIME_COL, col]].dropna(subset=[col]).sort_values(TIME_COL)
    g = s.groupby(MACHINE_COL)[col]
    return g.last() if how == "latest" else g.median()


def _fill_from_history(batch, history, notes):
    """Fill missing measurement columns per machine.
    Emission factor -> machine's latest known value; others -> machine's median."""
    for col in CURRENT_COLS:
        if col not in history.columns:
            continue
        if col not in batch.columns:
            batch[col] = np.nan
        batch[col] = pd.to_numeric(batch[col], errors="coerce")
        n_missing = int(batch[col].isna().sum())
        if not n_missing:
            continue
        how = "latest" if col == EF_COL else "median"
        ref = _machine_reference(history, col, how)
        fallback = pd.to_numeric(history[col], errors="coerce").median()
        batch[col] = batch[col].fillna(batch[MACHINE_COL].map(ref)).fillna(fallback)
        what = "latest known value" if how == "latest" else "historical median"
        notes.append(f"'{col}': {n_missing} batch value(s) missing, filled with each machine's {what}.")
    return batch


def _engineer_batch_features(history, m5):
    """Same feature logic as Module 4: history tail + batch -> lags/rolling/calendar,
    then keep ONLY the batch rows. Returns (feature_frame, notes)."""
    notes = []
    b = m5.copy()
    b[TIME_COL] = pd.to_datetime(b[TIME_COL], errors="coerce", utc=True)
    b[MACHINE_COL] = b[MACHINE_COL].astype(str)

    if CARBON_T not in b.columns and "co2_emission_kg" in b.columns:
        b[CARBON_T] = b["co2_emission_kg"]
    absent = [c for c in (ENERGY_T, CARBON_T) if c not in b.columns]
    if absent:
        raise ValueError(f"Module 5 output is missing {absent}; they are needed to build lag features.")
    for c in (ENERGY_T, CARBON_T):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b = b.dropna(subset=[TIME_COL, MACHINE_COL, ENERGY_T, CARBON_T])
    b = b.drop_duplicates([MACHINE_COL, TIME_COL], keep="last")
    if b.empty:
        raise ValueError("The Module 5 batch has no valid rows.")

    if "machine_type" not in b.columns and "machine_type" in history.columns:
        b["machine_type"] = b[MACHINE_COL].map(history.groupby(MACHINE_COL)["machine_type"].last())
    if "machine_type" in b.columns:
        b["machine_type"] = b["machine_type"].astype(str)

    b = _fill_from_history(b, history, notes)

    first_ts = b[TIME_COL].min()
    prior = history[history[TIME_COL] < first_ts]
    if prior.empty:
        raise ValueError("No history precedes the batch timestamps, so lag features cannot be built.")

    keep = [MACHINE_COL, TIME_COL, ENERGY_T, CARBON_T]
    if "machine_type" in history.columns:
        keep.append("machine_type")
    keep += [c for c in CURRENT_COLS if c in history.columns]
    keep = list(dict.fromkeys(keep))
    tail = prior.groupby(MACHINE_COL, group_keys=False).tail(HISTORY_TAIL_ROWS)[keep].copy()
    if "machine_type" in tail.columns:
        tail["machine_type"] = tail["machine_type"].astype(str)

    tail["_is_batch"] = 0
    b["_is_batch"] = 1
    comb = pd.concat([tail, b], ignore_index=True, sort=False)
    comb = comb.sort_values([MACHINE_COL, TIME_COL, "_is_batch"], kind="stable").reset_index(drop=True)

    # calendar features (identical to Module 4)
    ts = comb[TIME_COL]
    comb["hour"] = ts.dt.hour
    comb["day_of_week"] = ts.dt.dayofweek
    comb["day_of_month"] = ts.dt.day
    comb["month"] = ts.dt.month
    comb["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    comb["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    comb["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    comb["day_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    comb["day_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)

    # lag / rolling features (identical to Module 4)
    for prefix, col in (("energy", ENERGY_T), ("co2", CARBON_T)):
        g = comb.groupby(MACHINE_COL, sort=False)[col]
        comb[f"{prefix}_lag1"] = g.shift(1)
        comb[f"{prefix}_lag24"] = g.shift(24)
        comb[f"{prefix}_roll24h"] = g.transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())
        comb[f"{prefix}_roll7d"] = g.transform(lambda s: s.shift(1).rolling(168, min_periods=1).mean())

    out = comb[comb["_is_batch"] == 1].drop(columns="_is_batch").copy()
    notes.append(f"Lag/rolling features rebuilt from up to {HISTORY_TAIL_ROWS} prior history rows "
                 "per machine plus the batch (same logic as Module 4).")
    return out, notes


def _flag_series(m5, source):
    if source == "latest_batch":
        return pd.Series(True, index=m5.index)
    if "is_anomaly" in m5.columns:
        return m5["is_anomaly"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    if "anomaly_status" in m5.columns:
        return m5["anomaly_status"].astype(str).eq("Anomaly")
    raise ValueError("Module 5 output has no anomaly flag column.")


def _baseline_rows(history, source, machine, models=None):
    notes = []
    if source in ("latest_batch", "anomalies"):
        m5 = _anomaly_keys()
        m5 = m5.assign(_wanted=_flag_series(m5, source))       # flag BEFORE engineering
        df, batch_notes = _engineer_batch_features(history, m5)  # lags need ALL batch rows
        notes += batch_notes
        df = df[df["_wanted"].astype(bool)]
        if df.empty:
            raise ValueError("No anomalous records in the latest batch." if source == "anomalies"
                             else "The Module 5 batch is empty.")
    elif source.startswith("history_"):
        try:
            days = int(source.split("_")[1])
        except (IndexError, ValueError):
            raise ValueError("Invalid baseline source.")
        df = history[history[TIME_COL] >= history[TIME_COL].max() - pd.Timedelta(days=days)]
    else:
        raise ValueError("Invalid baseline source.")

    if machine != "all":
        df = df[df[MACHINE_COL] == machine]
    if df.empty:
        raise ValueError("No baseline records for this source and machine.")
    if len(df) > MAX_ROWS:
        df = df.sort_values(TIME_COL).tail(MAX_ROWS)
        notes.append(f"Baseline limited to the newest {MAX_ROWS} records.")
    return df.copy(), notes


def _batch_status(ctx):
    """(usable, reason) - used by whatif_meta to grey out unusable sources."""
    try:
        m5 = _anomaly_keys()
        if ENERGY_T not in m5.columns:
            return False, f"Module 5 output lacks '{ENERGY_T}'"
        if CARBON_T not in m5.columns and "co2_emission_kg" not in m5.columns:
            return False, f"Module 5 output lacks '{CARBON_T}'"
        return True, ""
    except Exception as exc:
        return False, str(exc)

# --------------------------------------------------------------------------- scenario maths
def _apply_levers(df, cfg, values):
    out = df.copy()

    for name, val in values.items():
        c = cfg[name]

        if c["kind"] != "feature":
            continue

        col = c["feature"]
        old = out[col]

        new = (
            old * (1 + val / 100)
            if c.get("mode") == "relative"
            else old + val
        )

        lo, hi = c.get("clip_min"), c.get("clip_max")

        if lo is not None or hi is not None:
            new = new.clip(lower=lo, upper=hi)

        out[col] = new

        for comp in c.get("scales_with", []):
            if comp in out.columns:
                ratio = (new / old.where(old > 0)).fillna(1.0)
                out[comp] = out[comp] * ratio

    return out

def _overlay(df, energy, co2, values, cfg):
    e0 = energy.copy()
    for name, val in values.items():
        c = cfg[name]
        if c["kind"] != "energy_overlay":
            continue
        col = c.get("column")
        component = df[col].clip(lower=0).fillna(0) if col in df.columns else energy * c.get("default_share", 0.1)
        energy = energy - np.minimum(component * val / 100, energy)
    ratio = (energy / e0.where(e0 > 0, 1)).where(e0 > 0, 1.0)
    co2 = co2 * ratio
    ef = sum(v for n, v in values.items() if cfg[n]["kind"] == "co2_overlay")
    return energy, co2 * (1 - ef / 100)


def _totals(df, energy, co2, shift_pct, ctx, units):
    hours = df[TIME_COL].dt.tz_convert(PLANT_TZ).dt.hour
    peak = hours.isin(ctx["peak_hours"]).astype(float)
    price = ctx["econ"]["energy_price_inr_per_kwh"]
    e_cost = float((energy * price * (1 + ctx["peak_premium"] * peak * (1 - shift_pct / 100))).sum())
    e, c = float(energy.sum()), float(co2.sum())
    c_cost = c / 1000 * ctx["econ"]["carbon_price_inr_per_tonne"]
    return {"energy_kwh": e, "co2_kg": c, "energy_cost": e_cost, "carbon_cost": c_cost,
            "total_cost": e_cost + c_cost, "units": units,
            "energy_per_unit": e / units if units else None}


def _core(base, bp, values, ctx):
    cfg = ctx["cfg"]
    has_feature = any(cfg[n]["kind"] == "feature" for n in values)
    scen = _apply_levers(base, cfg, values) if has_feature else base
    se, sc = _predict(scen, ctx["models"]) if has_feature else (bp[0].copy(), bp[1].copy())
    se, sc = _overlay(scen, se, sc, values, cfg)
    bu = float(base[UNITS_COL].sum()) if UNITS_COL in base.columns and base[UNITS_COL].notna().any() else None
    su = bu * (1 + values.get("load_change", 0.0) / 100) if bu is not None else None
    b = _totals(base, bp[0], bp[1], 0.0, ctx, bu)
    s = _totals(scen, se, sc, values.get("peak_load_shifting", 0.0), ctx, su)
    return scen, (se, sc), b, s


def _compare(b, s):
    def pct(k):
        return (b[k] - s[k]) / b[k] * 100 if b[k] else 0.0
    return {
        "energy_reduction_kwh": b["energy_kwh"] - s["energy_kwh"], "energy_reduction_percent": pct("energy_kwh"),
        "co2_reduction_kg": b["co2_kg"] - s["co2_kg"], "co2_reduction_percent": pct("co2_kg"),
        "cost_savings_inr": b["total_cost"] - s["total_cost"],
        "energy_cost_savings_inr": b["energy_cost"] - s["energy_cost"],
        "carbon_cost_savings_inr": b["carbon_cost"] - s["carbon_cost"],
    }


def _support_notes(history, scen, cfg, values):
    notes = []
    for name, val in values.items():
        c = cfg[name]
        if c["kind"] != "feature":
            continue
        col = c["feature"]
        q = history.groupby(MACHINE_COL)[col].quantile([0.01, 0.99]).unstack()
        lo, hi = scen[MACHINE_COL].map(q[0.01]), scen[MACHINE_COL].map(q[0.99])
        outside = float(((scen[col] < lo) | (scen[col] > hi)).mean())
        if outside > 0.10:
            notes.append(f"{c['label']}: {outside * 100:.0f}% of records move '{col}' outside that "
                         "machine's historical 1st-99th percentile range.")
    return notes


def _machine_rows(base, bp, sp):
    d = pd.DataFrame({"m": base[MACHINE_COL].values, "be": bp[0].values, "se": sp[0].values,
                      "bc": bp[1].values, "sc": sp[1].values})
    g = d.groupby("m").sum().reset_index()
    rows = [{"machine_id": r.m, "baseline_energy_kwh": r.be, "scenario_energy_kwh": r.se,
             "energy_savings_kwh": r.be - r.se, "co2_savings_kg": r.bc - r.sc} for r in g.itertuples()]
    return sorted(rows, key=lambda r: r["energy_savings_kwh"], reverse=True)


def _quality(metadata):
    r2 = [metadata[t].get("r2") for t in ("energy", "co2")]
    if any(v is None for v in r2):
        return "Not recorded", "Moderate", ["Held-out R² is not stored in the Module 3 bundle, so model quality is unverified."]
    low = min(r2)
    label = f"R² energy {r2[0]:.2f} / CO₂ {r2[1]:.2f}"
    if low >= 0.85:
        return f"High ({label})", "High", []
    if low >= 0.65:
        return f"Moderate ({label})", "Moderate", ["At least one model has moderate held-out R²."]
    return f"Weak ({label})", "Low", ["At least one model has weak held-out R²."]


# --------------------------------------------------------------------------- public API
def simulate_request(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid simulation request.")
    ctx = _context(payload.get("economics"))
    cfg = ctx["cfg"]
    machine = str(payload.get("machine_id") or "all").strip()
    source = str(payload.get("source") or "history_30")
    values = _clean_values(payload.get("levers"), ctx)

    base, notes = _baseline_rows(ctx["history"],source,machine,ctx["models"])  
    base, dropped = _valid_rows(base, ctx["models"])
    if dropped:
        notes.append(f"{dropped} records skipped because model inputs were incomplete.")
    bp = _predict(base, ctx["models"])
    scen, sp, b, s = _core(base, bp, values, ctx)
    comp = _compare(b, s)
    annualised = None
    if source.startswith("history_"):
        days = int(source.split("_")[1])
        f = 365.0 / days
        annualised = {
            "window_days": days,
            "energy_kwh": comp["energy_reduction_kwh"] * f,
            "co2_kg": comp["co2_reduction_kg"] * f,
            "cost_inr": comp["cost_savings_inr"] * f,
        }
    # Per-lever contribution (each lever alone) + interaction remainder
    waterfall = []
    for name, val in values.items():
        _, _, b1, s1 = _core(base, bp, {name: val}, ctx)
        c1 = _compare(b1, s1)
        waterfall.append({"label": cfg[name]["label"], "energy_kwh": c1["energy_reduction_kwh"],
                          "co2_kg": c1["co2_reduction_kg"], "cost_inr": c1["cost_savings_inr"]})
    if len(waterfall) > 1:
        rest = {k: comp[src] - sum(w[k] for w in waterfall)
                for k, src in (("energy_kwh", "energy_reduction_kwh"), ("co2_kg", "co2_reduction_kg"),
                               ("cost_inr", "cost_savings_inr"))}
        if any(abs(v) > 1e-9 for v in rest.values()):
            waterfall.append({"label": "Interaction effect", **rest})

    support = _support_notes(ctx["history"], scen, cfg, values)
    quality_label, confidence, quality_warn = _quality(ctx["metadata"])
    rank = {"Low": 0, "Moderate": 1, "High": 2}
    caps = []
    if support:
        caps.append("Low")
    if len(base) < 100:
        caps.append("Moderate")
    if any(cfg[n]["kind"] != "feature" for n in values):
        caps.append("Moderate")
    for cap in caps:
        if rank[cap] < rank[confidence]:
            confidence = cap

    only_feature = all(cfg[n]["kind"] == "feature" for n in values)
    all_approved = all(cfg[n].get("engineering_approved", False) for n in values)
    if support:
        feasibility = "Outside Historical Support"
    elif only_feature and all_approved:
        feasibility = "Feasible"
    else:
        feasibility = "Requires Engineering Review"

    if support:
        data_support = "Outside historical range"
    elif any(cfg[n]["kind"] == "feature" for n in values):
        data_support = "Within historical range"
    else:
        data_support = "Assumption-based"

    prod_change = (s["units"] / b["units"] - 1) * 100 if b["units"] else None
    warnings = notes + support + quality_warn
    if "load_change" in values and values["load_change"] < 0:
        warnings.append("Reducing load is assumed to reduce output proportionally; check the production "
                        "change before treating the energy saving as a real gain.")
    if any(cfg[n]["kind"] != "feature" for n in values):
        warnings.append("Compressed air, idle, peak-shift and emission-factor levers are engineering "
                        "assumptions applied after the model prediction, not learned effects.")
    if not all_approved:
        warnings.append("One or more selected levers are not marked engineering_approved in the configuration.")
    warnings.append("Savings are model predictions (baseline vs scenario), not verified savings.")

    n_machines = int(base[MACHINE_COL].nunique())
    lines = [
        f"Scenario over {len(base):,} records across {n_machines} machine(s), source: {source}.",
        f"Predicted energy changes by {-comp['energy_reduction_kwh']:,.1f} kWh "
        f"({-comp['energy_reduction_percent']:.2f}%), CO₂ by {-comp['co2_reduction_kg']:,.1f} kg, "
        f"and total cost by ₹{-comp['cost_savings_inr']:,.0f}.",
    ]
    if prod_change is not None:
        lines.append(f"Modelled production change: {prod_change:+.2f}%.")
    lines.append(f"Feasibility: {feasibility}. Confidence: {confidence}. Data support: {data_support}.")
    if annualised:
        lines.append(
            f"If this {annualised['window_days']}-day window is representative, annualised effect ≈ "
            f"{annualised['energy_kwh']:,.0f} kWh, {annualised['co2_kg'] / 1000:,.1f} t CO₂, "
            f"₹{annualised['cost_inr']:,.0f}."
        )
    lines.append("Validate with engineering and a controlled plant trial before implementation.")

    result = _json_safe({
        "ok": True, "scenario_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source, "machine_id": machine, "rows_used": len(base), "machines_used": n_machines,
        "levers": values, "baseline": b, "scenario": s, "comparison": comp,
        "production": {"change_percent": prod_change, "baseline_units": b["units"], "scenario_units": s["units"]},
        "machines": _machine_rows(base, bp, sp), "waterfall": waterfall,
        "feasibility": feasibility, "confidence": confidence,
        "model_quality": quality_label, "data_support": data_support,
        "warnings": warnings,
        "assumptions": [
            "Saved Module 3 energy and CO₂ models are used without retraining.",
            "Baseline = model prediction on the selected records; scenario = same records with levers applied.",
            "Lag and rolling features stay as stored in the processed dataset.",
            "Throughput is assumed proportional to load; models do not predict output.",
            "Costs use the entered energy/carbon prices plus a peak-hour tariff premium for peak shifting.",
        ],
        "report": lines,
        "disclaimer": "Decision-support estimate only; not a machine controller.",
    })
    _append_result(result)
    return result


def sweep_request(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid sensitivity request.")
    ctx = _context(payload.get("economics"))
    cfg = ctx["cfg"]
    name = payload.get("lever")
    if name not in cfg:
        raise ValueError("Select a valid lever.")
    c = cfg[name]
    if not ctx["avail"][name][0]:
        raise ValueError(f"{c['label']} is unavailable: {ctx['avail'][name][1]}")
    points = payload.get("values")
    if not points:
        n = 9
        points = [c["min"] + (c["max"] - c["min"]) * i / (n - 1) for i in range(n)]
    if not isinstance(points, list) or len(points) > MAX_SWEEP_POINTS:
        raise ValueError(f"Provide up to {MAX_SWEEP_POINTS} sensitivity values.")
    base_levers = _clean_values(payload.get("base_levers", {}), ctx, require=False)

    machine = str(payload.get("machine_id") or "all")
    base, _ = _baseline_rows(ctx["history"],str(payload.get("source") or "history_30"),machine,ctx["models"])
    base, _ = _valid_rows(base, ctx["models"])
    bp = _predict(base, ctx["models"])

    rows = []
    for raw in points:
        x = _number(raw, c["label"])
        if not c["min"] <= x <= c["max"]:
            raise ValueError(f"{c['label']} values must be between {c['min']} and {c['max']}.")
        vals = dict(base_levers)
        vals.pop(name, None)
        if x != 0:
            vals[name] = x
        _, _, b, s = _core(base, bp, vals, ctx)
        comp = _compare(b, s)
        rows.append({"parameter": name, "value": round(x, 6),
                     "energy_reduction_kwh": comp["energy_reduction_kwh"],
                     "co2_reduction_kg": comp["co2_reduction_kg"],
                     "cost_savings_inr": comp["cost_savings_inr"]})
    pd.DataFrame(rows).to_csv(SWEEP_PATH, index=False)
    return {"ok": True, "lever": name, "label": c["label"], "unit": c["unit"], "results": _json_safe(rows)}


def whatif_meta():
    ctx = _context(None)
    levers = {}
    for name, c in ctx["cfg"].items():
        ok, reason = ctx["avail"][name]
        levers[name] = {"label": c["label"], "unit": c["unit"], "kind": c["kind"], "min": c["min"],
                        "max": c["max"], "step": c.get("step", 1), "available": ok, "reason": reason,
                        "engineering_approved": c.get("engineering_approved", None)}
    ready = any(v["available"] for v in levers.values())
    return _json_safe({
        "status": "ready" if ready else "configuration_required",
        "message": "Ready" if ready else "No levers are available.",
        "sources": SOURCES, "default_source": "history_30",
        "machines": sorted(ctx["history"][MACHINE_COL].unique().tolist()),
        "presets": ctx["presets"], "levers": levers,
        "economics": ctx["econ"], "model_quality": ctx["metadata"],
    })


def _append_result(result):
    comp = result["comparison"]
    row = {"scenario_id": result["scenario_id"], "created_at": result["created_at"],
           "machine_id": result["machine_id"], "source": result["source"],
           "feasibility": result["feasibility"], "confidence": result["confidence"],
           "energy_reduction_kwh": comp["energy_reduction_kwh"], "co2_reduction_kg": comp["co2_reduction_kg"],
           "cost_savings_inr": comp["cost_savings_inr"], "levers_json": json.dumps(result["levers"])}
    pd.DataFrame([row]).to_csv(RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False)


# --------------------------------------------------------------------------- saved scenarios
def list_saved():
    items = _read_json(SAVED_PATH, [])
    return items if isinstance(items, list) else []


def save_scenario(name, payload, result):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Enter a scenario name.")
    if len(name.strip()) > 100:
        raise ValueError("Scenario name must be 100 characters or fewer.")
    items = list_saved()
    keep = {k: payload.get(k) for k in ("source", "machine_id", "levers", "economics")}
    item = {"saved_id": str(uuid.uuid4()), "name": name.strip(),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "machine_id": str(result.get("machine_id", "")),
            "payload": _json_safe(keep), "result": _json_safe(result)}
    items.append(item)
    _write_json_atomic(SAVED_PATH, items)
    return item


def delete_scenario(scenario_id):
    items = list_saved()
    updated = [i for i in items if i.get("saved_id") != scenario_id]
    if len(updated) == len(items):
        return False
    _write_json_atomic(SAVED_PATH, updated)
    return True


def compare_saved_scenarios(scenario_ids):
    if not isinstance(scenario_ids, list) or not scenario_ids:
        raise ValueError("Select saved scenarios to compare.")
    if len(scenario_ids) > MAX_COMPARE:
        raise ValueError(f"Compare up to {MAX_COMPARE} scenarios.")
    lookup = {i.get("saved_id"): i for i in list_saved()}
    if any(sid not in lookup for sid in scenario_ids):
        raise ValueError("One or more selected saved scenarios no longer exist.")
    rows = []
    for sid in scenario_ids:
        item = lookup[sid]
        res = item.get("result", {})
        comp = res.get("comparison", {})
        rows.append({"saved_id": sid, "name": item.get("name"), "machine_id": item.get("machine_id"),
                     "feasibility": res.get("feasibility"), "confidence": res.get("confidence"),
                     "energy_reduction_kwh": comp.get("energy_reduction_kwh"),
                     "co2_reduction_kg": comp.get("co2_reduction_kg"),
                     "cost_savings_inr": comp.get("cost_savings_inr")})
    return {"ok": True, "items": rows}
