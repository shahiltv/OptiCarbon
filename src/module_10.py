"""
OPTICARBON - Module 10 (v2): Adaptive Optimization Engine

Pipeline per anomaly record
  1. SIGNALS      robust z-scores vs. the machine's own history
  2. DIAGNOSE     match a playbook (cause class) from anomaly text + signals
  3. QUANTIFY     recoverable = measured excess (actual - expected) x realisation
  4. VALIDATE     optional counterfactual ensemble (uncertainty-aware) as evidence
  5. SCORE        confidence + UCB-style ranking
  6. LEARN        outcomes (action_outcomes.csv) update realisation per playbook
  7. RECUR        interval_log.csv -> recurrence, annualised savings, payback

Everything industry-specific lives in PROFILE (defaults below, overridable by
config/industry_profile.json): column names, prices, signals, playbooks.
"""
from __future__ import annotations

import copy
import json
import logging
import operator
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BASE_DIR = Path(__file__).resolve().parent.parent

HISTORY_PATH = BASE_DIR / "data" / "preprocessed" / "co2_plant_processed.csv"
ANOMALY_PATH = BASE_DIR / "outputs" / "module5" / "anomaly_results.csv"
ROOT_CAUSE_PATH = BASE_DIR / "outputs" / "module9" / "actual_root_cause.csv"
PROFILE_PATH = BASE_DIR / "config" / "industry_profile.json"

OUTPUT_DIR = BASE_DIR / "outputs" / "module10"
INTERVAL_LOG_PATH = OUTPUT_DIR / "interval_log.csv"
OUTCOMES_PATH = OUTPUT_DIR / "action_outcomes.csv"
RESULTS_PATH = OUTPUT_DIR / "optimization_results.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | MODULE 10 | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================
# INDUSTRY PROFILE  (the only part to change for a new plant)
# ============================================================

DEFAULT_PROFILE = {
    "industry": "automotive_manufacturing",

    # Map YOUR column names to the engine's roles.
    "columns": {
        "machine": "machine_id",
        "machine_type": "machine_type",
        "timestamp": "timestamp",
        "record_id": "record_id",
        "energy": "total_energy_kwh_eq",
        "co2": "co2_actual_kg",
        "expected_energy": "expected_energy_kwh_eq",
        "expected_co2": "expected_co2_kg",
        "excess_energy": "excess_energy_kwh",
        "excess_co2": "excess_co2_kg",
        "anomaly_flag": "is_anomaly",
        "anomaly_text": ["anomaly_reasons", "anomaly_reason", "anomaly_type"],
    },

    # Numeric columns turned into robust z-scores per machine.
    "signals": [
        "load_percent", "temperature_c", "efficiency_percent",
        "operating_hours", "electricity_kwh", "natural_gas_m3",
        "compressed_air_m3", "diesel_liters",
    ],

    "prices": {"energy_inr_per_kwh": 8.0, "carbon_inr_per_tonne": 2000.0},

    "thresholds": {
        "min_baseline_rows": 100,     # machine history needed before falling back to type/global
        "materiality_inr": 25.0,      # below this -> "monitor", not an action
        "high_value_inr": 1000.0,
        "medium_value_inr": 100.0,
        "high_excess_percent": 100.0,
        "min_recurrence_obs": 168,    # intervals seen before annualising
    },

    "adaptive": {
        "shrinkage_k": 3,             # outcomes needed to half-trust learned ratio
        "exploration_c": 0.3,         # UCB bonus for playbooks with few outcomes
    },

    # Counterfactual evidence model (history-trained, no lag features).
    "structural": {
        "enabled": True,
        "features": ["load_percent", "temperature_c",
                     "efficiency_percent", "operating_hours"],
        "n_boot": 6,
        "min_rows": 200,
        "max_train_rows": 20000,
        "grid_points": 25,
        "lower_q": 0.05,
        "upper_q": 0.95,
    },

    # Playbook ids a qualified engineer has signed off. Only these may
    # become recommendation_type = "actionable".
    "approved_playbooks": [],

    # Optional verified limits: {"temperature_c": {"min": 20, "max": 90}}
    "engineering_bounds": {},

    # Each playbook = a cause class. `when` = [signal, stat, op, threshold].
    "playbooks": [
        {
            "id": "fuel_surge",
            "title": "Generator fuel-consumption surge investigation",
            "text": ["fuel", "diesel", "surge"],
            "machine_types": ["genset", "diesel", "generator"],
            "when": [["diesel_liters", "z", ">=", 3.0]],
            "target_signal": "diesel_liters",
            "category": "maintenance",
            "realisation_prior": 0.60,
            "cost_inr": None,
            "action": ("Check injectors, fuel leaks/theft, governor and "
                       "loading profile; confirm the genset is not running "
                       "lightly loaded or unnecessarily."),
        },
        {
            "id": "compressed_air_leak",
            "title": "Compressed-air leak survey",
            "text": ["air leak", "compressed air"],
            "machine_types": ["press", "compressor", "assembly"],
            "when": [["compressed_air_m3", "z", ">=", 3.0]],
            "target_signal": "compressed_air_m3",
            "category": "maintenance",
            "realisation_prior": 0.70,
            "cost_inr": None,
            "action": ("Run an ultrasonic leak survey on this line, check "
                       "couplings/FRLs/valves, and compare off-shift air "
                       "demand with production-time demand."),
        },
        {
            "id": "thermal_excess",
            "title": "Thermal-process excess investigation",
            "text": ["thermal", "natural gas", "temperature"],
            "machine_types": ["paint", "engine", "oven", "furnace"],
            "when": [["temperature_c", "z", ">=", 2.5],
                     ["natural_gas_m3", "z", ">=", 3.0]],
            "target_signal": "temperature_c",
            "category": "setpoint",
            "settable": True,
            "realisation_prior": 0.50,
            "cost_inr": None,
            "action": ("Check burner tuning, insulation/door seals, "
                       "temperature sensor calibration and idle-heating "
                       "schedule. Any setpoint change needs process-"
                       "engineering approval."),
        },
        {
            "id": "efficiency_loss",
            "title": "Efficiency-recovery inspection",
            "text": ["efficiency"],
            "machine_types": [],
            "when": [["efficiency_percent", "z", "<=", -2.0]],
            "target_signal": "efficiency_percent",
            "category": "maintenance",
            "realisation_prior": 0.60,
            "cost_inr": None,
            "action": ("Inspect fouling, filters, belts/bearings, "
                       "lubrication and calibration; efficiency is below "
                       "this machine's normal band."),
        },
        {
            "id": "generic_energy_excess",
            "title": "Energy-excess investigation",
            "fallback": True,
            "text": [],
            "when": [],
            "target_signal": "",
            "category": "investigation",
            "realisation_prior": 0.30,
            "cost_inr": None,
            "action": ("Compare actual vs expected energy and CO2, review "
                       "operating conditions, schedule and recent "
                       "maintenance for this machine."),
        },
    ],
    "extra_playbooks": [],
}

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt,
       "<": operator.lt, "==": operator.eq}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def load_profile(path: Path = PROFILE_PATH) -> dict:
    profile = copy.deepcopy(DEFAULT_PROFILE)
    if path.exists():
        profile = deep_merge(profile, json.loads(path.read_text("utf-8")))
    extra = profile.pop("extra_playbooks", [])
    fallback = [p for p in profile["playbooks"] if p.get("fallback")]
    normal = [p for p in profile["playbooks"] if not p.get("fallback")]
    profile["playbooks"] = normal + extra + fallback
    return profile


# ============================================================
# UTILITIES
# ============================================================

def read_csv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def norm_text(value) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def num(value):
    v = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(v) else float(v)


def make_record_id(machine, timestamp) -> str:
    ts = pd.to_datetime(timestamp, errors="coerce", utc=True)
    stamp = "" if pd.isna(ts) else ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{str(machine).strip()}|{stamp}"


def value_inr(energy_kwh: float, co2_kg: float, P: dict) -> float:
    pr = P["prices"]
    return (energy_kwh * pr["energy_inr_per_kwh"]
            + co2_kg / 1000.0 * pr["carbon_inr_per_tonne"])


def prepare(df: pd.DataFrame, P: dict) -> pd.DataFrame:
    c = P["columns"]
    out = df.copy()
    out[c["timestamp"]] = pd.to_datetime(out[c["timestamp"]],
                                         errors="coerce", utc=True)
    out[c["machine"]] = out[c["machine"]].astype(str).str.strip()
    if c["machine_type"] in out.columns:
        out[c["machine_type"]] = out[c["machine_type"]].astype(str).str.strip()
    return out


# ============================================================
# 1. ROBUST BASELINES / SIGNALS
# ============================================================

class Baselines:
    """Median / robust-scale per machine -> machine type -> global."""

    def __init__(self, history: pd.DataFrame, P: dict):
        self.P = P
        c = P["columns"]
        self.m, self.t = c["machine"], c["machine_type"]
        self.h = history
        self.min_rows = P["thresholds"]["min_baseline_rows"]
        self.signals = [s for s in P["signals"] if s in history.columns]
        for col in set(self.signals + [c["energy"], c["co2"]]):
            if col in self.h.columns:
                self.h[col] = pd.to_numeric(self.h[col], errors="coerce")
        self._cache, self._floor = {}, {}

    def stats(self, machine, mtype, col) -> dict:
        key = (machine, mtype, col)
        if key in self._cache:
            return self._cache[key]

        if col not in self._floor:
            v = self.h[col].dropna().abs() if col in self.h.columns else []
            self._floor[col] = 0.05 * float(np.quantile(v, 0.95)) if len(v) else 0.0

        v, scope = pd.Series(dtype=float), "none"
        if col in self.h.columns:
            for scope, mask in (
                ("machine", self.h[self.m] == machine),
                ("machine_type", self.h[self.t] == mtype
                 if self.t in self.h.columns else None),
                ("global", None),
            ):
                v = (self.h.loc[mask, col] if mask is not None
                     else self.h[col]).dropna()
                if len(v) >= self.min_rows or scope == "global":
                    break

        med = float(v.median()) if len(v) else 0.0
        mad = 1.4826 * float(np.median(np.abs(v - med))) if len(v) else 0.0
        std = float(v.std()) if len(v) > 1 else 0.0
        scale = max(mad, 0.5 * std, 0.02 * abs(med), self._floor[col], 1e-6)

        self._cache[key] = {"median": med, "scale": scale,
                            "n": int(len(v)), "scope": scope}
        return self._cache[key]

    def quantiles(self, machine, col, lo, hi):
        v = self.h.loc[self.h[self.m] == machine, col].dropna() \
            if col in self.h.columns else pd.Series(dtype=float)
        if len(v) < self.min_rows and col in self.h.columns:
            v = self.h[col].dropna()
        if v.empty:
            return None
        return float(v.quantile(lo)), float(v.quantile(hi))


def record_signals(rec, base: Baselines, P: dict) -> dict:
    c = P["columns"]
    machine, mtype = rec[c["machine"]], rec.get(c["machine_type"], "")
    out = {}
    for s in base.signals:
        v = num(rec.get(s))
        if v is None:
            continue
        st = base.stats(machine, mtype, s)
        out[s] = {
            "value": v, "typical": st["median"],
            "z": float(np.clip((v - st["median"]) / st["scale"], -50, 50)),
            "n": st["n"], "scope": st["scope"],
        }
    return out


# ============================================================
# 2. DIAGNOSE: playbook matching
# ============================================================

def match_playbook(rec, signals: dict, P: dict):
    c = P["columns"]
    text = norm_text(" ".join(str(rec.get(col, "")) for col in c["anomaly_text"]))
    mtype = norm_text(rec.get(c["machine_type"], ""))

    best = None
    for pb in P["playbooks"]:
        if pb.get("fallback"):
            continue
        score, why = 0.0, []
        if any(norm_text(k) in text for k in pb.get("text", [])):
            score += 2.0
            why.append("anomaly text")
        for sig, stat, op, thr in pb.get("when", []):
            s = signals.get(sig)
            if s and OPS[op](s[stat], thr):
                score += 1.5
                why.append(f"{sig} {stat}={s[stat]:.1f}")
        if score > 0 and any(norm_text(k) in mtype
                             for k in pb.get("machine_types", [])):
            score += 0.5
            why.append("machine type")
        if score >= 1.5 and (best is None or score > best[0]):
            best = (score, pb, why)

    if best:
        return best[1], best[2], best[0]
    fb = next(p for p in P["playbooks"] if p.get("fallback"))
    return fb, ["no specific signature - generic"], 0.0


# ============================================================
# 3. QUANTIFY: measured excess is the savings basis
# ============================================================

def excess_of(rec, base: Baselines, P: dict):
    c = P["columns"]
    machine, mtype = rec[c["machine"]], rec.get(c["machine_type"], "")

    def pick(ex_col, actual_col, expected_col):
        ex = num(rec.get(ex_col))
        if ex is not None and ex > 0:
            return ex, "Module 5 excess column"
        a, e = num(rec.get(actual_col)), num(rec.get(expected_col))
        if a is not None and e is not None:
            return max(0.0, a - e), "actual - expected"
        if a is not None:
            return (max(0.0, a - base.stats(machine, mtype, actual_col)["median"]),
                    "actual - history median")
        return 0.0, "unavailable"

    e, e_src = pick(c["excess_energy"], c["energy"], c["expected_energy"])
    k, k_src = pick(c["excess_co2"], c["co2"], c["expected_co2"])
    return e, k, e_src if e_src == k_src else f"{e_src} / {k_src}"


# ============================================================
# 4. VALIDATE: counterfactual ensemble (evidence, not the savings)
# ============================================================

class Structural:
    """Bootstrap ensemble WITHOUT lag/roll features so lever changes act."""

    def __init__(self, history: pd.DataFrame, P: dict):
        self.ok = False
        self.P = P
        cfg = P["structural"]
        c = P["columns"]
        feats = [f for f in cfg["features"] if f in history.columns]
        if not cfg["enabled"] or not feats or len(history) < cfg["min_rows"]:
            return
        if c["energy"] not in history.columns or c["co2"] not in history.columns:
            return

        d = history
        if len(d) > cfg["max_train_rows"]:
            d = d.sample(cfg["max_train_rows"], random_state=42)

        dummies = pd.get_dummies(d[c["machine"]].astype(str), prefix="m", dtype=int)
        X = pd.concat(
            [d[feats].apply(pd.to_numeric, errors="coerce"), dummies], axis=1
        )
        self.feats, self.cols = feats, list(X.columns)
        self.machine_cols = list(dummies.columns)
        self.members = {}

        for key in ("energy", "co2"):
            y = pd.to_numeric(d[c[key]], errors="coerce")
            keep = y.notna().to_numpy()
            Xt, yt = X[keep], y[keep]
            if len(Xt) < cfg["min_rows"]:
                return
            ms = []
            for seed in range(cfg["n_boot"]):
                idx = np.random.RandomState(seed).choice(len(Xt), len(Xt))
                m = HistGradientBoostingRegressor(
                    max_iter=120, learning_rate=0.1,
                    max_leaf_nodes=15, random_state=seed)
                m.fit(Xt.iloc[idx], yt.iloc[idx])
                ms.append(m)
            self.members[key] = ms
        self.ok = True

    def _row(self, rec, machine) -> pd.DataFrame:
        x = {f: num(rec.get(f)) if num(rec.get(f)) is not None else np.nan
             for f in self.feats}
        for mc in self.machine_cols:
            x[mc] = 0
        if f"m_{machine}" in x:
            x[f"m_{machine}"] = 1
        return pd.DataFrame([x])[self.cols]

    def evaluate(self, rec, machine, lever, values):
        """Per-candidate savings (members x candidates) for energy, co2, value."""
        x0 = self._row(rec, machine)
        X1 = pd.concat([x0] * len(values), ignore_index=True)
        X1[lever] = list(values)
        out = {}
        for key, ms in self.members.items():
            base = np.array([m.predict(x0)[0] for m in ms])
            new = np.array([m.predict(X1) for m in ms])
            out[key] = base[:, None] - new
        val = (out["energy"] * self.P["prices"]["energy_inr_per_kwh"]
               + out["co2"] / 1000.0 * self.P["prices"]["carbon_inr_per_tonne"])
        return out["energy"], out["co2"], val


def model_evidence(rec, machine, pb, signals, struct: Structural,
                   base: Baselines, P: dict) -> dict:
    """Restore-to-typical check, and optional safe setpoint search."""
    lever = pb.get("target_signal", "")
    empty = {"available": False, "agrees": False, "note": "model evidence unavailable"}
    if not struct or not struct.ok or lever not in getattr(struct, "feats", []):
        return empty
    sig = signals.get(lever)
    if not sig:
        return empty

    cfg = P["structural"]
    eng = P["engineering_bounds"].get(lever, {})

    def clip_bounds(lo, hi):
        if "min" in eng:
            lo = max(lo, eng["min"])
        if "max" in eng:
            hi = min(hi, eng["max"])
        return lo, hi

    # (a) restore this variable to the machine's typical value
    lo, hi = clip_bounds(-np.inf, np.inf)
    typical = float(np.clip(sig["typical"], lo, hi))
    e, c, v = struct.evaluate(rec, machine, lever, [typical])
    mean_v, sd_v = float(v.mean()), float(v.std())
    result = {
        "available": True, "lever": lever, "proposed": typical,
        "kind": "restore to machine typical",
        "energy_effect": float(e.mean()), "co2_effect": float(c.mean()),
        "value_mean": mean_v, "value_sd": sd_v,
        "agrees": mean_v - 2 * sd_v > 0,
    }

    # (b) setpoint search, only for playbooks the plant marks settable
    if pb.get("settable"):
        q = base.quantiles(machine, lever, cfg["lower_q"], cfg["upper_q"])
        if q:
            lo, hi = clip_bounds(*q)
            grid = [g for g in np.linspace(lo, hi, cfg["grid_points"])
                    if not np.isclose(g, sig["value"])]
            if grid:
                e, c, v = struct.evaluate(rec, machine, lever, grid)
                lcb = v.mean(axis=0) - 2 * v.std(axis=0)
                i = int(np.argmax(lcb))
                if lcb[i] > 0 and e[:, i].mean() >= 0 and c[:, i].mean() >= 0:
                    result.update({
                        "kind": "model-optimal setpoint within history",
                        "proposed": float(grid[i]),
                        "energy_effect": float(e[:, i].mean()),
                        "co2_effect": float(c[:, i].mean()),
                        "value_mean": float(v[:, i].mean()),
                        "value_sd": float(v[:, i].std()),
                        "agrees": True,
                    })
    return result


# ============================================================
# 5/6/7. SCORE, LEARN, RECUR
# ============================================================

def learned_factors(P: dict) -> dict:
    df = read_csv(OUTCOMES_PATH, required=False)
    if df.empty or not {"playbook_id", "predicted_savings_inr",
                        "actual_savings_inr"} <= set(df.columns):
        return {}
    k = P["adaptive"]["shrinkage_k"]
    out = {}
    for pid, g in df.dropna(subset=["actual_savings_inr"]).groupby("playbook_id"):
        pred = pd.to_numeric(g["predicted_savings_inr"], errors="coerce").sum()
        act = pd.to_numeric(g["actual_savings_inr"], errors="coerce").sum()
        ratio = act / pred if pred > 0 else 1.0
        n = len(g)
        w = n / (n + k)
        out[pid] = {"factor": (1 - w) + w * float(np.clip(ratio, 0.1, 1.5)),
                    "n": n}
    return out


def record_outcome(record_id: str, actual_savings_inr: float,
                   status: str = "implemented", notes: str = "") -> None:
    """Call after an engineer verifies the result of an action."""
    res = read_csv(RESULTS_PATH)
    row = res.loc[res["record_id"] == record_id]
    if row.empty:
        raise KeyError(f"{record_id} not found in {RESULTS_PATH.name}")
    row = row.iloc[0]
    new = pd.DataFrame([{
        "record_id": record_id, "machine_id": row["machine_id"],
        "machine_type": row["machine_type"], "playbook_id": row["playbook_id"],
        "predicted_savings_inr": row["total_estimated_savings_inr"],
        "actual_savings_inr": actual_savings_inr, "status": status,
        "date": pd.Timestamp.utcnow().isoformat(), "notes": notes,
    }])
    old = read_csv(OUTCOMES_PATH, required=False)
    pd.concat([old, new], ignore_index=True).to_csv(OUTCOMES_PATH, index=False)


def update_interval_log(all_rows: pd.DataFrame, results: list, P: dict) -> pd.DataFrame:
    c = P["columns"]
    pb_of = {r["record_id"]: r["playbook_id"] for r in results}
    cur = pd.DataFrame({
        "record_id": all_rows["_rid"],
        "machine_id": all_rows[c["machine"]],
        "timestamp": all_rows[c["timestamp"]],
        "is_anomaly": all_rows["_is_anom"],
        "playbook_id": all_rows["_rid"].map(pb_of).fillna(""),
    })
    old = read_csv(INTERVAL_LOG_PATH, required=False)
    if not old.empty:
        old["timestamp"] = pd.to_datetime(old["timestamp"], errors="coerce", utc=True)
    log = pd.concat([old, cur], ignore_index=True)
    log = log.drop_duplicates(["machine_id", "timestamp"], keep="last")
    log.to_csv(INTERVAL_LOG_PATH, index=False)
    return log


def recurrence(log: pd.DataFrame, machine: str, pid: str):
    g = log[log["machine_id"] == machine]
    ts = np.sort(g["timestamp"].dropna().unique())
    n = len(ts)
    if n < 2:
        return 0.0, n, 8760.0
    hours = max(float(np.median(np.diff(ts)) / np.timedelta64(1, "h")), 1e-3)
    k = g.loc[g["playbook_id"] == pid, "timestamp"].nunique()
    return k / n, n, 8760.0 / hours


# ============================================================
# OPTIMISE ONE RECORD
# ============================================================

def confidence(points: int) -> str:
    return "High" if points >= 4 else "Medium" if points >= 2 else "Low"


def optimize_one(rec, P, base, struct, rc_drivers, factors):
    c, T = P["columns"], P["thresholds"]
    machine = rec[c["machine"]]
    mtype = rec.get(c["machine_type"], "")

    signals = record_signals(rec, base, P)
    pb, why, match_score = match_playbook(rec, signals, P)
    pid = pb["id"]

    excess_e, excess_c, excess_src = excess_of(rec, base, P)
    excess_pct = num(rec.get("excess_energy_percent")) or 0.0

    learned = factors.get(pid, {"factor": 1.0, "n": 0})
    realisation = min(1.0, pb["realisation_prior"] * learned["factor"])

    rec_e, rec_c = excess_e * realisation, excess_c * realisation
    rec_value = value_inr(rec_e, rec_c, P)
    upper_value = value_inr(excess_e, excess_c, P)
    low_value = rec_value * 0.5

    evidence = model_evidence(rec, machine, pb, signals, struct, base, P)

    # ---- confidence points
    pts = 0
    pts += 1 if evidence.get("agrees") else 0
    pts += 1 if excess_pct >= 20 or excess_e >= 10 else 0
    target = pb.get("target_signal", "")
    pts += 1 if target and target in rc_drivers.get(rec["_rid"], set()) else 0
    pts += 1 if target in signals and signals[target]["n"] >= T["min_baseline_rows"] else 0
    pts += 1 if learned["n"] >= 3 else 0
    conf = confidence(pts)

    # ---- classification
    material = rec_value >= T["materiality_inr"]
    if material and pid in P["approved_playbooks"]:
        rtype, status = "actionable", "Engineering-approved playbook - review required"
    elif material:
        rtype, status = "exploratory", "Data-supported estimate - engineering approval pending"
    else:
        rtype, status = "diagnostic", "Below materiality - monitor"

    # ---- scenario text (what the card shows)
    cur = typ = np.nan
    scenario = ""
    if target and target in signals:
        cur, typ = signals[target]["value"], signals[target]["typical"]
        scenario = (f"{target} {cur:.2f} -> {typ:.2f} "
                    f"(typical for {machine}, {signals[target]['scope']} baseline)")
    if evidence.get("available") and evidence.get("kind", "").startswith("model-optimal"):
        typ = evidence["proposed"]
        scenario = (f"{target} {cur:.2f} -> {typ:.2f} "
                    "(model-optimal within historical support)")
    if not scenario:
        scenario = (f"Excess of {excess_e:.1f} kWh / {excess_c:.1f} kg CO2 "
                    "above expected; no single parameter isolated")

    note = (f"Recoverable {rec_e:.2f} kWh / {rec_c:.2f} kg CO2 = "
            f"{realisation:.0%} of measured excess "
            f"({excess_e:.2f} kWh / {excess_c:.2f} kg; source: {excess_src}). "
            f"Matched '{pid}' via {', '.join(why)}. ")
    if evidence.get("available"):
        note += (f"Model check: {'supports' if evidence['agrees'] else 'does not confirm'} "
                 f"a {evidence['energy_effect']:+.2f} kWh / "
                 f"{evidence['co2_effect']:+.2f} kg effect.")
    else:
        note += "Model check unavailable for this parameter."

    # ---- priority + ranking (UCB: favour under-tested playbooks)
    if not material:
        priority = "Low"
    elif rec_value >= T["high_value_inr"] or excess_pct >= T["high_excess_percent"]:
        priority = "High"
    elif rec_value >= T["medium_value_inr"]:
        priority = "Medium"
    else:
        priority = "Low"

    conf_w = {"Low": 0.6, "Medium": 0.85, "High": 1.0}[conf]
    bonus = P["adaptive"]["exploration_c"] / np.sqrt(learned["n"] + 1)
    rank_score = rec_value * (learned["factor"] + bonus) * conf_w

    return {
        "record_id": rec["_rid"],
        "machine_id": machine,
        "machine_type": mtype,
        "timestamp": rec[c["timestamp"]],
        "anomaly_reason": " | ".join(
            str(rec.get(col)) for col in c["anomaly_text"]
            if pd.notna(rec.get(col)) and str(rec.get(col)) != ""),
        "playbook_id": pid,
        "playbook_match_basis": ", ".join(why),
        "category": pb["category"],
        "action_title": pb["title"],
        "recommended_action": pb["action"],
        "scenario_note": note,
        "scenario_changes": scenario,
        "optimized_parameter": target,
        "current_value": cur,
        "proposed_value": typ,
        "anomaly_excess_energy_kwh": excess_e,
        "anomaly_excess_co2_kg": excess_c,
        "anomaly_excess_source": excess_src,
        "anomaly_recovery_value_inr": upper_value,       # upper bound
        "realisation_factor": realisation,
        "expected_energy_reduction_kwh": rec_e,
        "expected_co2_reduction_kg": rec_c,
        "energy_cost_savings_inr": rec_e * P["prices"]["energy_inr_per_kwh"],
        "carbon_cost_savings_inr": rec_c / 1000.0 * P["prices"]["carbon_inr_per_tonne"],
        "total_estimated_savings_inr": rec_value,
        "savings_low_inr": low_value,
        "savings_high_inr": upper_value,
        "model_effect_energy_kwh": evidence.get("energy_effect", np.nan),
        "model_effect_co2_kg": evidence.get("co2_effect", np.nan),
        "model_agrees": bool(evidence.get("agrees", False)),
        "confidence": conf,
        "confidence_points": pts,
        "learned_outcomes_n": learned["n"],
        "rank_score": rank_score,
        "priority": priority,
        "recommendation_type": rtype,
        "recommendation_status": status,
        "validation_status": "Pending engineering review",
        "review_required": True,
        "savings_basis": "Per input interval; measured excess x realisation, not verified",
        "implementation_cost_inr": pb.get("cost_inr"),
        "_playbook_cost": pb.get("cost_inr"),
    }


def add_recurrence(results: list, log: pd.DataFrame, P: dict) -> None:
    min_obs = P["thresholds"]["min_recurrence_obs"]
    for r in results:
        rate, n_obs, per_year = recurrence(log, r["machine_id"], r["playbook_id"])
        cost = r.pop("_playbook_cost")
        r["recurrence_rate"] = round(rate, 4)
        r["intervals_observed"] = n_obs
        if n_obs >= min_obs and rate > 0:
            annual = r["total_estimated_savings_inr"] * rate * per_year
            r["annualised_savings_inr"] = annual
            r["payback_period"] = (
                f"{cost / (annual / 12):.1f} months" if cost and annual > 0
                else "Implementation cost not configured")
        else:
            r["annualised_savings_inr"] = np.nan
            r["payback_period"] = (
                f"Unavailable - {n_obs}/{min_obs} intervals observed")


# ============================================================
# MAIN
# ============================================================

def load_rc_drivers(P: dict) -> dict:
    """record_id -> set of features Module 9 says push the value UP."""
    df = read_csv(ROOT_CAUSE_PATH, required=False)
    if df.empty or "record_id" not in df.columns:
        return {}
    df = df[pd.to_numeric(df["shap_value"], errors="coerce") > 0]
    df = df[df["rank"] <= 2] if "rank" in df.columns else df
    return df.groupby("record_id")["feature"].agg(set).to_dict()


def run_module10() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    P = load_profile()
    c = P["columns"]
    logger.info("Starting adaptive optimization (%s profile).", P["industry"])

    history = prepare(read_csv(HISTORY_PATH), P)
    incoming = prepare(read_csv(ANOMALY_PATH), P)

    incoming["_rid"] = (
        incoming[c["record_id"]].astype(str)
        if c["record_id"] in incoming.columns
        else [make_record_id(m, t) for m, t in
              zip(incoming[c["machine"]], incoming[c["timestamp"]])])
    incoming["_is_anom"] = (
        incoming[c["anomaly_flag"]].astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes", "y"]))
    anomalies = incoming[incoming["_is_anom"]].copy()

    # History must not contain the anomalies being analysed.
    if not anomalies.empty:
        history = history[history[c["timestamp"]]
                          < anomalies[c["timestamp"]].min()].copy()
    if history.empty:
        raise ValueError("No historical records precede the incoming batch.")

    base = Baselines(history, P)
    struct = Structural(history, P) if P["structural"]["enabled"] else None
    rc_drivers = load_rc_drivers(P)
    factors = learned_factors(P)

    results, errors = [], []
    for _, rec in anomalies.iterrows():
        try:
            results.append(optimize_one(rec, P, base, struct, rc_drivers, factors))
        except Exception as exc:  # keep the batch alive
            logger.exception("Failed for %s", rec.get(c["machine"]))
            errors.append({"machine_id": rec.get(c["machine"]),
                           "timestamp": str(rec.get(c["timestamp"])),
                           "error": str(exc)})

    log = update_interval_log(incoming, results, P)
    add_recurrence(results, log, P)

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("rank_score", ascending=False)
    df.to_csv(RESULTS_PATH, index=False)
    df.to_csv(OUTPUT_DIR / "recommended_actions.csv", index=False)
    pd.DataFrame(errors).to_csv(OUTPUT_DIR / "optimization_errors.csv", index=False)

    def total(frame, col):
        return 0.0 if frame.empty else float(
            pd.to_numeric(frame[col], errors="coerce").fillna(0).sum())

    kind = df["recommendation_type"] if not df.empty else pd.Series(dtype=str)
    act, exp, dia = (df[kind == k] if not df.empty else df
                     for k in ("actionable", "exploratory", "diagnostic"))
    quantified = pd.concat([act, exp])

    summary = {
        "status": ("no_anomalies" if anomalies.empty
                   else "no_recommendations" if df.empty else "completed"),
        "industry_profile": P["industry"],
        "anomaly_records": len(anomalies),
        "recommendation_count": len(df),
        "actionable_count": len(act),
        "exploratory_count": len(exp),
        "diagnostic_count": len(dia),
        "failed_records": len(errors),
        "structural_model_active": bool(struct and struct.ok),
        "learned_playbooks": {k: v for k, v in factors.items()},
        "measured_excess_energy_kwh": total(df, "anomaly_excess_energy_kwh"),
        "measured_excess_co2_kg": total(df, "anomaly_excess_co2_kg"),
        "recovery_upper_bound_inr": total(df, "anomaly_recovery_value_inr"),
        "expected_energy_reduction_kwh": total(quantified, "expected_energy_reduction_kwh"),
        "expected_co2_reduction_kg": total(quantified, "expected_co2_reduction_kg"),
        "energy_cost_savings_inr": total(quantified, "energy_cost_savings_inr"),
        "carbon_cost_savings_inr": total(quantified, "carbon_cost_savings_inr"),
        "total_estimated_savings_inr": total(quantified, "total_estimated_savings_inr"),
        "approved_total_savings_inr": total(act, "total_estimated_savings_inr"),
        "message": ("Estimates = measured excess x realisation, not verified savings. "
                    "Engineering approval is required before implementation."),
    }
    (OUTPUT_DIR / "optimization_summary.json").write_text(
        json.dumps(summary, indent=4, default=str), encoding="utf-8")
    logger.info("Module 10 completed: %s", {k: summary[k] for k in (
        "anomaly_records", "actionable_count", "exploratory_count",
        "diagnostic_count", "failed_records")})
    return summary


if __name__ == "__main__":
    print(json.dumps(run_module10(), indent=4, default=str))
