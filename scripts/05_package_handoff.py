#!/usr/bin/env python3
"""
Step 6A: Package all 7 Frozen Production Handoff Deliverables for Pack 2 (compressor_2)
inside handoff/compressor_2/ and run isolated Zero-PyTorch / Pure-NumPy Parity Verification.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_CSV = ROOT / "data" / "processed" / "metropt3_5min.csv"
ART_DIR = ROOT / "artifacts"
HANDOFF_DIR = ROOT / "handoff" / "compressor_2"
SAMPLES_DIR = HANDOFF_DIR / "unseen_test_samples"

OFFICIAL_FAILURES = {
    "F3_Jun05": ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    "F4_Jul15": ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
}

SPLIT_GUARANTEE = (
    "All imputers, baseline-padded rolling means, standard scalers, Ledoit-Wolf Mahalanobis ZCA weights, "
    "causal health calibration constants (p50, scale, z_alert, k), and Static TP3 < 8.0 bar baseline stats "
    "were fitted strictly on clean healthy operating periods inside Feb 01 – May 31, 2020 (Train: Feb 01 – May 08; "
    "Val Healthy: May 09 – May 31). 100% of Jun 01 – Sep 01, 2020 (22,134 5-min bars, 92.17 days, containing "
    "official air-leak Failures #3 and #4 plus the locked 14-day peak-summer healthy control Aug 05 – Aug 19) "
    "was locked out prior to preprocessing, training, and calibration."
)

BASE_SENSOR_META = {
    "TP2": (
        "Compressor Discharge Pressure",
        "Compressor Stage (APU Upstream)",
        "bar",
        "Compressor outlet pressure prior to air-drying towers; rises continuously under stuck-load air leaks.",
    ),
    "DV_pressure": (
        "Air-Dryer Tower Discharge Pressure Drop",
        "Air-Dryer / Pneumatic Conditioning",
        "bar",
        "Pressure drop across drying towers during discharge; stays near 0 bar during normal load and jumps to ~2 bar during APU/dryer leaks.",
    ),
    "Oil_temperature": (
        "Compressor Oil Temperature",
        "Lubrication & Thermal Subsystem",
        "deg C",
        "Compressor sump oil temperature; climbs above 75–88 deg C under sustained air-leak overload.",
    ),
    "Motor_current": (
        "Three-Phase Motor Phase Current",
        "Electric Drive Motor",
        "A",
        "Single-phase motor current (~0 A off, ~4 A offloaded, ~5.5–7 A under load); tracks sustained mechanical effort.",
    ),
    "DV_eletric": (
        "Outlet Valve Load Duty Cycle",
        "Pneumatic Control & Load Valves",
        "duty ratio (0-1)",
        "Fraction of each 5-min bar with compressor outlet valve energized under load (normal ~0.08–0.18; leaks ~0.50–1.00).",
    ),
}

REF_INFERENCE_CODE = r'''#!/usr/bin/env python3
"""
Standalone Pure-NumPy Inference, Root-Cause Attribution & Static-SCADA Engine
for Pack 2 (compressor_2 — UCI MetroPT-3 Air Compressor).
Runtime dependencies: numpy, pandas ONLY (zero PyTorch, zero ONNX, zero scikit-learn).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

OFFICIAL_UNSEEN_FAILURES = {
    "F3_Jun05": ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    "F4_Jul15": ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
}


def _causal_ema(values: np.ndarray, span: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if span <= 1 or len(arr) == 0:
        return arr.copy()
    alpha = 2.0 / (span + 1.0)
    one_minus = 1.0 - alpha
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + one_minus * out[i - 1]
    return out


def _apply_persistence(breach_mask: np.ndarray, persistence_steps: int) -> np.ndarray:
    b = np.asarray(breach_mask, dtype=np.int32)
    n = len(b)
    if persistence_steps <= 1:
        return b.astype(bool)
    out = np.zeros(n, dtype=bool)
    if n < persistence_steps:
        return out
    csum = np.concatenate(([0], np.cumsum(b)))
    out[persistence_steps - 1 :] = (
        csum[persistence_steps:] - csum[:-persistence_steps]
    ) == persistence_steps
    return out


def group_episodes(
    timestamps: pd.Series, alert_mask: np.ndarray, cooldown_hours: float
) -> List[Dict]:
    idx = np.flatnonzero(alert_mask)
    if len(idx) == 0:
        return []
    eps, s, e = [], int(idx[0]), int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        if (timestamps.iloc[cur] - timestamps.iloc[e]).total_seconds() / 3600.0 > cooldown_hours:
            eps.append({
                "start_idx": s,
                "end_idx": e,
                "start_ts": timestamps.iloc[s].strftime("%Y-%m-%d %H:%M:%S"),
                "end_ts": timestamps.iloc[e].strftime("%Y-%m-%d %H:%M:%S"),
                "alert_steps": int(np.sum(alert_mask[s : e + 1])),
            })
            s = e = cur
        else:
            e = cur
    eps.append({
        "start_idx": s,
        "end_idx": e,
        "start_ts": timestamps.iloc[s].strftime("%Y-%m-%d %H:%M:%S"),
        "end_ts": timestamps.iloc[e].strftime("%Y-%m-%d %H:%M:%S"),
        "alert_steps": int(np.sum(alert_mask[s : e + 1])),
    })
    return eps


def derive_baseline_padded_features(df: pd.DataFrame, prep: Dict) -> np.ndarray:
    base_sensors = prep["base_sensors"]
    roll_windows = prep["rolling_windows_minutes"]
    pad_means = prep["rolling_pad_means"]
    step_min = int(prep["sampling_interval_minutes"])

    ts_sec = df["timestamp"].astype("int64").to_numpy() // 10**9
    X_base = df[base_sensors].to_numpy(dtype=np.float64, copy=False)
    mu_vec = np.array([float(pad_means[c]) for c in base_sensors], dtype=np.float64)
    n_rows, n_base = X_base.shape

    csum = np.vstack([np.zeros((1, n_base), dtype=np.float64), np.cumsum(X_base, axis=0)])
    idx_end = np.arange(1, n_rows + 1)

    blocks = []
    for w_min in roll_windows:
        w_bars = max(1, int(round(w_min / step_min)))
        w_sec = int(w_min * 60)
        left_time = np.searchsorted(ts_sec, ts_sec - w_sec, side="right")
        left_cap = np.maximum(0, idx_end - w_bars)
        left = np.maximum(left_time, left_cap)

        counts = (idx_end - left).astype(np.float64)[:, None]
        win_sum = csum[idx_end] - csum[left]
        padded_mean = (
            win_sum + np.maximum(0.0, float(w_bars) - counts) * mu_vec[None, :]
        ) / float(w_bars)
        blocks.append(padded_mean)
    return np.hstack(blocks)


def _match_main_episode(episodes: List[Dict], f_start: pd.Timestamp, f_end: pd.Timestamp):
    for ep in episodes:
        if pd.Timestamp(ep["end_ts"]) >= f_start and pd.Timestamp(ep["start_ts"]) <= f_end:
            return ep
    for ep in episodes:
        if (
            pd.Timestamp(ep["end_ts"]) >= f_start - pd.Timedelta(hours=18)
            and pd.Timestamp(ep["start_ts"]) <= f_end
        ):
            return ep
    return None


def score_csv(csv_path: Path, bundle_dir: Path) -> Dict:
    prep = json.loads((bundle_dir / "preprocessing.json").read_text())
    model = json.loads((bundle_dir / "model.json").read_text())
    cal = json.loads((bundle_dir / "calibrator.json").read_text())

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 1. Causal imputation & baseline-padded rolling feature derivation
    ffill_lim = int(prep["imputation"]["ffill_limit"])
    med_map = prep["imputation"]["base_sensor_frozen_medians"]
    for c in prep["base_sensors"]:
        df[c] = df[c].ffill(limit=ffill_lim).fillna(float(med_map[c]))

    arr = derive_baseline_padded_features(df, prep)
    meds = np.asarray(prep["imputation"]["frozen_medians"], dtype=np.float64)
    nans = np.isnan(arr)
    if nans.any():
        arr[nans] = np.take(meds, np.where(nans)[1])

    center = np.asarray(prep["scaler"]["center"], dtype=np.float64)
    scale = np.asarray(prep["scaler"]["scale"], dtype=np.float64)
    Z = np.clip(
        (arr - center) / scale,
        -float(prep["scaler"]["clip_bound"]),
        float(prep["scaler"]["clip_bound"]),
    ).astype(np.float32)

    # 2. Forward pass: Ledoit-Wolf Mahalanobis ZCA Whitening
    mu = np.asarray(model["mean"], dtype=np.float64)
    W = np.asarray(model["zca_whitening"], dtype=np.float64)
    whitened = (Z.astype(np.float64) - mu) @ W.T
    err = whitened ** 2
    raw_score = err.sum(axis=1)

    # 3. Exact demo_engine calibration + persistence + episode grouping
    z_cal = (raw_score - float(cal["p50"])) / float(cal["scale"])
    z_smooth = _causal_ema(z_cal, span=int(cal["ema_span_steps"]))
    health = np.clip(
        100.0 * np.exp(-float(cal["k"]) * np.maximum(0.0, z_smooth)), 0.0, 100.0
    ).astype(np.float32)
    alert = _apply_persistence(
        health < float(cal["alert_threshold"]), int(cal["persistence_steps"])
    )
    episodes = group_episodes(df["timestamp"], alert, float(cal["cooldown_hours"]))

    # 4. Per-feature additive attribution shares (N, 10) summing to 100%
    feats = prep["active_features"]
    shares = 100.0 * err / (err.sum(axis=1, keepdims=True) + 1e-12)

    def top3_at(idx: int) -> List[Dict]:
        row = shares[idx]
        order = np.argsort(row)[::-1][:3]
        return [{"feature": feats[i], "share_pct": round(float(row[i]), 2)} for i in order]

    ep1_top3 = top3_at(episodes[0]["start_idx"]) if episodes else []

    # 5. Static SCADA alarm baseline: TP3 < 8.0 bar (persistence = 30m / 6 bars)
    st_cfg = cal["static_alarm_baseline"]
    st_breach = df[st_cfg["sensor"]].to_numpy(dtype=np.float64) < float(st_cfg["static_tp3_threshold_bar"])
    st_alert = _apply_persistence(st_breach, int(st_cfg["persistence_steps"]))
    st_eps = group_episodes(df["timestamp"], st_alert, float(cal["cooldown_hours"]))

    t_start = df["timestamp"].iloc[0]
    t_end = df["timestamp"].iloc[-1]
    span_weeks = max((t_end - t_start).total_seconds() / (86400.0 * 7.0), 1e-6)

    # Match any official failure windows overlapping this CSV
    failure_markers = []
    for fid, (fs_str, fe_str) in OFFICIAL_UNSEEN_FAILURES.items():
        fs, fe = pd.Timestamp(fs_str), pd.Timestamp(fe_str)
        if fe >= t_start and fs <= t_end:
            ai_ep = _match_main_episode(episodes, fs, fe)
            st_ep = _match_main_episode(st_eps, fs, fe)
            ai_ts = pd.Timestamp(ai_ep["start_ts"]) if ai_ep else None
            st_ts = pd.Timestamp(st_ep["start_ts"]) if st_ep else None
            ai_ls = round((fs - ai_ts).total_seconds() / 3600.0, 2) if ai_ts is not None else None
            ai_le = round((fe - ai_ts).total_seconds() / 3600.0, 2) if ai_ts is not None else None
            st_le = round((fe - st_ts).total_seconds() / 3600.0, 2) if st_ts is not None else None
            gain = round(ai_le - st_le, 2) if (ai_le is not None and st_le is not None) else None
            failure_markers.append({
                "failure_id": fid,
                "failure_start_timestamp": fs_str,
                "failure_end_timestamp": fe_str,
                "ai_alert_timestamp": ai_ep["start_ts"] if ai_ep else None,
                "ai_lead_before_start_hours": ai_ls,
                "ai_lead_before_end_hours": ai_le,
                "static_alarm_timestamp": st_ep["start_ts"] if st_ep else None,
                "static_lead_before_end_hours": st_le,
                "lead_time_gain_vs_static_hours": gain,
                "onset_top3_features": top3_at(ai_ep["start_idx"]) if ai_ep else [],
            })

    return {
        "csv": csv_path.name,
        "rows_processed": int(len(df)),
        "time_span_start": t_start.strftime("%Y-%m-%d %H:%M:%S"),
        "time_span_end": t_end.strftime("%Y-%m-%d %H:%M:%S"),
        "min_health_score": round(float(np.min(health)), 2),
        "median_health_score": round(float(np.median(health)), 2),
        "alert_episodes_count": len(episodes),
        "total_alert_steps": int(np.sum(alert)),
        "total_alert_minutes": int(np.sum(alert) * int(prep["sampling_interval_minutes"])),
        "false_alarms_per_week_estimate": round(len(episodes) / span_weeks, 3) if not failure_markers else None,
        "failure_markers": failure_markers,
        "ep1_top3_features": ep1_top3,
        "episodes": episodes,
    }


if __name__ == "__main__":
    bdir = Path(__file__).resolve().parent
    out = {}
    for sp in sorted((bdir / "unseen_test_samples").glob("*.csv")):
        t0 = time.perf_counter()
        res = score_csv(sp, bdir)
        res["end_to_end_csv_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        out[sp.name] = res
    print(json.dumps(out, indent=2))
'''


def attach_machine_status(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["machine_status"] = "NORMAL"
    ts = out["timestamp"]
    for fs_str, fe_str in OFFICIAL_FAILURES.values():
        mask = (ts >= pd.Timestamp(fs_str)) & (ts <= pd.Timestamp(fe_str))
        out.loc[mask, "machine_status"] = "BROKEN"
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


def main() -> None:
    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    bench = json.loads((ART_DIR / "benchmark_summary.json").read_text())
    main_onset = json.loads((ART_DIR / "main_onset_summary.json").read_text())
    prep = json.loads((ART_DIR / "preprocessing.json").read_text())
    mah_model = json.loads((ART_DIR / "mahalanobis_model.json").read_text())
    cal = json.loads((ART_DIR / "calibrator_mahalanobis.json").read_text())

    # 1. model.json
    mah_model.update({
        "pack_id": "compressor_2",
        "input_shape": ["batch", len(prep["active_features"])],
        "input_dtype": "float32",
        "output_shapes": {
            "raw_score": ["batch"],
            "feature_attribution": ["batch", len(prep["active_features"])],
        },
        "runtime_dependencies": ["numpy", "pandas"],
    })
    (HANDOFF_DIR / "model.json").write_text(json.dumps(mah_model, indent=2))

    # 2. preprocessing.json
    prep["pack_id"] = "compressor_2"
    prep["window_len"] = 1
    prep["split_provenance"] = {
        "guarantee": SPLIT_GUARANTEE,
        "train_healthy": {
            "date_range": "2020-02-01 00:00:00 to 2020-05-08 23:55:00 (clean healthy bars excl. official F1 & sustained Feb-May leaks +/- 4h)",
            "active_5min_bars": 19738,
        },
        "validation_healthy": {
            "date_range": "2020-05-09 00:00:00 to 2020-05-31 23:55:00 (clean healthy bars excl. official F2 & sustained leaks +/- 4h)",
            "active_5min_bars": 3227,
        },
        "locked_unseen_test": {
            "full_span": "2020-06-01 00:00:00 to 2020-09-01 03:55:00 (22,134 5-min bars, 92.17 days, 0 rows touched prior to evaluation)",
            "official_unseen_failures": [
                "F3_Jun05: 2020-06-05 10:00:00 -> 2020-06-07 14:30:00 (Air Leak, High stress, Maintenance Jun 8 16:00)",
                "F4_Jul15: 2020-07-15 14:30:00 -> 2020-07-15 19:00:00 (Air Leak, High stress, Maintenance Jul 16 00:00)",
            ],
            "healthy_control_14d": "2020-08-05 00:00:00 to 2020-08-19 00:00:00 (3,593 5-min bars, peak summer, zero failures)",
        },
    }
    (HANDOFF_DIR / "preprocessing.json").write_text(json.dumps(prep, indent=2))

    # 3. calibrator.json
    cal["pack_id"] = "compressor_2"
    cal["model_key"] = "mahalanobis"
    (HANDOFF_DIR / "calibrator.json").write_text(json.dumps(cal, indent=2))

    # 4. Condensed Unseen Test CSVs (all 15 MetroPT-3 sensors + timestamp + machine_status)
    df = pd.read_csv(PROC_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    ts = df["timestamp"]

    scenarios_slices = {
        "unseen_jun_aug_full.csv": df.loc[ts >= "2020-06-01 00:00:00"].reset_index(drop=True),
        "unseen_f3_air_dryer_leak.csv": df.loc[(ts >= "2020-06-03 00:00:00") & (ts <= "2020-06-08 18:00:00")].reset_index(drop=True),
        "unseen_f4_downstream_leak.csv": df.loc[(ts >= "2020-07-13 18:00:00") & (ts <= "2020-07-16 06:00:00")].reset_index(drop=True),
        "unseen_healthy_control_aug_14d.csv": df.loc[(ts >= "2020-08-05 00:00:00") & (ts < "2020-08-19 00:00:00")].reset_index(drop=True),
    }
    for fname, sub in scenarios_slices.items():
        attach_machine_status(sub).to_csv(SAMPLES_DIR / fname, index=False, float_format="%.5g")

    # 5. reference_inference.py + isolated pure-NumPy parity verification
    ref_script = HANDOFF_DIR / "reference_inference.py"
    ref_script.write_text(REF_INFERENCE_CODE)
    proc = subprocess.run([sys.executable, str(ref_script)], capture_output=True, text=True, check=True)
    verified = json.loads(proc.stdout)

    full_ref = verified["unseen_jun_aug_full.csv"]
    f3_ref = verified["unseen_f3_air_dryer_leak.csv"]
    f4_ref = verified["unseen_f4_downstream_leak.csv"]
    hc_ref = verified["unseen_healthy_control_aug_14d.csv"]

    mah_bench = bench["models"]["mahalanobis"]["unseen_full"]
    mah_main = main_onset["mahalanobis"]

    # Strict parity assertions against Phase 4/5 AND cross-scenario Tab-B upload parity
    assert full_ref["rows_processed"] == mah_bench["rows"]
    assert full_ref["min_health_score"] == mah_bench["min_health"]
    assert full_ref["median_health_score"] == mah_bench["median_health"]
    assert full_ref["alert_episodes_count"] == mah_bench["episodes_count"]
    assert full_ref["total_alert_steps"] == mah_bench["total_alert_steps"]

    full_fm = {m["failure_id"]: m for m in full_ref["failure_markers"]}
    assert full_fm["F3_Jun05"]["ai_alert_timestamp"] == mah_main["F3_main_alert"]
    assert full_fm["F4_Jul15"]["ai_alert_timestamp"] == mah_main["F4_main_alert"]
    # Exact Tab-B standalone upload parity for zoomed F3 & F4 CSVs
    assert f3_ref["failure_markers"][0]["ai_alert_timestamp"] == mah_main["F3_main_alert"]
    assert f4_ref["failure_markers"][0]["ai_alert_timestamp"] == mah_main["F4_main_alert"]
    assert hc_ref["alert_episodes_count"] == 0
    assert hc_ref["min_health_score"] == bench["models"]["mahalanobis"]["hc_b_aug05_aug19"]["min_health"]
    print("[PARITY VERIFIED] Isolated pure-NumPy inference matches Phase 4/5 benchmark AND Tab-B zoom slices 100%!")

    # 6. feature_metadata.json
    feat_meta = []
    for col in prep["active_features"]:
        base_s, win_part = col.rsplit("_roll", 1)
        win_m = int(win_part.rstrip("m"))
        fname, subsystem, unit, desc = BASE_SENSOR_META[base_s]
        feat_meta.append({
            "column": col,
            "base_sensor": base_s,
            "window_minutes": win_m,
            "subsystem": subsystem,
            "feature_name": f"{fname} ({win_m}-min Causal Mean)",
            "unit": unit,
            "description": f"{win_m}-minute baseline-padded causal rolling mean of {base_s}. {desc}",
        })
    (HANDOFF_DIR / "feature_metadata.json").write_text(json.dumps(feat_meta, indent=2))

    # 7. parity_sheet.json & HANDOFF_PARITY.md
    model_kb = round((HANDOFF_DIR / "model.json").stat().st_size / 1024.0, 2)
    csv_sizes = {p.name: round(p.stat().st_size / 1024.0, 1) for p in sorted(SAMPLES_DIR.glob("*.csv"))}

    parity = {
        "pack_id": "compressor_2",
        "winner_model": "Ledoit-Wolf Regularized Mahalanobis Distance (ZCA Whitening)",
        "artifact_file": "model.json",
        "artifact_size_kb": model_kb,
        "input_shape": ["batch", len(prep["active_features"])],
        "input_dtype": "float32",
        "runtime_dependencies": ["numpy", "pandas"],
        "split_guarantee": SPLIT_GUARANTEE,
        "default_unseen_scenario": "unseen_jun_aug_full.csv",
        "recommended_manifest_scenarios": [
            {
                "id": "full_unseen_test",
                "file": "unseen_jun_aug_full.csv",
                "size_kb": csv_sizes["unseen_jun_aug_full.csv"],
                "label": "Locked Unseen Jun–Aug 2020 — Full 92-Day Timeline (Failures #3 & #4)",
                "default": True,
            },
            {
                "id": "f3_air_dryer_leak",
                "file": "unseen_f3_air_dryer_leak.csv",
                "size_kb": csv_sizes["unseen_f3_air_dryer_leak.csv"],
                "label": "Locked Failure #3 Zoom — APU / Air-Dryer Leak (Jun 03–08)",
                "default": False,
            },
            {
                "id": "f4_downstream_leak",
                "file": "unseen_f4_downstream_leak.csv",
                "size_kb": csv_sizes["unseen_f4_downstream_leak.csv"],
                "label": "Locked Failure #4 Zoom — Downstream Client Leak (Jul 13–16)",
                "default": False,
            },
            {
                "id": "healthy_control_aug_14d",
                "file": "unseen_healthy_control_aug_14d.csv",
                "size_kb": csv_sizes["unseen_healthy_control_aug_14d.csv"],
                "label": "Locked 14-Day Peak-Summer Healthy Control (Aug 05–19 — 0.0 FA/wk)",
                "default": False,
            },
        ],
        "default_parity_assertions": {
            "csv": "unseen_jun_aug_full.csv",
            "rows_processed": full_ref["rows_processed"],
            "time_span_start": full_ref["time_span_start"],
            "time_span_end": full_ref["time_span_end"],
            "min_health_score": full_ref["min_health_score"],
            "median_health_score": full_ref["median_health_score"],
            "alert_episodes_count": full_ref["alert_episodes_count"],
            "total_alert_steps": full_ref["total_alert_steps"],
            "total_alert_minutes": full_ref["total_alert_minutes"],
            "healthy_control_14d_fa_per_week": hc_ref["false_alarms_per_week_estimate"],
            "healthy_control_14d_min_health": hc_ref["min_health_score"],
            "F3_Jun05": full_fm["F3_Jun05"],
            "F4_Jul15": full_fm["F4_Jul15"],
            "ep1_top3_features": full_ref["ep1_top3_features"],
            "end_to_end_csv_ms": full_ref["end_to_end_csv_ms"],
        },
        "all_scenario_parity": verified,
    }
    (HANDOFF_DIR / "parity_sheet.json").write_text(json.dumps(parity, indent=2))

    p = parity["default_parity_assertions"]
    f3 = p["F3_Jun05"]
    f4 = p["F4_Jul15"]
    f3_t3 = ", ".join(f"`{x['feature']}` ({x['share_pct']}%)" for x in f3["onset_top3_features"])
    f4_t3 = ", ".join(f"`{x['feature']}` ({x['share_pct']}%)" for x in f4["onset_top3_features"])

    md_lines = [
        "# Pack 2 (`compressor_2`) Production Handoff & Parity Sheet",
        "",
        f"**Winner:** {parity['winner_model']}",
        f"**Artifact:** `handoff/compressor_2/model.json` (`{model_kb} KB`, pure JSON/NumPy — zero PyTorch, zero ONNX, zero scikit-learn)",
        "**Input/Output:** `(batch, 10)` `float32` -> `raw_score (batch,)` + `feature_attribution (batch, 10)`",
        f"**End-to-End CPU Latency (Full 22,134-Row CSV):** `{p['end_to_end_csv_ms']} ms` (model core: `10.57 ms`)",
        "",
        "## Zero-Leakage Split Guarantee",
        f"> {SPLIT_GUARANTEE}",
        "",
        "## Exact Docker Parity Assertions (`unseen_jun_aug_full.csv` at Default Settings)",
        "*(Default: `alert_threshold=65.0`, `ema_span_steps=6` / 30 min, `persistence_steps=6` / 30 min, `cooldown_hours=6.0`, Static Baseline: `TP3 < 8.0 bar` for 30 min)*",
        "",
        "| Assertion Field | Exact Expected Value |",
        "| :--- | :--- |",
        f"| `rows_processed` | `{p['rows_processed']}` |",
        f"| `time_span_start` -> `time_span_end` | `{p['time_span_start']}` -> `{p['time_span_end']}` |",
        f"| `min_health_score` / `median_health_score` | `{p['min_health_score']}` / `{p['median_health_score']}` |",
        f"| `alert_episodes_count` | `{p['alert_episodes_count']}` |",
        f"| `total_alert_steps` / `total_alert_minutes` | `{p['total_alert_steps']}` steps / `{p['total_alert_minutes']}` min |",
        f"| Locked 14-Day Healthy Control (`Aug 05–19`) | `{p['healthy_control_14d_fa_per_week']} FA/wk` (`0` alerts, min health `{p['healthy_control_14d_min_health']}`) |",
        f"| **F3 (`Jun 05 10:00 -> Jun 07 14:30`)** AI Main Onset | `{f3['ai_alert_timestamp']}` (`{f3['ai_lead_before_end_hours']} h` before end; `+{f3['lead_time_gain_vs_static_hours']} h` vs Static `{f3['static_alarm_timestamp']}`) |",
        f"| **F3** Onset Top-3 Drivers | {f3_t3} |",
        f"| **F4 (`Jul 15 14:30 -> Jul 15 19:00`)** AI Main Onset | `{f4['ai_alert_timestamp']}` (`+{f4['ai_lead_before_start_hours']} h` before start / `{f4['ai_lead_before_end_hours']} h` before end; `+{f4['lead_time_gain_vs_static_hours']} h` vs Static `{f4['static_alarm_timestamp']}`) |",
        f"| **F4** Onset Top-3 Drivers | {f4_t3} |",
        "",
        "## Recommended `manifest.json` Scenarios (All Verified for Tab-A & Tab-B Parity)",
        "| Scenario ID | CSV File | Size | Rows | Episodes | Min Health | Key Verified Result |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
        f"| `full_unseen_test` *(default)* | `unseen_jun_aug_full.csv` | {csv_sizes['unseen_jun_aug_full.csv']} KB | {full_ref['rows_processed']} | {full_ref['alert_episodes_count']} | {full_ref['min_health_score']} | F3 `+{f3['lead_time_gain_vs_static_hours']}h`, F4 `+{f4['lead_time_gain_vs_static_hours']}h` vs Static |",
        f"| `f3_air_dryer_leak` | `unseen_f3_air_dryer_leak.csv` | {csv_sizes['unseen_f3_air_dryer_leak.csv']} KB | {f3_ref['rows_processed']} | {f3_ref['alert_episodes_count']} | {f3_ref['min_health_score']} | Exact F3 parity (`{f3_ref['failure_markers'][0]['ai_alert_timestamp']}`) |",
        f"| `f4_downstream_leak` | `unseen_f4_downstream_leak.csv` | {csv_sizes['unseen_f4_downstream_leak.csv']} KB | {f4_ref['rows_processed']} | {f4_ref['alert_episodes_count']} | {f4_ref['min_health_score']} | Exact F4 parity (`{f4_ref['failure_markers'][0]['ai_alert_timestamp']}`) |",
        f"| `healthy_control_aug_14d` | `unseen_healthy_control_aug_14d.csv` | {csv_sizes['unseen_healthy_control_aug_14d.csv']} KB | {hc_ref['rows_processed']} | {hc_ref['alert_episodes_count']} | {hc_ref['min_health_score']} | `0.0 FA/wk` peak-summer control |",
    ]
    (HANDOFF_DIR / "HANDOFF_PARITY.md").write_text("\n".join(md_lines) + "\n")
    print(json.dumps(p, indent=2))


if __name__ == "__main__":
    main()