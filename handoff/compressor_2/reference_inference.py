#!/usr/bin/env python3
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
