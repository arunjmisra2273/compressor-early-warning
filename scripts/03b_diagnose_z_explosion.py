#!/usr/bin/env python3
"""
Step 4B: Diagnose why val_healthy_max_z_smooth exploded to ~700, inspect the
2020-06-02 and 2020-07-22 events, and compare z_smooth percentiles across
Val Healthy vs F1, F2, F3, F4.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_CSV = ROOT / "data" / "processed" / "metropt3_5min.csv"
ART_DIR = ROOT / "artifacts"

BASE_SENSORS = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current", "DV_eletric", "COMP"]


def main() -> None:
    df = pd.read_csv(PROC_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    prep = json.loads((ART_DIR / "preprocessing.json").read_text())

    # 1. Print fitted scaler centers & scales
    print("=" * 95)
    print("1. FITTED SCALER CENTERS & SCALES (Train Healthy)")
    print("=" * 95)
    for f, c, s in zip(prep["active_features"], prep["scaler"]["center"], prep["scaler"]["scale"]):
        print(f"  {f:24s} | center={c:8.4f} | scale={s:8.4f}")

    # 2. Inspect worst spikes in Val Healthy (May 09 - May 31)
    print("\n" + "=" * 95)
    print("2. WORST SENSOR EXCURSIONS IN VAL HEALTHY (May 09 - May 31, excl F2)")
    print("=" * 95)
    d_idx = df.set_index("timestamp")[BASE_SENSORS]
    r30 = d_idx.rolling("30min", min_periods=1).mean()
    r180 = d_idx.rolling("180min", min_periods=1).mean()
    feat_all = pd.concat([r30.add_suffix("_roll30m"), r180.add_suffix("_roll180m")], axis=1).reset_index()

    ts = df["timestamp"]
    f2_buf = (ts >= "2020-05-28 23:30:00") & (ts <= "2020-05-31 06:00:00")
    unlogged = (feat_all["DV_eletric_roll180m"] > 0.55) | (feat_all["DV_pressure_roll30m"] > 0.40) | (feat_all["DV_eletric_roll30m"] > 0.75)
    vh_mask = (ts >= "2020-05-09 00:00:00") & (ts < "2020-06-01 00:00:00") & (~f2_buf) & (~unlogged)

    X_vh = feat_all.loc[vh_mask, prep["active_features"]].to_numpy(dtype=np.float64)
    center = np.asarray(prep["scaler"]["center"])
    scale = np.asarray(prep["scaler"]["scale"])
    Z_vh = np.clip((X_vh - center) / scale, -15.0, 15.0)
    max_abs_z = np.max(np.abs(Z_vh), axis=0)
    p995_abs_z = np.percentile(np.abs(Z_vh), 99.5, axis=0)
    print(f"{'Feature':24s} | {'Val P99.5 |Z|':>13} | {'Val Max |Z|':>11} | {'Worst Val Timestamp'}")
    vh_ts = df.loc[vh_mask, "timestamp"].reset_index(drop=True)
    for j, fname in enumerate(prep["active_features"]):
        worst_i = int(np.argmax(np.abs(Z_vh[:, j])))
        print(f"  {fname:24s} | {p995_abs_z[j]:13.2f} | {max_abs_z[j]:11.2f} | {vh_ts.iloc[worst_i]}")

    # Show raw sensor values at the top-5 highest row norms in Val Healthy
    row_norm = np.sum(Z_vh ** 2, axis=1)
    top_idx = np.argsort(row_norm)[::-1][:8]
    vh_df = df.loc[vh_mask].reset_index(drop=True)
    print("\nTop 8 highest-norm rows inside Val Healthy:")
    for idx in top_idx:
        r = vh_df.iloc[idx]
        worst_f = prep["active_features"][int(np.argmax(np.abs(Z_vh[idx])))]
        print(
            f"  {r['timestamp']} | norm2={row_norm[idx]:7.1f} | worst={worst_f:22s} | "
            f"TP2={r['TP2']:5.2f} TP3={r['TP3']:5.2f} H1={r['H1']:5.2f} DVp={r['DV_pressure']:5.2f} "
            f"Oil={r['Oil_temperature']:5.1f} MC={r['Motor_current']:4.2f} DVe={r['DV_eletric']:4.2f} LPS={r['LPS']:4.2f}"
        )

    # 3. Inspect 2020-06-02 and 2020-07-22 mystery spikes
    print("\n" + "=" * 95)
    print("3. INSPECTING 2020-06-02 AND 2020-07-22 MYSTERY EVENTS (1-Hour Resampled)")
    print("=" * 95)
    for title, s, e in [
        ("Jun 02 Event", "2020-06-02 17:00:00", "2020-06-03 00:00:00"),
        ("Jul 22 Event", "2020-07-22 05:00:00", "2020-07-22 17:00:00"),
    ]:
        print(f"\n--- {title} ---")
        sub = df.loc[(df["timestamp"] >= s) & (df["timestamp"] <= e)].set_index("timestamp")
        hr = sub[BASE_SENSORS + ["LPS", "Oil_level", "Pressure_switch"]].resample("1h").mean().dropna(how="all")
        print(hr.to_string(float_format=lambda x: f"{x:6.2f}"))

    # 4. Compare Mahalanobis z_smooth distribution across Unseen Healthy vs F3 & F4
    print("\n" + "=" * 95)
    print("4. MAHALANOBIS z_smooth DISTRIBUTION ON LOCKED UNSEEN (Before Scaling By z_alert)")
    print("=" * 95)
    df_u = df.loc[ts >= "2020-06-01 00:00:00"].reset_index(drop=True)
    d_mah = np.load(ART_DIR / "eval_outputs_mahalanobis.npz")
    z_u = d_mah["u_z"]
    ts_u = df_u["timestamp"]

    slices = [
        ("Control A (Jun 12–26)", (ts_u >= "2020-06-12") & (ts_u < "2020-06-26")),
        ("Control B (Aug 05–19)", (ts_u >= "2020-08-05") & (ts_u < "2020-08-19")),
        ("F3 Pre (-24h to 0h)", (ts_u >= "2020-06-04 10:00") & (ts_u < "2020-06-05 10:00")),
        ("F3 First 6h (Jun 05 10–16)", (ts_u >= "2020-06-05 10:00") & (ts_u < "2020-06-05 16:00")),
        ("F3 Full Window", (ts_u >= "2020-06-05 10:00") & (ts_u <= "2020-06-07 14:30")),
        ("F4 Pre (-12h to 0h)", (ts_u >= "2020-07-15 02:30") & (ts_u < "2020-07-15 14:30")),
        ("F4 Full Window", (ts_u >= "2020-07-15 14:30") & (ts_u <= "2020-07-15 19:00")),
        ("Jul 22 Mystery Window", (ts_u >= "2020-07-22 07:00") & (ts_u <= "2020-07-22 15:00")),
    ]
    print(f"{'Slice':28s} | {'P50':>7} | {'P90':>7} | {'P95':>7} | {'P99':>7} | {'Max':>7}")
    for name, m in slices:
        vals = z_u[m.to_numpy()]
        q = np.percentile(vals, [50, 90, 95, 99, 100])
        print(f"  {name:26s} | {q[0]:7.1f} | {q[1]:7.1f} | {q[2]:7.1f} | {q[3]:7.1f} | {q[4]:7.1f}")


if __name__ == "__main__":
    main()