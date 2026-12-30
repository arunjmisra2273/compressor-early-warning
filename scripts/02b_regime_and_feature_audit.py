#!/usr/bin/env python3
"""
Step 3B: Targeted MetroPT-3 Regime, Cycle-Duration, Unlabeled-Event & Static-Alarm Audit.
Also writes the clean 5-minute resampled dataset to data/processed/metropt3_5min.csv.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "metropt3" / "MetroPT3(AirCompressor).csv"
PROC_DIR = ROOT / "data" / "processed"

ANALOG_COLS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL_COLS = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
ALL_SENSORS = ANALOG_COLS + DIGITAL_COLS

OFFICIAL_FAILURES = [
    ("F1_Apr18", "2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("F2_May29", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3_Jun05", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4_Jul15", "2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]


def _apply_persistence(mask: np.ndarray, steps: int) -> np.ndarray:
    b = np.asarray(mask, dtype=np.int32)
    out = np.zeros(len(b), dtype=bool)
    if len(b) < steps:
        return out
    cs = np.concatenate(([0], np.cumsum(b)))
    out[steps - 1 :] = (cs[steps:] - cs[:-steps]) == steps
    return out


def group_episodes(ts: pd.Series, mask: np.ndarray, cooldown_h: float = 6.0):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    eps, s, e = [], int(idx[0]), int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        if (ts.iloc[cur] - ts.iloc[e]).total_seconds() / 3600.0 > cooldown_h:
            eps.append((s, e))
            s = e = cur
        else:
            e = cur
    eps.append((s, e))
    return eps


def audit_cycle_durations(df_raw: pd.DataFrame) -> None:
    print("=" * 95)
    print("1. HEALTHY COMPRESSOR LOAD-CYCLE DURATION (Feb 01 - Apr 15, excluding gaps)")
    print("=" * 95)
    h = df_raw[df_raw["timestamp"] < "2020-04-15"].copy()
    on = (h["DV_eletric"] > 0.5).to_numpy()
    dt = h["timestamp"].diff().dt.total_seconds().fillna(10.0).to_numpy()
    runs_min = []
    cur_s = 0.0
    for i in range(len(on)):
        if on[i] and dt[i] <= 30.0:
            cur_s += dt[i]
        else:
            if cur_s > 0:
                runs_min.append(cur_s / 60.0)
            cur_s = dt[i] if on[i] else 0.0
    runs = np.array(runs_min)
    q = np.percentile(runs, [50, 75, 90, 95, 99, 99.5, 100])
    print(f"Total healthy load cycles: {len(runs):,}")
    print(f"Cycle duration (min): P50={q[0]:.2f} | P75={q[1]:.2f} | P90={q[2]:.2f} | P95={q[3]:.2f} | P99={q[4]:.2f} | P99.5={q[5]:.2f} | Max={q[6]:.2f}")
    print(f"Cycles > 15 min: {int((runs > 15).sum())} | > 30 min: {int((runs > 30).sum())} | > 60 min: {int((runs > 60).sum())}")


def print_hourly_window(df_5m: pd.DataFrame, title: str, start: str, end: str, step_h: int = 2) -> None:
    print(f"\n--- {title} ({start} -> {end}, {step_h}h buckets) ---")
    sub = df_5m.loc[(df_5m.index >= start) & (df_5m.index <= end)]
    hr = sub.resample(f"{step_h}h").agg(
        bars=("TP3", "size"),
        tp2=("TP2", "mean"),
        tp3_min=("TP3", "min"),
        h1=("H1", "mean"),
        dvp=("DV_pressure", "mean"),
        oil_max=("Oil_temperature", "max"),
        mcur=("Motor_current", "mean"),
        dve=("DV_eletric", "mean"),
        lps_max=("LPS", "max"),
    ).dropna(subset=["tp2"])
    print(hr.to_string(float_format=lambda x: f"{x:6.2f}"))


def audit_suspicious_periods(df_5m: pd.DataFrame) -> None:
    print("\n" + "=" * 95)
    print("2. INSPECTING MAY DV_pressure SPIKES & UNLABELED LONG LPS EVENTS")
    print("=" * 95)

    # Sustained DV_pressure > 1.0 bar episodes across the whole 7 months (persistence = 6 bars / 30m)
    ts = df_5m.index.to_series().reset_index(drop=True)
    dvp_mask = _apply_persistence((df_5m["DV_pressure"] > 1.0).to_numpy(), 6)
    dvp_eps = group_episodes(ts, dvp_mask, cooldown_h=6.0)
    print(f"\nAll episodes with DV_pressure > 1.0 bar for >=30 min ({len(dvp_eps)} total):")
    for i, (s, e) in enumerate(dvp_eps, 1):
        sub = df_5m.iloc[s : e + 1]
        print(
            f"  #{i:2d}: {sub.index[0]} -> {sub.index[-1]} ({len(sub):3d} bars / {len(sub)*5/60:5.1f}h) | "
            f"MeanDVp={sub['DV_pressure'].mean():.2f} | MeanDVe={sub['DV_eletric'].mean():.2f} | "
            f"MaxOil={sub['Oil_temperature'].max():.1f} | MinTP3={sub['TP3'].min():.2f}"
        )

    # Sustained high load (DV_eletric > 0.85 for >= 60 min = 12 bars) across ALL 7 months!
    load_mask = _apply_persistence((df_5m["DV_eletric"] > 0.85).to_numpy(), 12)
    load_eps = group_episodes(ts, load_mask, cooldown_h=6.0)
    print(f"\nAll episodes with Continuous Load (DV_eletric > 0.85 for >=60 min) across ALL 7 months ({len(load_eps)} total):")
    for i, (s, e) in enumerate(load_eps, 1):
        sub = df_5m.iloc[s : e + 1]
        print(
            f"  #{i:2d}: {sub.index[0]} -> {sub.index[-1]} ({len(sub):3d} bars / {len(sub)*5/60:5.1f}h) | "
            f"MeanDVe={sub['DV_eletric'].mean():.2f} | MeanDVp={sub['DV_pressure'].mean():.2f} | "
            f"MaxOil={sub['Oil_temperature'].max():.1f} | MinTP3={sub['TP3'].min():.2f} | MaxLPS={sub['LPS'].max():.2f}"
        )

    # Inspect the 4 longer unlabeled LPS events in Jul-Aug
    print("\nInspecting 4 longer unlabeled LPS periods in Jul-Aug (5-min detail):")
    for label, s, e in [
        ("Jul 08", "2020-07-08 14:00:00", "2020-07-08 22:30:00"),
        ("Jul 17", "2020-07-17 00:00:00", "2020-07-17 08:30:00"),
        ("Jul 30-31", "2020-07-30 22:30:00", "2020-07-31 07:00:00"),
        ("Aug 03", "2020-08-03 08:00:00", "2020-08-03 15:30:00"),
    ]:
        sub = df_5m.loc[(df_5m.index >= s) & (df_5m.index <= e)]
        lps_bars = sub[sub["LPS"] > 0]
        print(
            f"  {label:10s} | Total bars={len(sub):3d} | LPS>0 bars={len(lps_bars):2d} | "
            f"Max consecutive LPS>0={int(np.max(np.diff(np.where(np.concatenate(([0], (sub['LPS']>0).astype(int), [0]))==0)[0]) - 1)):2d} | "
            f"MeanDVe={sub['DV_eletric'].mean():.2f} | MaxOil={sub['Oil_temperature'].max():.1f} | MinTP3={sub['TP3'].min():.2f}"
        )


def audit_static_scada_rules(df_5m: pd.DataFrame) -> None:
    print("\n" + "=" * 95)
    print("3. CANDIDATE STATIC SCADA ALARM RULES ON LOCKED UNSEEN (Jun 01 - Sep 01, persistence=30m / 6 bars)")
    print("=" * 95)
    # Healthy baseline stats strictly from Feb-May excluding F1 & F2 (+/- 24h)
    tr = df_5m.loc[df_5m.index < "2020-06-01"].copy()
    bad_tr = (
        ((tr.index >= "2020-04-17 00:00") & (tr.index <= "2020-04-20 00:00"))
        | ((tr.index >= "2020-05-28 23:30") & (tr.index <= "2020-05-31 06:00"))
    )
    tr_h = tr.loc[~bad_tr]
    oil_p99 = float(np.percentile(tr_h["Oil_temperature"], 99))
    oil_p999 = float(np.percentile(tr_h["Oil_temperature"], 99.9))
    print(f"Train Healthy (Feb-May excl F1/F2) Oil_temp: P99={oil_p99:.2f} C, P99.9={oil_p999:.2f} C, Max={tr_h['Oil_temperature'].max():.2f} C")
    print(f"Train Healthy TP3: P01={np.percentile(tr_h['TP3'], 1):.2f} bar, P05={np.percentile(tr_h['TP3'], 5):.2f} bar")

    unseen = df_5m.loc[df_5m.index >= "2020-06-01"].copy()
    ts = unseen.index.to_series().reset_index(drop=True)

    rules = [
        ("LPS > 0.5 (Low Pressure <7 bar)", (unseen["LPS"] > 0.5).to_numpy()),
        ("TP3 < 7.5 bar", (unseen["TP3"] < 7.5).to_numpy()),
        ("TP3 < 8.0 bar", (unseen["TP3"] < 8.0).to_numpy()),
        (f"Oil_temp > 78.0 C", (unseen["Oil_temperature"] > 78.0).to_numpy()),
        (f"Oil_temp > {oil_p999:.1f} C (Train P99.9)", (unseen["Oil_temperature"] > oil_p999).to_numpy()),
        ("LPS > 0.5 OR Oil_temp > 78.0 C", ((unseen["LPS"] > 0.5) | (unseen["Oil_temperature"] > 78.0)).to_numpy()),
    ]
    for name, raw_m in rules:
        m = _apply_persistence(raw_m, 6)  # 30 min
        eps = group_episodes(ts, m, cooldown_h=6.0)
        ep_strs = [f"{unseen.index[s].strftime('%b%d %H:%M')}->{unseen.index[e].strftime('%b%d %H:%M')}" for s, e in eps]
        print(f"  {name:38s} | Eps={len(eps):2d} | {ep_strs[:8]}")


def main() -> None:
    df_raw = pd.read_csv(RAW_CSV)
    unnamed = [c for c in df_raw.columns if c.startswith("Unnamed")]
    if unnamed:
        df_raw = df_raw.drop(columns=unnamed)
    df_raw["timestamp"] = pd.to_datetime(df_raw["timestamp"])
    df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)

    # Save clean 5-minute resampled CSV cache for fast loading in Steps 4-6
    df_5m = df_raw.set_index("timestamp")[ALL_SENSORS].resample("5min").mean().dropna(how="all")
    out_df = df_5m.reset_index()
    out_df["timestamp"] = out_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out_path = PROC_DIR / "metropt3_5min.csv"
    out_df.to_csv(out_path, index=False, float_format="%.5g")
    print(f"Cached 5-minute resampled dataset: {out_path} ({len(out_df):,} rows, {out_path.stat().st_size / (1024*1024):.2f} MB)\n")

    audit_cycle_durations(df_raw)
    print_hourly_window(df_5m, "F3 (Jun 05 10:00 -> Jun 07 14:30)", "2020-06-04 18:00:00", "2020-06-08 18:00:00", step_h=4)
    print_hourly_window(df_5m, "F4 (Jul 15 14:30 -> Jul 15 19:00)", "2020-07-14 12:00:00", "2020-07-16 02:00:00", step_h=2)
    audit_suspicious_periods(df_5m)
    audit_static_scada_rules(df_5m)


if __name__ == "__main__":
    main()