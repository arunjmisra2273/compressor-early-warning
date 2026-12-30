#!/usr/bin/env python3
"""
Step 3: MetroPT-3 Failure Physics Deep-Dive, LPS/DV_pressure Regime Audit,
1-min vs 5-min Resampling Comparison, and Chronological Split Audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "metropt3" / "MetroPT3(AirCompressor).csv"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

# Exact official UCI failure windows from Data Description_Metro.pdf (Page 3)
OFFICIAL_FAILURES: List[Tuple[str, str, str]] = [
    ("F1_Apr18", "2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("F2_May29", "2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("F3_Jun05", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("F4_Jul15", "2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]

ANALOG_COLS = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"
]
DIGITAL_COLS = [
    "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"
]
ALL_SENSORS = ANALOG_COLS + DIGITAL_COLS


def print_failure_profile(df_5m: pd.DataFrame) -> None:
    print("=" * 105)
    print("1. PHYSICAL PROFILE AROUND ALL 4 OFFICIAL FAILURE WINDOWS (5-min Resampled Active Bars)")
    print("=" * 105)
    cols = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current", "COMP", "DV_eletric", "LPS", "Oil_level"]

    for fid, s_str, e_str in OFFICIAL_FAILURES:
        t_s = pd.Timestamp(s_str)
        t_e = pd.Timestamp(e_str)
        windows = [
            ("Baseline (-7d to -3d)", t_s - pd.Timedelta(days=7), t_s - pd.Timedelta(days=3)),
            ("Pre -72h to -24h", t_s - pd.Timedelta(hours=72), t_s - pd.Timedelta(hours=24)),
            ("Pre -24h to -6h", t_s - pd.Timedelta(hours=24), t_s - pd.Timedelta(hours=6)),
            ("Pre -6h to 0h", t_s - pd.Timedelta(hours=6), t_s),
            ("DURING FAILURE", t_s, t_e),
            ("Post +24h to +72h", t_e + pd.Timedelta(hours=24), t_e + pd.Timedelta(hours=72)),
        ]
        print(f"\n--- {fid}: {s_str} -> {e_str} ---")
        header = f"{'Window':22s} | {'Bars':>4} | {'TP2':>5} | {'TP3':>5} | {'H1':>5} | {'DV_p':>5} | {'OilT':>5} | {'MCur':>5} | {'COMP':>5} | {'DV_e':>5} | {'LPS':>5} | {'OilL':>5}"
        print(header)
        for wname, ws, we in windows:
            sub = df_5m.loc[(df_5m.index >= ws) & (df_5m.index < we)]
            if len(sub) == 0:
                print(f"{wname:22s} |    0 | (no data)")
                continue
            m = sub[cols].mean()
            print(
                f"{wname:22s} | {len(sub):4d} | {m['TP2']:5.2f} | {m['TP3']:5.2f} | {m['H1']:5.2f} | "
                f"{m['DV_pressure']:5.2f} | {m['Oil_temperature']:5.1f} | {m['Motor_current']:5.2f} | "
                f"{m['COMP']:5.2f} | {m['DV_eletric']:5.2f} | {m['LPS']:5.3f} | {m['Oil_level']:5.2f}"
            )


def audit_lps_and_dv_pressure(df_5m: pd.DataFrame) -> None:
    print("\n" + "=" * 105)
    print("2. AUDIT OF ALL LPS > 0 EPISODES (Grouped by >6h gap) — Why did LPS fire in Mar & Aug?")
    print("=" * 105)
    lps_rows = df_5m[df_5m["LPS"] > 0.0]
    if len(lps_rows) == 0:
        print("No LPS > 0 bars found.")
        return

    ts = lps_rows.index
    ep_starts = [0]
    for i in range(1, len(ts)):
        if (ts[i] - ts[i - 1]).total_seconds() / 3600.0 > 6.0:
            ep_starts.append(i)
    ep_starts.append(len(ts))

    print(f"{'#':>2} | {'Start':19s} | {'End':19s} | {'Bars':>4} | {'MaxLPS':>6} | {'MinTP3':>6} | {'MaxOil':>6} | {'MeanDVe':>7} | {'MeanDVp':>7} | {'Near Official Failure?'}")
    for k in range(len(ep_starts) - 1):
        sub = lps_rows.iloc[ep_starts[k]:ep_starts[k + 1]]
        s_t, e_t = sub.index[0], sub.index[-1]
        near = "NO (Unlabeled)"
        for fid, fs, fe in OFFICIAL_FAILURES:
            fts, fte = pd.Timestamp(fs), pd.Timestamp(fe)
            if e_t >= fts - pd.Timedelta(hours=24) and s_t <= fte + pd.Timedelta(hours=24):
                near = f"YES ({fid})"
                break
        print(
            f"{k+1:2d} | {s_t.strftime('%Y-%m-%d %H:%M:%S')} | {e_t.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"{len(sub):4d} | {sub['LPS'].max():6.2f} | {sub['TP3'].min():6.2f} | "
            f"{sub['Oil_temperature'].max():6.1f} | {sub['DV_eletric'].mean():7.2f} | "
            f"{sub['DV_pressure'].mean():7.2f} | {near}"
        )

    print("\n" + "=" * 105)
    print("3. BI-WEEKLY DV_pressure & Oil_level REGIME SHIFT AUDIT (Why did DV_pressure drop in July?)")
    print("=" * 105)
    biw = df_5m.resample("14D").agg(
        bars=("TP3", "size"),
        dvp_med=("DV_pressure", "median"),
        dvp_p95=("DV_pressure", lambda s: np.percentile(s, 95) if len(s) else np.nan),
        dvp_max=("DV_pressure", "max"),
        oil_lvl_mean=("Oil_level", "mean"),
        oil_t_med=("Oil_temperature", "median"),
        dve_mean=("DV_eletric", "mean"),
        tp3_med=("TP3", "median"),
    )
    print(biw.to_string(float_format=lambda x: f"{x:7.3f}"))


def audit_resampling_and_splits(df_raw: pd.DataFrame) -> None:
    print("\n" + "=" * 105)
    print("4. RESAMPLING CADENCE (1-MIN vs 5-MIN) & CHRONOLOGICAL SPLIT SIZING")
    print("=" * 105)

    # Candidate chronological split:
    #   Train+Val: Feb 01 -> May 31 (contains F1 Apr 18 & F2 May 29-30)
    #   Locked Unseen Test: Jun 01 -> Sep 01 (contains F3 Jun 05-07 & F4 Jul 15 + Aug healthy)
    split_cut = pd.Timestamp("2020-06-01 00:00:00")
    hc_start = pd.Timestamp("2020-07-20 00:00:00")
    hc_end = pd.Timestamp("2020-08-03 00:00:00")

    for freq in ["1min", "5min"]:
        res = df_raw.set_index("timestamp")[ALL_SENSORS].resample(freq).mean().dropna(how="all")
        tr_val = res.loc[res.index < split_cut]
        unseen = res.loc[res.index >= split_cut]
        hc = res.loc[(res.index >= hc_start) & (res.index < hc_end)]
        # Rough CSV size estimate (~140 bytes/row for ~20 compact float columns)
        est_mb_unseen = len(unseen) * 145 / (1024 * 1024)
        est_mb_hc = len(hc) * 145 / (1024 * 1024)
        print(
            f"[{freq:>4}] Total active bars: {len(res):7,d} | Feb-May: {len(tr_val):6,d} | "
            f"Locked Unseen (Jun-Aug): {len(unseen):6,d} (~{est_mb_unseen:.1f} MB CSV) | "
            f"14d Control (Jul20-Aug03): {len(hc):5,d} (~{est_mb_hc:.2f} MB CSV)"
        )

    # Check cleanest 14-day zero-LPS windows in Jun-Aug for Locked Healthy Control
    res5 = df_raw.set_index("timestamp")[ALL_SENSORS].resample("5min").mean().dropna(how="all")
    print("\nCandidate 14-day Healthy Control Windows inside Locked Unseen (Jun-Aug):")
    candidates = [
        ("Jun 12 -> Jun 26", "2020-06-12 00:00:00", "2020-06-26 00:00:00"),
        ("Jun 20 -> Jul 04", "2020-06-20 00:00:00", "2020-07-04 00:00:00"),
        ("Jul 20 -> Aug 03", "2020-07-20 00:00:00", "2020-08-03 00:00:00"),
        ("Aug 05 -> Aug 19", "2020-08-05 00:00:00", "2020-08-19 00:00:00"),
        ("Aug 15 -> Aug 29", "2020-08-15 00:00:00", "2020-08-29 00:00:00"),
    ]
    for label, s, e in candidates:
        sub = res5.loc[(res5.index >= s) & (res5.index < e)]
        print(
            f"  {label:18s} | 5m bars={len(sub):4d} | LPS>0 bars={int((sub['LPS']>0).sum()):3d} | "
            f"MinTP3={sub['TP3'].min():5.2f} | MaxOil={sub['Oil_temperature'].max():5.1f} | "
            f"MeanDVe={sub['DV_eletric'].mean():5.3f} | MaxDVp={sub['DV_pressure'].max():5.2f}"
        )


def plot_failure_zooms(df_5m: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 9,
    })

    fig, axes = plt.subplots(4, 2, figsize=(15, 13))
    for row_i, (fid, s_str, e_str) in enumerate(OFFICIAL_FAILURES):
        t_s, t_e = pd.Timestamp(s_str), pd.Timestamp(e_str)
        sub = df_5m.loc[(df_5m.index >= t_s - pd.Timedelta(hours=72)) & (df_5m.index <= t_e + pd.Timedelta(hours=24))]

        # Left: Pressures & Oil Temp
        ax1 = axes[row_i, 0]
        ax1.axvspan(t_s, t_e, color="#fce8e6", alpha=0.8, label="Official Failure Window")
        ax1.plot(sub.index, sub["TP3"], color="#1f77b4", lw=1.2, label="TP3 (bar)")
        ax1.plot(sub.index, sub["TP2"], color="#2ca02c", lw=1.1, alpha=0.85, label="TP2 (bar)")
        ax1.plot(sub.index, sub["DV_pressure"], color="#ff7f0e", lw=1.1, label="DV_pressure (bar)")
        ax1.set_ylabel("Pressure (bar)")
        ax1.set_title(f"{fid} — Pressures & Oil Temp (-72h to +24h)", fontweight="bold")
        ax1_r = ax1.twinx()
        ax1_r.plot(sub.index, sub["Oil_temperature"], color="#d62728", lw=1.1, alpha=0.8, label="Oil Temp (°C)")
        ax1_r.set_ylabel("Oil Temp (°C)", color="#d62728")
        ax1_r.grid(False)
        if row_i == 0:
            ax1.legend(loc="upper left", ncol=2, fontsize=8)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))

        # Right: Duty Cycle & Switches (DV_eletric, COMP, LPS, Motor_current)
        ax2 = axes[row_i, 1]
        ax2.axvspan(t_s, t_e, color="#fce8e6", alpha=0.8)
        ax2.plot(sub.index, sub["DV_eletric"], color="#9467bd", lw=1.2, label="DV_eletric (Load Duty)")
        ax2.plot(sub.index, sub["LPS"], color="#d62728", lw=1.4, label="LPS (Low Press <7 bar)")
        ax2.set_ylabel("Duty Ratio (0–1)")
        ax2.set_ylim(-0.05, 1.1)
        ax2.set_title(f"{fid} — Load Duty, LPS & Motor Current", fontweight="bold")
        ax2_r = ax2.twinx()
        ax2_r.plot(sub.index, sub["Motor_current"], color="#17becf", lw=1.0, alpha=0.75, label="Motor Current (A)")
        ax2_r.set_ylabel("Motor Current (A)", color="#17becf")
        ax2_r.grid(False)
        if row_i == 0:
            ax2.legend(loc="upper left", ncol=2, fontsize=8)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))

    fig.suptitle("MetroPT-3 All 4 Official Air-Leak Failure Windows — Physical Precursor Inspection (5-Min Bars)", fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_03_all_4_failures_zoom.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved failure zoom plot to {FIG_DIR / 'eda_03_all_4_failures_zoom.png'}")


def main() -> None:
    df_raw = pd.read_csv(RAW_CSV)
    unnamed = [c for c in df_raw.columns if c.startswith("Unnamed")]
    if unnamed:
        df_raw = df_raw.drop(columns=unnamed)
    df_raw["timestamp"] = pd.to_datetime(df_raw["timestamp"])
    df_raw = df_raw.sort_values("timestamp").reset_index(drop=True)

    df_5m = df_raw.set_index("timestamp")[ALL_SENSORS].resample("5min").mean().dropna(how="all")

    print_failure_profile(df_5m)
    audit_lps_and_dv_pressure(df_5m)
    audit_resampling_and_splits(df_raw)
    plot_failure_zooms(df_5m)


if __name__ == "__main__":
    main()