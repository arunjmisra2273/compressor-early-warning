#!/usr/bin/env python3
"""
Step 2: MetroPT-3 Official UCI PDF Extraction & Raw-Signal Exploratory Data Analysis.
- Extracts verbatim text from Data Description_Metro.pdf (sensor units & official failure windows)
- Audits row count, cadence, time gaps, NaNs/Infs, analog/digital ranges, and collinearity
- Checks monthly distributions (seasonal drift audit) and compressor idle/off-state signatures
- Saves 2 initial EDA plots to reports/figures/ and summary JSON to data/processed/
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "metropt3"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

PDF_PATH = RAW_DIR / "Data Description_Metro.pdf"
CSV_PATH = RAW_DIR / "MetroPT3(AirCompressor).csv"

ANALOG_COLS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]
DIGITAL_COLS = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]
ALL_SENSORS = ANALOG_COLS + DIGITAL_COLS


def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        pages.append(f"--- PDF PAGE {i}/{len(reader.pages)} ---\n{txt.strip()}")
    return "\n\n".join(pages)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Extract & print official UCI PDF text verbatim
    print("=" * 90)
    print("1. OFFICIAL UCI PDF TEXT (Data Description_Metro.pdf)")
    print("=" * 90)
    pdf_text = extract_pdf_text(PDF_PATH)
    print(pdf_text)
    (PROC_DIR / "uci_pdf_extracted.txt").write_text(pdf_text)

    # 2. Load raw CSV
    print("\n" + "=" * 90)
    print("2. RAW CSV INTEGRITY & CADENCE AUDIT")
    print("=" * 90)
    t0 = time.perf_counter()
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols in {time.perf_counter() - t0:.2f}s")
    print("Raw columns:", list(df.columns))

    # Drop leading unnamed index column if present
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        print(f"Dropping unnamed index column(s): {unnamed}")
        df = df.drop(columns=unnamed)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    is_monotonic = bool(df["timestamp"].is_monotonic_increasing)
    n_dup_ts = int(df["timestamp"].duplicated().sum())
    if not is_monotonic:
        df = df.sort_values("timestamp").reset_index(drop=True)

    n_nan = int(df[ALL_SENSORS].isna().sum().sum())
    n_inf = int(np.isinf(df[ALL_SENSORS].to_numpy(dtype=np.float64)).sum())

    diffs_s = df["timestamp"].diff().dropna().dt.total_seconds()
    cadence_counts = diffs_s.round(1).value_counts().head(8).to_dict()
    gaps_gt_60s = diffs_s[diffs_s > 60.0]
    gaps_gt_1h = diffs_s[diffs_s > 3600.0]

    print(f"Time span: {df['timestamp'].iloc[0]} -> {df['timestamp'].iloc[-1]}")
    span_days = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / 86400.0
    print(f"Calendar span: {span_days:.2f} days | Monotonic: {is_monotonic} | Duplicate timestamps: {n_dup_ts}")
    print(f"Total NaNs: {n_nan} | Total Infs: {n_inf}")
    print(f"Cadence median: {diffs_s.median():.2f} s | Top dt(s) counts: {cadence_counts}")
    print(f"Gaps > 60s: {len(gaps_gt_60s):,} | Gaps > 1h: {len(gaps_gt_1h):,} | Max gap: {diffs_s.max()/3600.0:.2f} h")

    if len(gaps_gt_1h) > 0:
        print("\nTop 10 largest timestamp gaps (>1h):")
        for idx, sec in gaps_gt_1h.sort_values(ascending=False).head(10).items():
            t_prev = df["timestamp"].iloc[idx - 1]
            t_curr = df["timestamp"].iloc[idx]
            print(f"  row {idx-1:>7d}->{idx:<7d} | {t_prev} -> {t_curr} ({sec/3600.0:6.2f} h)")

    # 3. Analog & Digital Sensor Distributions
    print("\n" + "=" * 90)
    print("3. SENSOR DISTRIBUTIONS (7 ANALOG + 8 DIGITAL)")
    print("=" * 90)
    print(f"{'Sensor':16s} | {'Min':>8} | {'P01':>8} | {'Median':>8} | {'P95':>8} | {'P99':>8} | {'Max':>8} | {'Unique':>7}")
    sensor_stats = {}
    for col in ALL_SENSORS:
        s = df[col]
        q = np.percentile(s.to_numpy(dtype=np.float64), [0, 1, 50, 95, 99, 100])
        nunq = int(s.nunique())
        sensor_stats[col] = {
            "min": round(float(q[0]), 4),
            "p01": round(float(q[1]), 4),
            "median": round(float(q[2]), 4),
            "p95": round(float(q[3]), 4),
            "p99": round(float(q[4]), 4),
            "max": round(float(q[5]), 4),
            "mean": round(float(s.mean()), 4),
            "nunique": nunq,
        }
        print(
            f"{col:16s} | {q[0]:8.3f} | {q[1]:8.3f} | {q[2]:8.3f} | "
            f"{q[3]:8.3f} | {q[4]:8.3f} | {q[5]:8.3f} | {nunq:7d}"
        )

    print("\nDigital channel exact unique values & mean (fraction of time == 1.0):")
    for col in DIGITAL_COLS:
        vc = df[col].value_counts(normalize=True).sort_index().to_dict()
        vc_str = ", ".join(f"{k}: {v*100:.2f}%" for k, v in vc.items())
        print(f"  {col:16s} -> {vc_str}")

    # 4. High-Collinearity Check (e.g. TP3 vs Reservoirs, COMP vs DV_eletric)
    print("\n" + "=" * 90)
    print("4. HIGH-COLLINEARITY PAIRS (|r| >= 0.85)")
    print("=" * 90)
    corr = df[ALL_SENSORS].corr()
    pairs = []
    for i in range(len(ALL_SENSORS)):
        for j in range(i + 1, len(ALL_SENSORS)):
            r = float(corr.iloc[i, j])
            if abs(r) >= 0.85:
                pairs.append((ALL_SENSORS[i], ALL_SENSORS[j], r))
    for a, b, r in sorted(pairs, key=lambda x: -abs(x[2])):
        max_abs_diff = float(np.max(np.abs(df[a] - df[b])))
        print(f"  {a:16s} <-> {b:16s} : r = {r:+.5f} (max |a-b| = {max_abs_diff:.4f})")

    # 5. Operating States & Motor_current / COMP / DV_eletric Cross-Tab
    print("\n" + "=" * 90)
    print("5. COMPRESSOR OPERATING MODES (Motor_current & Valve States)")
    print("=" * 90)
    mc = df["Motor_current"]
    bins = [-1.0, 0.1, 1.0, 3.0, 4.5, 7.0, 20.0]
    labels = ["<=0.1A (Off)", "0.1-1A", "1-3A", "3-4.5A (Unloaded)", "4.5-7A (Loaded)", ">7A"]
    mc_cats = pd.cut(mc, bins=bins, labels=labels)
    mode_tbl = df.groupby(mc_cats, observed=False)[["TP2", "TP3", "H1", "Oil_temperature", "COMP", "DV_eletric", "LPS"]].agg(
        count=("TP2", "size"),
        tp2_med=("TP2", "median"),
        tp3_med=("TP3", "median"),
        oil_med=("Oil_temperature", "median"),
        comp_mean=("COMP", "mean"),
        dvel_mean=("DV_eletric", "mean"),
        lps_mean=("LPS", "mean"),
    )
    mode_tbl["pct"] = 100.0 * mode_tbl["count"] / len(df)
    print(mode_tbl[["count", "pct", "tp2_med", "tp3_med", "oil_med", "comp_mean", "dvel_mean", "lps_mean"]].to_string(float_format=lambda x: f"{x:6.3f}"))

    # 6. Monthly Drift & Activity Audit (Feb - Aug 2020)
    print("\n" + "=" * 90)
    print("6. MONTHLY SUMMARY (SEASONAL DRIFT & LPS / LOAD AUDIT)")
    print("=" * 90)
    df["month"] = df["timestamp"].dt.strftime("%Y-%m")
    monthly = df.groupby("month").agg(
        rows=("TP2", "size"),
        tp3_med=("TP3", "median"),
        tp3_p05=("TP3", lambda s: np.percentile(s, 5)),
        tp2_mean=("TP2", "mean"),
        oil_med=("Oil_temperature", "median"),
        oil_p95=("Oil_temperature", lambda s: np.percentile(s, 95)),
        mc_mean=("Motor_current", "mean"),
        comp_mean=("COMP", "mean"),
        dvel_mean=("DV_eletric", "mean"),
        lps_sum=("LPS", "sum"),
        dvp_p95=("DV_pressure", lambda s: np.percentile(s, 95)),
    )
    print(monthly.to_string(float_format=lambda x: f"{x:7.3f}"))

    # 7. Save 2 Overview EDA Figures (on 5-min resampled grid for fast rendering)
    df_5m = df.drop(columns=["month"]).set_index("timestamp").resample("5min").mean()
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    plot_specs = [
        ("TP3", "TP3 Pneumatic Panel Pressure (bar)", "#1f77b4"),
        ("TP2", "TP2 Compressor Pressure (bar)", "#2ca02c"),
        ("Oil_temperature", "Oil Temperature (deg C)", "#d62728"),
        ("Motor_current", "Motor Current (A) - 5-min Mean", "#9467bd"),
        ("LPS", "LPS Low-Pressure Switch (5-min Duty Ratio)", "#ff7f0e"),
    ]
    for ax, (col, title, color) in zip(axes, plot_specs):
        ax.plot(df_5m.index, df_5m[col], lw=0.8, color=color)
        ax.set_ylabel(col, fontweight="bold")
        ax.set_title(title, fontsize=10, loc="left")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle("MetroPT-3 Full 7-Month Raw Telemetry Overview (5-Min Resampled Means, Feb–Aug 2020)", fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_01_full_timeline_overview.png", dpi=150)
    plt.close(fig)

    # Monthly boxplot of Oil_temperature & TP3 to inspect seasonal drift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    months = sorted(df["month"].unique())
    oil_by_m = [df.loc[df["month"] == m, "Oil_temperature"].to_numpy() for m in months]
    tp3_by_m = [df.loc[df["month"] == m, "TP3"].to_numpy() for m in months]
    ax1.boxplot(oil_by_m, tick_labels=months, showfliers=False)
    ax1.set_title("Monthly Oil Temperature Distribution (Seasonal Drift Check)", fontweight="bold")
    ax1.set_ylabel("Oil Temperature (°C)")
    ax1.tick_params(axis="x", rotation=20)
    ax2.boxplot(tp3_by_m, tick_labels=months, showfliers=False)
    ax2.set_title("Monthly TP3 Pressure Distribution", fontweight="bold")
    ax2.set_ylabel("TP3 Pressure (bar)")
    ax2.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_02_monthly_drift_check.png", dpi=150)
    plt.close(fig)

    # Save audit JSON
    audit = {
        "rows": int(len(df)),
        "start": df["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "end": df["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        "span_days": round(span_days, 2),
        "median_dt_seconds": float(diffs_s.median()),
        "gaps_gt_60s": int(len(gaps_gt_60s)),
        "gaps_gt_1h": int(len(gaps_gt_1h)),
        "max_gap_hours": round(float(diffs_s.max() / 3600.0), 2),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "sensor_stats": sensor_stats,
    }
    (PROC_DIR / "eda_raw_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"\nSaved EDA figures to {FIG_DIR}/ and audit JSON to {PROC_DIR / 'eda_raw_audit.json'}")


if __name__ == "__main__":
    main()