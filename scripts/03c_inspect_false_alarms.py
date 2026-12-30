#!/usr/bin/env python3
"""
Step 4C: Inspect the 63-hour Jun 22-25 event, typical overnight cold-startup alerts,
and compare against real F3 (Jun 05) and F4 (Jul 15) physical signatures.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_CSV = ROOT / "data" / "processed" / "metropt3_5min.csv"

COLS = ["TP2", "TP3", "DV_pressure", "Oil_temperature", "Motor_current", "DV_eletric", "COMP", "LPS", "Oil_level"]


def show_window(df: pd.DataFrame, title: str, start: str, end: str, freq: str) -> None:
    print(f"\n=== {title} ({start} -> {end}, {freq} means) ===")
    sub = df.loc[(df["timestamp"] >= start) & (df["timestamp"] <= end)].set_index("timestamp")
    agg = sub[COLS].resample(freq).mean().dropna(how="all")
    print(agg.to_string(float_format=lambda x: f"{x:6.2f}"))


def main() -> None:
    df = pd.read_csv(PROC_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # 1. What happened during the 63-hour Jun 22-25 alert inside Control A?
    show_window(df, "Jun 22–25 Mystery Event (Inside Control A)", "2020-06-22 10:00:00", "2020-06-25 14:00:00", "6h")

    # 2. Sample overnight cold-start false alarms (Jul 13, Aug 05, Aug 12)
    show_window(df, "Jul 13 Overnight/Refill Event (falsely matched to F4)", "2020-07-13 13:00:00", "2020-07-13 17:00:00", "15min")
    show_window(df, "Aug 05 Cold Startup (Inside Control B)", "2020-08-05 07:00:00", "2020-08-05 11:00:00", "15min")
    show_window(df, "Aug 12 Cold Startup (Inside Control B)", "2020-08-11 23:30:00", "2020-08-12 03:00:00", "15min")

    # 3. Compare Train Healthy vs Control A vs Control B vs F3 vs F4 on key 120-min rolling features
    d_idx = df.set_index("timestamp")[["TP2", "TP3", "DV_pressure", "Oil_temperature", "Motor_current", "DV_eletric"]]
    r120 = d_idx.rolling("120min", min_periods=1).mean()
    print("\n=== 120-Min Rolling Feature Ranges: Healthy Controls vs Real F3 & F4 ===")
    slices = [
        ("Control A (Jun 12–26)", "2020-06-12 00:00:00", "2020-06-26 00:00:00"),
        ("Control A excl Jun22-25", "2020-06-12 00:00:00", "2020-06-22 12:00:00"),
        ("Control B (Aug 05–19)", "2020-08-05 00:00:00", "2020-08-19 00:00:00"),
        ("F3 Leak (Jun 05 10–Jun 07)", "2020-06-05 10:00:00", "2020-06-07 14:30:00"),
        ("F4 Pre-Ramp (Jul 15 00–14:30)", "2020-07-15 00:00:00", "2020-07-15 14:30:00"),
        ("F4 Peak (Jul 15 14:30–19:00)", "2020-07-15 14:30:00", "2020-07-15 19:00:00"),
    ]
    print(f"{'Window':30s} | {'TP2 max':>7} | {'TP3 min':>7} | {'DVp max':>7} | {'Oil max':>7} | {'MC max':>6} | {'DVe max':>7}")
    for name, s, e in slices:
        sub = r120.loc[(r120.index >= s) & (r120.index <= e)]
        print(
            f"{name:30s} | {sub['TP2'].max():7.2f} | {sub['TP3'].min():7.2f} | {sub['DV_pressure'].max():7.2f} | "
            f"{sub['Oil_temperature'].max():7.1f} | {sub['Motor_current'].max():6.2f} | {sub['DV_eletric'].max():7.2f}"
        )


if __name__ == "__main__":
    main()