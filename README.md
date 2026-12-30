# Industrial Air Compressor Early-Warning Anomaly Detection (UCI MetroPT-3 — Pack 2)

Zero-leakage, physics-first predictive maintenance benchmark and CPU-only production artifact bundle for railway Air Production Unit (APU) compressors (**UCI MetroPT-3 Dataset**, 1,516,948 raw telemetry rows, Feb–Aug 2020).

This repository covers official UCI PDF verification, raw-signal EDA, regime-shift & startup-artifact diagnostics, deterministic baseline-padded causal feature engineering, an exhaustive 4-model benchmark (**Ledoit-Wolf Mahalanobis ZCA**, **PCA Reconstruction**, **MLP Autoencoder ONNX**, and **Causal 1D-CNN Autoencoder ONNX**), threshold sensitivity analysis, and the frozen zero-PyTorch production handoff bundle (`handoff/compressor_2/`).

---

## 1. Executive Summary & Champion Selection

| Criterion | Champion: Ledoit-Wolf Mahalanobis ZCA (`model.json`) | Static SCADA Baseline (`TP3 < 8.0 bar`, 30m) | Advantage |
| :--- | :--- | :--- | :--- |
| **Locked F3 (Air-Dryer Leak, Jun 05–07)** | Main onset `2020-06-05 10:20:00` (**52.17 h** before end; precursor Ep #3 `Jun 03 10:40`) | `2020-06-06 20:05:00` (18.42 h before end) | **+33.75 h earlier** *(Static LPS missed F3)* |
| **Locked F4 (Downstream Leak, Jul 15)** | Main onset `2020-07-15 13:20:00` (**+1.17 h before start** / **5.67 h** before end) | `2020-07-15 17:10:00` (1.83 h before end) | **+3.84 h earlier** *(+4.42 h vs Static LPS)* |
| **Locked 14-Day Peak-Summer Control (`Aug 05–19`)** | **0 alerts (`0.0 FA/wk`, Min Health `69.71`)** across Thresholds `50–75` | 1 episode (cold startup) | Zero false alarms over 25-pt margin |
| **Dual-Mode Root-Cause Isolation** | **F3:** `DV_pressure` **88.2%** (`30m+120m`) · **F4:** `TP2` **60.4%** (`120m+30m`) | Global pressure threshold only | Separates dryer vs. downstream leaks |
| **Production Footprint & CPU Latency** | **`2.54 KB` pure JSON/NumPy** (`10.57 ms` core / `125.6 ms` full 22k-row CSV) | Rule only | Zero PyTorch, ONNX, or pickle |

![Champion Dashboard](reports/figures/eval_04_champion_dashboard.png)

---

## 2. Raw-Signal EDA & Physical Discoveries

Inspecting all **1,516,948 rows** (`2020-02-01 00:00:00` to `2020-09-01 03:59:50`, 15 sensors: 7 analog + 8 digital) and verifying the official UCI `Data Description_Metro.pdf` uncovered five critical realities:

1. **Actual Cadence & Train-Parked Gaps:** Raw rows arrive at a **10.0-second median cadence** (not 1 Hz), with 160 overnight depot gaps exceeding 1 hour (max `48.03 h`). Resampling onto uniform **5-minute bars** (`50,782` active bars; `22,134` bars / `2.1 MB` for the entire 92-day unseen span) converts rapid 2-minute load cycles (`P50 = 1.98 min`, `P95 = 3.47 min`) into smooth continuous duty-cycle ratios.
2. **Two Distinct Air-Leak Failure Signatures:** Official Failures #1–#3 (`Apr 18`, `May 29`, `Jun 05–07`) are **APU/air-dryer leaks** (`DV_eletric = 1.0`, `DV_pressure ~ 2.0 bar`, `Oil_temp ~ 76 C`), whereas Failure #4 (`Jul 15`) is a **downstream client leak** (`DV_pressure = -0.01 bar`, progressive load-duty ramp starting 14 hours prior, `Oil_temp` climbing to `88.6 C`).
3. **Severe Sensor Collinearity & Non-Failure Regime Shifts:** `TP3` and `Reservoirs` are virtually identical (`r = +0.99999`); `COMP`, `MPG`, `DV_eletric`, `TP2`, and `H1` correlate at `|r| = 0.94–0.98`; `Oil_level` drops from `1.00` to `0.26–0.52` in August with zero failures; and two onboard telemetry logger freezes occur (`Jun 22–25` for 60 hours and `Jul 22` for 6 hours).
4. **Overnight Cold-Start Refill Trap:** Almost all 96 unlabeled `LPS` hits last 5–15 minutes overnight right after depot parking gaps when tank pressure bleeds below 7 bar. Naive `rolling(min_periods=1)` turned 10-minute cold refills into 2-hour false alarms.
5. **Seasonal Thermal Drift:** Median `Oil_temperature` shifts from `56.6 C` in February to `65–67 C` in June–August. Training/validating through May 31 with physical scale floors eliminates summer false alarms.

![Full 7-Month Telemetry Overview](reports/figures/eda_01_full_timeline_overview.png)
![Monthly Drift Check](reports/figures/eda_02_monthly_drift_check.png)
![All 4 Official Failure Windows](reports/figures/eda_03_all_4_failures_zoom.png)

---

## 3. Physics-Aligned Feature Engineering & Zero-Leakage Protocol

Rather than feeding redundant mirror channels (`Reservoirs`, `H1`, `COMP`, `MPG`) or drifting `Oil_level`, we monitor **5 upstream compressor-stress sensors** (`TP2`, `DV_pressure`, `Oil_temperature`, `Motor_current`, `DV_eletric`) across **2 baseline-padded causal rolling windows** (`30 min` and `120 min`) = **10 active features**. Downstream `TP3` remains in all CSVs strictly for the Static SCADA baseline and UI diagnostic overlay.

### Baseline-Padded Causal Rolling Windows (Gap-Safe & Tab-B Safe)
When fewer than `W` bars exist inside `(t - W, t]` (at file start or immediately after a depot parking gap), missing slots are padded with the frozen `Train Healthy` mean `mu_0`: `(sum(x_k) + (W - n_t) * mu_0) / W`. This prevents 10-minute cold restarts from masquerading as 2-hour leaks and guarantees **100% identical scoring** between full 92-day timelines and standalone zoomed CSV uploads.

| Feature Column | Subsystem | Unit | Description |
| :--- | :--- | :---: | :--- |
| `TP2_roll30m` | Compressor Stage (APU Upstream) | `bar` | 30-minute baseline-padded causal rolling mean of TP2. Compressor outlet pressure prior to air-drying towers; rises continuously under stuck-load air leaks. |
| `DV_pressure_roll30m` | Air-Dryer / Pneumatic Conditioning | `bar` | 30-minute baseline-padded causal rolling mean of DV_pressure. Pressure drop across drying towers during discharge; stays near 0 bar during normal load and jumps to ~2 bar during APU/dryer leaks. |
| `Oil_temperature_roll30m` | Lubrication & Thermal Subsystem | `deg C` | 30-minute baseline-padded causal rolling mean of Oil_temperature. Compressor sump oil temperature; climbs above 75–88 deg C under sustained air-leak overload. |
| `Motor_current_roll30m` | Electric Drive Motor | `A` | 30-minute baseline-padded causal rolling mean of Motor_current. Single-phase motor current (~0 A off, ~4 A offloaded, ~5.5–7 A under load); tracks sustained mechanical effort. |
| `DV_eletric_roll30m` | Pneumatic Control & Load Valves | `duty ratio (0-1)` | 30-minute baseline-padded causal rolling mean of DV_eletric. Fraction of each 5-min bar with compressor outlet valve energized under load (normal ~0.08–0.18; leaks ~0.50–1.00). |
| `TP2_roll120m` | Compressor Stage (APU Upstream) | `bar` | 120-minute baseline-padded causal rolling mean of TP2. Compressor outlet pressure prior to air-drying towers; rises continuously under stuck-load air leaks. |
| `DV_pressure_roll120m` | Air-Dryer / Pneumatic Conditioning | `bar` | 120-minute baseline-padded causal rolling mean of DV_pressure. Pressure drop across drying towers during discharge; stays near 0 bar during normal load and jumps to ~2 bar during APU/dryer leaks. |
| `Oil_temperature_roll120m` | Lubrication & Thermal Subsystem | `deg C` | 120-minute baseline-padded causal rolling mean of Oil_temperature. Compressor sump oil temperature; climbs above 75–88 deg C under sustained air-leak overload. |
| `Motor_current_roll120m` | Electric Drive Motor | `A` | 120-minute baseline-padded causal rolling mean of Motor_current. Single-phase motor current (~0 A off, ~4 A offloaded, ~5.5–7 A under load); tracks sustained mechanical effort. |
| `DV_eletric_roll120m` | Pneumatic Control & Load Valves | `duty ratio (0-1)` | 120-minute baseline-padded causal rolling mean of DV_eletric. Fraction of each 5-min bar with compressor outlet valve energized under load (normal ~0.08–0.18; leaks ~0.50–1.00). |

### Strict Chronological Zero-Leakage Split
> All imputers, baseline-padded rolling means, standard scalers, Ledoit-Wolf Mahalanobis ZCA weights, causal health calibration constants (p50, scale, z_alert, k), and Static TP3 < 8.0 bar baseline stats were fitted strictly on clean healthy operating periods inside Feb 01 – May 31, 2020 (Train: Feb 01 – May 08; Val Healthy: May 09 – May 31). 100% of Jun 01 – Sep 01, 2020 (22,134 5-min bars, 92.17 days, containing official air-leak Failures #3 and #4 plus the locked 14-day peak-summer healthy control Aug 05 – Aug 19) was locked out prior to preprocessing, training, and calibration.

---

## 4. Exhaustive 4-Model Benchmark (Zero-PyTorch CPU Evaluation)

All 4 models share identical splits, identical 10-feature preprocessing, and the exact production `demo_engine` calibration pipeline (`ema_span=30m`, `persistence=30m`, `alert_threshold=65.0`, `cooldown=6h`), benchmarked strictly on CPU without PyTorch:

| Model | Artifact | CPU (22,134 rows) | Locked F3 Main Onset *(Static `Jun 06 20:05`, 18.42 h)* | Locked F4 Main Onset *(Static `Jul 15 17:10`, 1.83 h)* | F4 Monotonicity (Spearman) | Locked 14d Control (`Aug 05–19`) | Threshold Stability (`50–75` @ 0 FA/wk) |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| **Static SCADA (`TP3 < 8.0 bar`, 30m)** | Rule | < 0.1 ms | `Jun 06 20:05` (18.42 h) | `Jul 15 17:10` (1.83 h) | — | 1 ep (cold start) | — |
| **Ledoit-Wolf Mahalanobis ZCA (JSON)** *(Winner)* | **2.54 KB** | **10.57 ms** | **`Jun 05 10:20` (52.17 h / +33.75 h)** | **`Jul 15 13:20` (+1.17 h pre-start / +3.84 h)** | **0.9956** | **0.0 FA/wk (Min H 69.71)** | **Full `50–75` (0 FA/wk)** |
| **PCA Reconstruction (JSON)** | 3.18 KB | 12.33 ms | `Jun 05 10:20` (52.17 h / +33.75 h) | `Jul 15 14:30` (+0.00 h / +2.67 h) | 0.9647 | 0.0 FA/wk (Min H 68.51) | Full `50–75` *(late on F4)* |
| **MLP Autoencoder (ONNX)** | 6.12 KB | 23.13 ms | `Jun 05 10:20` (52.17 h / +33.75 h) | `Jul 15 13:10` (+1.33 h / +4.00 h) | 0.9933 | 0.0 FA/wk (Min H 63.84*) | Breaks at `75.0` (0.5 FA/wk) |
| **Causal 1D-CNN Autoencoder (ONNX)** | 8.37 KB | 208.99 ms | `Jun 05 10:30` (52.00 h / +33.58 h) | `Jul 15 14:05` (+0.42 h / +3.09 h) | 0.9784 | 0.0 FA/wk (Min H 62.5*) | Breaks at `70.0` (0.5 FA/wk) |

*\*Both ONNX neural models dipped below the `65.0` threshold during Control B (`63.84` and `62.50`), avoiding a false alarm only via persistence gating; Ledoit-Wolf Mahalanobis ZCA stayed cleanly above threshold (`69.71`) across the entire 14-day summer control.*

![4-Model Health Comparison](reports/figures/eval_01_f3_f4_health_comparison.png)
![14-Day Peak-Summer Healthy Control](reports/figures/eval_02_healthy_control_aug_14d.png)
![Root-Cause Attribution Comparison](reports/figures/eval_03_attribution_comparison.png)
![Threshold Sensitivity Sweep](reports/figures/eval_05_threshold_sensitivity.png)
![Full 92-Day Timeline & CPU Benchmark](reports/figures/eval_06_full_92d_timeline_and_benchmark.png)

---

## 5. Production Handoff Bundle (`handoff/compressor_2/`)

All 7 frozen production deliverables are verified via isolated pure-NumPy execution and documented in [`handoff/compressor_2/HANDOFF_PARITY.md`](handoff/compressor_2/HANDOFF_PARITY.md):

```text
handoff/compressor_2/
|-- model.json                            # 2.54 KB Ledoit-Wolf Mahalanobis ZCA weights (pure JSON/NumPy)
|-- preprocessing.json                    # 10 active features, baseline-padded rolling, scaler & split guarantee
|-- calibrator.json                       # Exact demo_engine p50/scale/z_alert/k/EMA/persistence + Static TP3<8.0
|-- feature_metadata.json                 # Physical units & subsystem descriptions for all 10 features
|-- reference_inference.py                # Standalone pure-NumPy scoring, attribution & static-SCADA engine
|-- parity_sheet.json                     # Machine-readable Docker assertion parity contract
|-- HANDOFF_PARITY.md                     # Human-readable parity table & manifest scenario recommendations
`-- unseen_test_samples/
    |-- unseen_jun_aug_full.csv           # 22,134 rows (2242.7 KB) - Default 92-day locked unseen split
    |-- unseen_f3_air_dryer_leak.csv      # (131.0 KB) - Focused F3 replay (exact onset parity)
    |-- unseen_f4_downstream_leak.csv     # (57.9 KB) - Focused F4 replay (exact onset parity)
    `-- unseen_healthy_control_aug_14d.csv# 3,593 rows (362.9 KB) - Locked 14-day summer control (0 FA/wk)
```

---

## 6. Reproducibility & Verification

```bash
# 1. Verify zero-PyTorch / pure-NumPy parity immediately (no 208 MB UCI download needed)
python handoff/compressor_2/reference_inference.py

# 2. Full end-to-end reproduction (after unpacking UCI MetroPT-3 into data/raw/metropt3/)
python scripts/01_eda_and_verify_pdf.py
python scripts/02_failure_physics_and_split_audit.py
python scripts/02b_regime_and_feature_audit.py
python scripts/03_train_and_benchmark.py
python scripts/04_evaluate_and_plot.py
python scripts/05_package_handoff.py
python scripts/06_generate_readme.py
```

---

## 7. Dataset Attribution & License

* **Dataset:** UCI MetroPT-3 Air Compressor Dataset (CC BY 4.0) — Veloso, Ribeiro, Pereira & Gama, INESC TEC / University of Porto ([UCI ML Repository #791](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)).
* **Code & Model Weights License:** Apache 2.0.
