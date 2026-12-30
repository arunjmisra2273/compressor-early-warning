# Pack 2 (`compressor_2`) Production Handoff & Parity Sheet

**Winner:** Ledoit-Wolf Regularized Mahalanobis Distance (ZCA Whitening)
**Artifact:** `handoff/compressor_2/model.json` (`2.54 KB`, pure JSON/NumPy — zero PyTorch, zero ONNX, zero scikit-learn)
**Input/Output:** `(batch, 10)` `float32` -> `raw_score (batch,)` + `feature_attribution (batch, 10)`
**End-to-End CPU Latency (Full 22,134-Row CSV):** `125.6 ms` (model core: `10.57 ms`)

## Zero-Leakage Split Guarantee
> All imputers, baseline-padded rolling means, standard scalers, Ledoit-Wolf Mahalanobis ZCA weights, causal health calibration constants (p50, scale, z_alert, k), and Static TP3 < 8.0 bar baseline stats were fitted strictly on clean healthy operating periods inside Feb 01 – May 31, 2020 (Train: Feb 01 – May 08; Val Healthy: May 09 – May 31). 100% of Jun 01 – Sep 01, 2020 (22,134 5-min bars, 92.17 days, containing official air-leak Failures #3 and #4 plus the locked 14-day peak-summer healthy control Aug 05 – Aug 19) was locked out prior to preprocessing, training, and calibration.

## Exact Docker Parity Assertions (`unseen_jun_aug_full.csv` at Default Settings)
*(Default: `alert_threshold=65.0`, `ema_span_steps=6` / 30 min, `persistence_steps=6` / 30 min, `cooldown_hours=6.0`, Static Baseline: `TP3 < 8.0 bar` for 30 min)*

| Assertion Field | Exact Expected Value |
| :--- | :--- |
| `rows_processed` | `22134` |
| `time_span_start` -> `time_span_end` | `2020-06-01 00:30:00` -> `2020-09-01 03:55:00` |
| `min_health_score` / `median_health_score` | `0.0` / `98.61` |
| `alert_episodes_count` | `13` |
| `total_alert_steps` / `total_alert_minutes` | `1714` steps / `8570` min |
| Locked 14-Day Healthy Control (`Aug 05–19`) | `0.0 FA/wk` (`0` alerts, min health `69.71`) |
| **F3 (`Jun 05 10:00 -> Jun 07 14:30`)** AI Main Onset | `2020-06-05 10:20:00` (`52.17 h` before end; `+33.75 h` vs Static `2020-06-06 20:05:00`) |
| **F3** Onset Top-3 Drivers | `DV_pressure_roll30m` (78.44%), `DV_pressure_roll120m` (9.78%), `DV_eletric_roll30m` (6.32%) |
| **F4 (`Jul 15 14:30 -> Jul 15 19:00`)** AI Main Onset | `2020-07-15 13:20:00` (`+1.17 h` before start / `5.67 h` before end; `+3.84 h` vs Static `2020-07-15 17:10:00`) |
| **F4** Onset Top-3 Drivers | `TP2_roll120m` (32.38%), `TP2_roll30m` (27.98%), `DV_eletric_roll120m` (22.14%) |

## Recommended `manifest.json` Scenarios (All Verified for Tab-A & Tab-B Parity)
| Scenario ID | CSV File | Size | Rows | Episodes | Min Health | Key Verified Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `full_unseen_test` *(default)* | `unseen_jun_aug_full.csv` | 2242.7 KB | 22134 | 13 | 0.0 | F3 `+33.75h`, F4 `+3.84h` vs Static |
| `f3_air_dryer_leak` | `unseen_f3_air_dryer_leak.csv` | 131.0 KB | 1317 | 3 | 0.0 | Exact F3 parity (`2020-06-05 10:20:00`) |
| `f4_downstream_leak` | `unseen_f4_downstream_leak.csv` | 57.9 KB | 552 | 2 | 2.16 | Exact F4 parity (`2020-07-15 13:20:00`) |
| `healthy_control_aug_14d` | `unseen_healthy_control_aug_14d.csv` | 362.9 KB | 3593 | 0 | 69.71 | `0.0 FA/wk` peak-summer control |
