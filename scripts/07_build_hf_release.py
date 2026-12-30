#!/usr/bin/env python3
"""
Step 7: Assemble the Hugging Face Hub release folder (hf_release/) for Pack 2 (compressor_2):
- Frozen pure-JSON Ledoit-Wolf Mahalanobis ZCA weights (model.json)
- Preprocessing, calibrator, feature metadata, parity sheet, and reference_inference.py
- All 4 condensed unseen CSV scenarios (full 92d, F3 zoom, F4 zoom, 14d peak-summer control)
- All 9 EDA & evaluation PNG charts (in figures/)
- Comprehensive Hugging Face Model Card (README.md)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART_DIR = ROOT / "artifacts"
HANDOFF_DIR = ROOT / "handoff" / "compressor_2"
FIG_DIR = ROOT / "reports" / "figures"
HF_DIR = ROOT / "hf_release"

REPO_ID = "arunjmisra2273/uci-metropt3-compressor-early-warning-mahalanobis"
GITHUB_URL = "https://github.com/arunjmisra2273/compressor-early-warning"
F = "`" * 3  # Avoids literal triple backticks inside Python string literals


def build_usage_section() -> str:
    return (
        "\n---\n\n"
        "## 5. How to Use (Zero-PyTorch Pure NumPy)\n\n"
        "### Option A: Download from Hugging Face & Score Included Unseen Samples in 10 Seconds\n\n"
        f"{F}bash\n"
        "pip install huggingface_hub numpy pandas\n"
        f"{F}\n\n"
        f"{F}python\n"
        "from pathlib import Path\n"
        "import importlib.util\n"
        "from huggingface_hub import snapshot_download\n\n"
        "# 1. Download the lightweight frozen bundle (~5.8 MB incl. 4 sample CSVs & 9 figures)\n"
        f'local_dir = Path(snapshot_download(repo_id="{REPO_ID}"))\n\n'
        "# 2. Load the standalone pure-NumPy inference, attribution & static-SCADA engine\n"
        'spec = importlib.util.spec_from_file_location("ref_inf", local_dir / "reference_inference.py")\n'
        "ref = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(ref)\n\n"
        "# 3. Score the full 92-day locked unseen Jun-Aug 2020 CSV on CPU\n"
        'res = ref.score_csv(local_dir / "unseen_test_samples" / "unseen_jun_aug_full.csv", local_dir)\n'
        'print("Rows processed:", res["rows_processed"], "| Episodes:", res["alert_episodes_count"])\n'
        'for fm in res["failure_markers"]:\n'
        '    print(fm["failure_id"], "-> AI Alert:", fm["ai_alert_timestamp"],\n'
        '          "| Gain vs Static:", f"+{fm[\'lead_time_gain_vs_static_hours\']}h",\n'
        '          "| Top-3:", fm["onset_top3_features"])\n'
        f"{F}\n\n"
        "### Option B: Direct NumPy Forward Pass (Embed Inside FastAPI, Docker, or Edge Gateways)\n\n"
        f"{F}python\n"
        "import json\n"
        "import numpy as np\n\n"
        'prep = json.loads(open("preprocessing.json").read())\n'
        'model = json.loads(open("model.json").read())\n'
        'cal = json.loads(open("calibrator.json").read())\n\n'
        '# X_feat: float64 array of shape (N, 10) from baseline-padded 30m & 120m rolling means\n'
        '# ordered exactly by prep["active_features"] (see derive_baseline_padded_features in reference_inference.py)\n'
        'center = np.asarray(prep["scaler"]["center"], dtype=np.float64)\n'
        'scale = np.asarray(prep["scaler"]["scale"], dtype=np.float64)\n'
        'Z = np.clip((X_feat - center) / scale, -prep["scaler"]["clip_bound"], prep["scaler"]["clip_bound"]).astype(np.float32)\n\n'
        "# Exact Ledoit-Wolf Mahalanobis ZCA forward pass -> raw score & 10-feature attribution\n"
        'mu = np.asarray(model["mean"], dtype=np.float64)\n'
        'W = np.asarray(model["zca_whitening"], dtype=np.float64)\n'
        "whitened = (Z.astype(np.float64) - mu) @ W.T\n"
        "err = whitened ** 2                                   # Per-feature squared whitened residuals\n"
        "raw_score = err.sum(axis=1)                           # Exact squared Mahalanobis distance\n"
        "share_pct = 100.0 * err / (raw_score[:, None] + 1e-12)  # Sums to 100% at every timestamp\n\n"
        "# Strictly causal 0-100 Asset Health Index (exact production calibration formula)\n"
        'z_cal = (raw_score - float(cal["p50"])) / float(cal["scale"])\n'
        'alpha = 2.0 / (int(cal["ema_span_steps"]) + 1.0)\n'
        "z_smooth = np.empty_like(z_cal)\n"
        "z_smooth[0] = z_cal[0]\n"
        "for i in range(1, len(z_cal)):\n"
        "    z_smooth[i] = alpha * z_cal[i] + (1.0 - alpha) * z_smooth[i - 1]\n\n"
        'health = np.clip(100.0 * np.exp(-float(cal["k"]) * np.maximum(0.0, z_smooth)), 0.0, 100.0)\n'
        f"{F}\n"
    )


def build_model_card(
    bench: dict, main_onset: dict, parity: dict, feat_meta: list, cal: dict
) -> str:
    p = parity["default_parity_assertions"]
    f3 = p["F3_Jun05"]
    f4 = p["F4_Jul15"]
    st = cal["static_alarm_baseline"]
    kb = parity["artifact_size_kb"]
    scens = {s["id"]: s for s in parity["recommended_manifest_scenarios"]}
    all_sp = parity["all_scenario_parity"]

    m_mah = bench["models"]["mahalanobis"]
    m_pca = bench["models"]["pca"]
    m_mlp = bench["models"]["mlp_ae"]
    m_cnn = bench["models"]["cnn1d_ae"]

    mo_mah = main_onset["mahalanobis"]
    mo_pca = main_onset["pca"]
    mo_mlp = main_onset["mlp_ae"]
    mo_cnn = main_onset["cnn1d_ae"]

    feat_rows = "\n".join(
        f"| `{m['column']}` | {m['subsystem']} | `{m['unit']}` | {m['description']} |"
        for m in feat_meta
    )

    part_top = f"""---
license: apache-2.0
tags:
  - predictive-maintenance
  - anomaly-detection
  - time-series
  - tabular
  - air-compressor
  - metropt-3
  - mahalanobis
  - industrial-ai
  - explainable-ai
  - numpy
  - zero-pytorch
---

# Industrial Air Compressor Early-Warning Model (Ledoit-Wolf Mahalanobis ZCA — UCI MetroPT-3)

A lightweight (**{kb} KB**), deterministic, zero-PyTorch early-warning anomaly detection and root-cause attribution model for railway Air Production Unit (APU) compressors, trained and verified under strict zero-leakage chronological splits on the **UCI MetroPT-3 Air Compressor Dataset** (`1,516,948` raw telemetry rows, Feb–Aug 2020).

* **Model Artifact:** Pure JSON/NumPy mathematical parameters (`model.json`) — **zero PyTorch, zero TensorFlow, zero ONNX, and zero scikit-learn pickle dependencies** at inference time.
* **CPU Speed:** `{m_mah['cpu_score_unseen_ms']} ms` core scoring (`{p['end_to_end_csv_ms']} ms` full end-to-end CSV read + imputation + causal rolling + scaling + health index + attribution) for **22,134 5-minute bars (92.17 days)** on CPU.
* **Locked Unseen Performance (Jun–Aug 2020 — 0 rows seen prior to evaluation):**
  * **Failure #3 (APU / Air-Dryer Leak, Jun 05–07):** Main onset `{f3['ai_alert_timestamp']}` (**{f3['ai_lead_before_end_hours']} h** before end) — **+{f3['lead_time_gain_vs_static_hours']} hours earlier** than Static SCADA `TP3 < 8.0 bar` (`{f3['static_alarm_timestamp']}`; factory `LPS` switch missed F3 completely), plus precursor Episode #3 on `Jun 03 10:40`.
  * **Failure #4 (Downstream Client Leak, Jul 15):** Main onset `{f4['ai_alert_timestamp']}` (**+{f4['ai_lead_before_start_hours']} h before failure even starts** / **{f4['ai_lead_before_end_hours']} h** before end) — **+{f4['lead_time_gain_vs_static_hours']} hours earlier** than Static SCADA `TP3 < 8.0 bar` (`{f4['static_alarm_timestamp']}`) and **+4.42 hours earlier** than factory `LPS` (`Jul 15 17:45`), with **Spearman ρ = {m_mah['unseen_full']['F4_ramp_monotonicity_spearman']}** progressive degradation monotonicity.
  * **Locked 14-Day Peak-Summer Healthy Control (`Aug 05–19`, 3,593 bars):** **0 alerts (`0.0 FA/wk`, Min Health `{p['healthy_control_14d_min_health']}`)** — holding **0.0 FA/wk across the entire `50–75` threshold sweep** (where both neural ONNX models break).
  * **Dual-Mode Root-Cause Localization:** Separates Failure #3 (`DV_pressure` **88.2%**) from Failure #4 (`TP2` **60.4%** + `DV_eletric_roll120m` **22.1%**) automatically via closed-form ZCA whitening residuals.
* **Full Training, EDA & Reproducibility Repository:** [{GITHUB_URL}]({GITHUB_URL})

![Champion Dashboard](figures/eval_04_champion_dashboard.png)

---

## 1. What We Built and Why

### The Industrial Problem
On railway and factory pneumatic compressors, conventional SCADA monitoring relies on downstream pressure thresholds (such as `TP3 < 8.0 bar` or a `< 7 bar` low-pressure switch `LPS`). During a developing air leak, the compressor silently masks downstream pressure loss by running harder and hotter — locking at 50%–100% duty cycle for hours while reservoir pressure still looks acceptable. By the time `TP3` or `LPS` finally collapses, maintenance crews are forced into emergency unscheduled service interruptions. Meanwhile, naive anomaly detectors applied to raw MetroPT-3 telemetry get drowned in false alarms from overnight depot cold-start tank refills, August oil-level sensor shifts, and collinear duplicate channels.

### Raw-Signal EDA Discoveries & Engineering Decisions
Auditing all **1,516,948 raw rows** (`2020-02-01` to `2020-09-01`, 15 sensors: 7 analog + 8 digital) against the official UCI `Data Description_Metro.pdf` drove five deliberate design choices:

1. **Uniform 5-Minute Resampling (`10 s` raw -> `5 min` bars):** Although summary docs cite 1 Hz, the delivered CSV logs at a **10.0-second median cadence** with 160 train-parked gaps > 1 hour (max `48.03 h`). Healthy compressor load cycles last `P50 = 1.98 min` (`P95 = 3.47 min`). Resampling to **5-minute bars** (`50,782` active bars; `22,134` bars / `2.0 MB` for the full 92-day unseen test span) turns binary valve switches (`DV_eletric`) into smooth continuous duty-cycle ratios (`[0.0, 1.0]`) while keeping CSV uploads compact and sub-200ms on CPU.
2. **Physics-Selected Upstream Feature Space (5 Orthogonal Sensors, Zero Redundancy):**
   * Raw EDA revealed extreme collinearity (`TP3 <-> Reservoirs` at `r = +0.99999`; `COMP`, `MPG`, `DV_eletric`, `TP2`, `H1` at `|r| = 0.94–0.98`) and a non-failure August regime shift where `Oil_level` drops from `1.00` to `0.26–0.52`.
   * We monitor **5 upstream compressor-stress sensors** (`TP2`, `DV_pressure`, `Oil_temperature`, `Motor_current`, `DV_eletric`) that react *before* downstream reservoir pressure collapses — keeping downstream `TP3` strictly in the CSV for the Static SCADA baseline and UI diagnostic overlay.
3. **Baseline-Padded Causal Rolling Windows (`30 min` & `120 min` -> 10 Active Features):**
   * Standard `rolling(min_periods=1)` turned routine 10-minute overnight cold-start tank refills right after depot parking gaps into 2-hour false alarms.
   * Padding missing trailing slots inside `(t - W, t]` with the frozen `Train Healthy` mean `mu_0` — `(sum(x_k) + (W - n_t) * mu_0) / W` — eliminates post-gap startup artifacts, rejects normal 2-minute load cycles, stays strictly causal (zero look-ahead), and guarantees **100% identical scoring** between a full 92-day CSV and standalone zoomed failure slices.
4. **Standard-Deviation Scaling with Physical Floors + Symmetric ZCA Whitening:**
   * Because the train spends ~55% of time parked/offloaded, naive IQR scaling collapsed on `DV_eletric` and `DV_pressure`. Standard scaling with domain physical floors (`TP2: 1.0 bar`, `DV_pressure: 0.15 bar`, `Oil_temperature: 5.0 C`, `Motor_current: 1.0 A`, `DV_eletric: 0.12`) stabilized seasonal thermal drift from February (`56.6 C` median) to July–August (`65–67 C` median).
   * Ledoit-Wolf shrinkage covariance (`shrinkage = 0.00035`, eigenvalue floor `0.05`) with symmetric ZCA whitening `W = Sigma^(-1/2)` produces closed-form squared residuals `e = (W (x - mu))^2` that sum exactly to squared Mahalanobis distance `D^2` — giving instant **Top-3 driving features (`share_pct` summing to 100%)** at every timestamp without KernelSHAP.
5. **Strictly Causal 0–100 Asset Health Index & Alert-Fatigue Controls:**
   * `z = (raw_score - {cal['p50']}) / {cal['scale']}` -> 30-min causal EMA (`span = {cal['ema_span_steps']}`) -> `health = clip(100 * exp(-{cal['k']} * max(0, z_smooth)), 0, 100)` (`z_alert = {cal['z_alert']}` hits `alert_threshold = {cal['alert_threshold']}`), gated by **{cal['persistence_steps']} consecutive breached bars ({cal['persistence_minutes']} min)** and grouped using a **{cal['cooldown_hours']}-hour cooldown**.

![Full 7-Month Telemetry Overview](figures/eda_01_full_timeline_overview.png)
![Monthly Drift Check](figures/eda_02_monthly_drift_check.png)
![All 4 Official Failure Windows](figures/eda_03_all_4_failures_zoom.png)

---

## 2. Strict Zero-Leakage Split & Exhaustive 4-Model Benchmark

> **Zero-Leakage Split Guarantee:** {parity['split_guarantee']}

We benchmarked **4 unsupervised architectures** (2 pure-JSON statistical models + 2 CPU ONNX neural autoencoders, including a 12-step / 60-minute causal 1D-CNN) on identical splits, identical 10-feature preprocessing, and identical causal calibration — all scored strictly on CPU without PyTorch:

| Model | Artifact Size | CPU Time (22,134 rows) | Locked F3 Main Onset *(Static `Jun 06 20:05`, 18.42 h)* | Locked F4 Main Onset *(Static `Jul 15 17:10`, 1.83 h)* | F4 Ramp Monotonicity (Spearman ρ) | Locked 14d Control (`Aug 05–19`) | Threshold Stability (`50–75` @ 0 FA/wk) |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: |
| **Static SCADA (`TP3 < {st['static_tp3_threshold_bar']} bar`, {st['persistence_minutes']}m)** | Rule | < 0.1 ms | `Jun 06 20:05` (18.42 h) | `Jul 15 17:10` (1.83 h) | — | 1 ep (cold start) | — |
| **Ledoit-Wolf Mahalanobis ZCA (JSON)** *(Winner)* | **{kb} KB** | **{m_mah['cpu_score_unseen_ms']} ms** | **`{mo_mah['F3_main_alert'][5:16]}` ({mo_mah['F3_lead_before_end_h']} h / +{mo_mah['F3_gain_vs_static_h']} h)** | **`{mo_mah['F4_main_alert'][5:16]}` (+{mo_mah['F4_lead_before_start_h']} h pre-start / +{mo_mah['F4_gain_vs_static_h']} h)** | **{m_mah['unseen_full']['F4_ramp_monotonicity_spearman']}** | **0.0 FA/wk (Min H `{m_mah['hc_b_aug05_aug19']['min_health']}`)** | **Full `50–75` (0 FA/wk)** |
| **PCA Reconstruction (JSON)** | {m_pca['artifact_kb']} KB | {m_pca['cpu_score_unseen_ms']} ms | `{mo_pca['F3_main_alert'][5:16]}` ({mo_pca['F3_lead_before_end_h']} h / +{mo_pca['F3_gain_vs_static_h']} h) | `{mo_pca['F4_main_alert'][5:16]}` (+{mo_pca['F4_lead_before_start_h']} h / +{mo_pca['F4_gain_vs_static_h']} h) | {m_pca['unseen_full']['F4_ramp_monotonicity_spearman']} | 0.0 FA/wk (Min H `{m_pca['hc_b_aug05_aug19']['min_health']}`) | Full `50–75` *(late on F4)* |
| **MLP Autoencoder (ONNX)** | {m_mlp['artifact_kb']} KB | {m_mlp['cpu_score_unseen_ms']} ms | `{mo_mlp['F3_main_alert'][5:16]}` ({mo_mlp['F3_lead_before_end_h']} h / +{mo_mlp['F3_gain_vs_static_h']} h) | `{mo_mlp['F4_main_alert'][5:16]}` (+{mo_mlp['F4_lead_before_start_h']} h / +{mo_mlp['F4_gain_vs_static_h']} h) | {m_mlp['unseen_full']['F4_ramp_monotonicity_spearman']} | 0.0 FA/wk (Min H `{m_mlp['hc_b_aug05_aug19']['min_health']}`*) | Breaks at `75.0` (0.5 FA/wk) |
| **Causal 1D-CNN Autoencoder (ONNX)** | {m_cnn['artifact_kb']} KB | {m_cnn['cpu_score_unseen_ms']} ms | `{mo_cnn['F3_main_alert'][5:16]}` ({mo_cnn['F3_lead_before_end_h']} h / +{mo_cnn['F3_gain_vs_static_h']} h) | `{mo_cnn['F4_main_alert'][5:16]}` (+{mo_cnn['F4_lead_before_start_h']} h / +{mo_cnn['F4_gain_vs_static_h']} h) | {m_cnn['unseen_full']['F4_ramp_monotonicity_spearman']} | 0.0 FA/wk (Min H `{m_cnn['hc_b_aug05_aug19']['min_health']}`*) | Breaks at `70.0` (0.5 FA/wk) |

### Why Ledoit-Wolf Mahalanobis ZCA Beat the Alternatives
* **Only Model Holding a Full `50–75` Zero-FA Plateau with Pre-Start F4 Warning:** Both ONNX neural autoencoders dipped below `65.0` during peak-summer Control B (`Min H = 63.84` and `62.50`), breaking Control B at thresholds `75.0` (`MLP-AE`) and `70.0` (`1D-CNN-AE`). PCA stayed quiet on Control B but lagged F4 by 70 minutes (`14:30` vs. `13:20`). Mahalanobis stayed cleanly above threshold (`Min H = 69.71`) across the entire 25-point sensitivity sweep while alerting **70 minutes before F4 officially started** and **33.75 hours earlier than Static SCADA on F3**.
* **Highest Degradation Monotonicity & Cleanest Physics Separation:** Achieved **Spearman ρ = 0.9956** across F4's progressive ramp, automatically attributing F3 to air-dryer pressure drop (`DV_pressure`: **88.2%**) and F4 to sustained compressor load (`TP2`: **60.4%** + `DV_eletric_roll120m`: **22.1%**).
* **Transparent 92-Day Episode Accounting (`13` Total Episodes):** Across the entire 3-month unseen span, the `13` episodes comprise: F3 main failure (`Jun 05–07`) + pre-F3 precursors (`Jun 01–03`) + post-repair validation (`Jun 08`), F4 main failure (`Jul 15`) + precursor (`Jul 14`), 4 unlabeled multi-hour low-pressure stress events (`Jul 08`, `Jul 17`, `Jul 31`, `Aug 03`), and 2 onboard telemetry logger flatline freezes (`Jun 22–25` for 60 h and `Jul 22` for 6 h) — proving the model flags both genuine pneumatic stress and stuck-sensor data-quality faults.
* **20x Faster Than 1D-CNN ONNX:** Scores 92 days of telemetry in `10.57 ms` core (`125.6 ms` end-to-end CSV) with zero neural runtime dependencies.

![4-Model Health Comparison](figures/eval_01_f3_f4_health_comparison.png)
![14-Day Peak-Summer Healthy Control](figures/eval_02_healthy_control_aug_14d.png)
![Root-Cause Attribution Comparison](figures/eval_03_attribution_comparison.png)
![Threshold Sensitivity Sweep](figures/eval_05_threshold_sensitivity.png)
![Full 92-Day Timeline & CPU Benchmark](figures/eval_06_full_92d_timeline_and_benchmark.png)

---

## 3. Where This Model Should (and Should NOT) Be Used

### Appropriate Use Cases
1. **Industrial Predictive Maintenance Benchmarks & Live Engineering Showrooms:** Deterministic, sub-150 ms CPU early-warning replays demonstrating how multivariate upstream compressor monitoring beats static downstream pressure alarms across two distinct air-leak failure modes.
2. **Air-Gapped OT / Edge Reference Architecture:** Blueprint for deploying sub-5 KB pure-JSON statistical anomaly models inside Dockerized FastAPI containers, plant historians, or ruggedized industrial IPCs with zero PyTorch, ONNX, or GPU overhead.
3. **Methodology Template for Plant Air-Compressor Feasibility Audits:** The exact 5-minute resampling + baseline-padded causal rolling + Ledoit-Wolf Mahalanobis + causal EMA workflow transfers directly to screw, reciprocating, and railway APU compressors once re-fitted to the target asset's own healthy history.

### Out-of-Scope / Where NOT to Deploy Directly Without Re-Calibration
* **Do NOT deploy these frozen UCI MetroPT-3 weights blindly onto a live factory or fleet compressor.** Different compressors have different cut-in/cut-out pressure bands, ambient thermal climates, duty cycles, motor ratings, and dryer designs.
* **Required Path for Plant Production:** Export 30–90 days of anonymized historical SCADA/historian telemetry from the specific target compressor (including a verified healthy operating baseline), align sensor mappings, and re-fit `preprocessing.json`, `model.json`, and `calibrator.json` strictly on that asset's healthy window before live alerting.
* **Advisory Only (Not a Safety Interlock):** Outputs an explainable `0–100` Asset Health Index and root-cause sensor shares for human-in-the-loop reliability engineers. Never use as a replacement for mechanical relief valves, hardware pressure switches (`LPS`), or safety PLC trip interlocks.

---

## 4. Input CSV Contract & Derived Active Features (10 Features)

Input CSVs use uniform **5-minute bars** containing `timestamp` (`YYYY-MM-DD HH:MM:SS`) plus the standard UCI MetroPT-3 sensor columns (`TP2`, `TP3`, `DV_pressure`, `Oil_temperature`, `Motor_current`, `DV_eletric`, etc.). `reference_inference.py` deterministically derives the 10 active features below:

| Active Feature Column | Subsystem | Unit | Description |
| :--- | :--- | :---: | :--- |
{feat_rows}
"""

    part_bottom = f"""
---

## 6. Verified Parity Contract & Included Sample CSVs

Running `python reference_inference.py` inside the downloaded directory verifies 100% pure-NumPy parity across all four included scenarios (and confirms exact Tab-A full-file vs. Tab-B zoomed-upload parity):

| Included Sample CSV | Size | Rows | Description | Verified Result |
| :--- | :---: | :---: | :--- | :--- |
| `unseen_jun_aug_full.csv` | {scens['full_unseen_test']['size_kb']} KB | {all_sp['unseen_jun_aug_full.csv']['rows_processed']:,} | Full 92-day locked unseen split (Jun–Aug 2020) | F3 `+{f3['lead_time_gain_vs_static_hours']} h`, F4 `+{f4['lead_time_gain_vs_static_hours']} h` vs Static ({all_sp['unseen_jun_aug_full.csv']['alert_episodes_count']} eps) |
| `unseen_f3_air_dryer_leak.csv` | {scens['f3_air_dryer_leak']['size_kb']} KB | {all_sp['unseen_f3_air_dryer_leak.csv']['rows_processed']:,} | Focused F3 Air-Dryer Leak replay (Jun 03–08) | Exact F3 onset `{all_sp['unseen_f3_air_dryer_leak.csv']['failure_markers'][0]['ai_alert_timestamp']}` |
| `unseen_f4_downstream_leak.csv` | {scens['f4_downstream_leak']['size_kb']} KB | {all_sp['unseen_f4_downstream_leak.csv']['rows_processed']:,} | Focused F4 Downstream Leak replay (Jul 13–16) | Exact F4 onset `{all_sp['unseen_f4_downstream_leak.csv']['failure_markers'][0]['ai_alert_timestamp']}` (+1.17 h pre-start) |
| `unseen_healthy_control_aug_14d.csv` | {scens['healthy_control_aug_14d']['size_kb']} KB | {all_sp['unseen_healthy_control_aug_14d.csv']['rows_processed']:,} | Locked 14-day peak-summer control (Aug 05–19) | **0 alerts (`0.0 FA/wk`)**, min health `{p['healthy_control_14d_min_health']}` |

---

## 7. Data Attribution & License

* **Dataset:** UCI MetroPT-3 Air Compressor Dataset (CC BY 4.0) — Veloso, B., Ribeiro, R. P., Pereira, P. M., & Gama, J., INESC TEC / University of Porto ([UCI ML Repository #791](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)).
* **Model Weights & Code License:** Apache 2.0.
* **Author:** Arun Misra ([GitHub]({GITHUB_URL}) | [Hugging Face](https://huggingface.co/arunjmisra2273)).
"""

    return part_top + build_usage_section() + part_bottom


def main() -> None:
    if HF_DIR.exists():
        shutil.rmtree(HF_DIR)
    HF_DIR.mkdir(parents=True)
    (HF_DIR / "figures").mkdir()

    bench = json.loads((ART_DIR / "benchmark_summary.json").read_text())
    main_onset = json.loads((ART_DIR / "main_onset_summary.json").read_text())
    parity = json.loads((HANDOFF_DIR / "parity_sheet.json").read_text())
    feat_meta = json.loads((HANDOFF_DIR / "feature_metadata.json").read_text())
    cal = json.loads((HANDOFF_DIR / "calibrator.json").read_text())

    for fname in [
        "model.json",
        "preprocessing.json",
        "calibrator.json",
        "feature_metadata.json",
        "parity_sheet.json",
        "reference_inference.py",
    ]:
        shutil.copy2(HANDOFF_DIR / fname, HF_DIR / fname)
    shutil.copytree(HANDOFF_DIR / "unseen_test_samples", HF_DIR / "unseen_test_samples")

    for fig in sorted(FIG_DIR.glob("*.png")):
        shutil.copy2(fig, HF_DIR / "figures" / fig.name)

    card = build_model_card(bench, main_onset, parity, feat_meta, cal)
    (HF_DIR / "README.md").write_text(card)

    files = [p for p in sorted(HF_DIR.rglob("*")) if p.is_file()]
    print(f"Staged {len(files)} files in {HF_DIR}/ (README.md = {len(card) / 1024:.1f} KB)")
    for p in files:
        print(f"  {p.relative_to(HF_DIR)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()