#!/usr/bin/env python3
"""
Step 4 - Take 3(Final Clean Run): Train, Calibrate, Export (Zero-PyTorch JSON/ONNX), and
Exhaustively Benchmark 4 Candidate Unsupervised Anomaly Detection Models on UCI MetroPT-3:
  1. PCA Reconstruction Error (pure JSON/NumPy)
  2. Ledoit-Wolf Regularized Mahalanobis Distance — ZCA Whitening (pure JSON/NumPy)
  3. MLP Autoencoder (ONNX export, single-snapshot)
  4. Lightweight Causal 1D-CNN Autoencoder (ONNX export, 12-step / 60-min trailing window)

Physics & Signal Engineering (Zero Leakage into Jun-Aug):
- 5 upstream compressor-stress sensors (TP2, DV_pressure, Oil_temperature, Motor_current,
  DV_eletric) x 2 baseline-padded causal rolling windows (30m & 120m) = 10 active features.
- Baseline-padded causal rolling eliminates post-gap cold-startup min_periods=1 artifacts
  and keeps Tab-A full-file scoring 100% identical to Tab-B standalone slice uploads.
- Downstream TP3 stays in exported CSVs for Static SCADA (TP3 < 8.0 bar, 30m) & UI overlay.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
PROC_CSV = ROOT / "data" / "processed" / "metropt3_5min.csv"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

# 5 upstream compressor-stress sensors -> 10 deterministic causal rolling features (30m + 120m)
BASE_SENSORS = [
    "TP2",
    "DV_pressure",
    "Oil_temperature",
    "Motor_current",
    "DV_eletric",
]
PHYSICAL_SCALE_FLOORS = {
    "TP2": 1.0,             # bar
    "DV_pressure": 0.15,    # bar
    "Oil_temperature": 5.0, # deg C
    "Motor_current": 1.0,   # A
    "DV_eletric": 0.12,     # duty ratio [0, 1]
}
ROLL_WINDOWS_MIN = [30, 120]
ACTIVE_FEATURES = [
    f"{col}_roll{w}m" for w in ROLL_WINDOWS_MIN for col in BASE_SENSORS
]
NUM_FEATURES = len(ACTIVE_FEATURES)

DROPPED_COLUMNS = [
    "timestamp", "machine_status",
    "TP3", "Reservoirs", "H1", "COMP", "MPG", "Oil_level", "Towers", "Pressure_switch", "Caudal_impulses", "LPS",
]

# Exact demo_engine calibration & alerting parameters (5-min cadence)
SAMPLING_INTERVAL_MIN = 5
EMA_SPAN_STEPS = 6         # 30 min causal EMA
PERSISTENCE_STEPS = 6      # 30 min consecutive breach
COOLDOWN_HOURS = 6.0
ALERT_THRESHOLD = 65.0
CLIP_BOUND = 12.0
CNN_WINDOW_LEN = 12        # 60 min causal trailing window
Z_ALERT_MARGIN = 1.25      # 25% headroom above clean Val Healthy P99.8 z_smooth

OFFICIAL_FAILURES = {
    "F1_Apr18": ("2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    "F2_May29": ("2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    "F3_Jun05": ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    "F4_Jul15": ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
}

# Chronological boundaries (ZERO leakage into Jun-Aug)
TRAIN_END = pd.Timestamp("2020-05-09 00:00:00")
UNSEEN_START = pd.Timestamp("2020-06-01 00:00:00")
HC_A_START, HC_A_END = pd.Timestamp("2020-06-12 00:00:00"), pd.Timestamp("2020-06-26 00:00:00")
HC_B_START, HC_B_END = pd.Timestamp("2020-08-05 00:00:00"), pd.Timestamp("2020-08-19 00:00:00")


# ---------------------------------------------------------------------------
# Exact demo_engine Calibration & Episode Logic
# ---------------------------------------------------------------------------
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
    timestamps: pd.Series, alert_mask: np.ndarray, cooldown_hours: float = COOLDOWN_HOURS
) -> List[Dict]:
    idx = np.flatnonzero(alert_mask)
    if len(idx) == 0:
        return []
    episodes = []
    start_i = end_i = int(idx[0])
    for cur in idx[1:]:
        cur = int(cur)
        gap_h = (timestamps.iloc[cur] - timestamps.iloc[end_i]).total_seconds() / 3600.0
        if gap_h > cooldown_hours:
            episodes.append({
                "start_idx": start_i,
                "end_idx": end_i,
                "start_ts": timestamps.iloc[start_i].strftime("%Y-%m-%d %H:%M:%S"),
                "end_ts": timestamps.iloc[end_i].strftime("%Y-%m-%d %H:%M:%S"),
                "alert_steps": int(np.sum(alert_mask[start_i : end_i + 1])),
            })
            start_i = end_i = cur
        else:
            end_i = cur
    episodes.append({
        "start_idx": start_i,
        "end_idx": end_i,
        "start_ts": timestamps.iloc[start_i].strftime("%Y-%m-%d %H:%M:%S"),
        "end_ts": timestamps.iloc[end_i].strftime("%Y-%m-%d %H:%M:%S"),
        "alert_steps": int(np.sum(alert_mask[start_i : end_i + 1])),
    })
    return episodes


def apply_calibration(raw_score: np.ndarray, cal: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = (raw_score.astype(np.float64) - float(cal["p50"])) / float(cal["scale"])
    z_smooth = _causal_ema(z, span=int(cal["ema_span_steps"]))
    health = np.clip(
        100.0 * np.exp(-float(cal["k"]) * np.maximum(0.0, z_smooth)), 0.0, 100.0
    ).astype(np.float32)
    alert = _apply_persistence(
        health < float(cal["alert_threshold"]), int(cal["persistence_steps"])
    )
    return health, alert, z_smooth


def fit_calibrator(
    train_raw: np.ndarray,
    val_healthy_segments: List[np.ndarray],
    static_alarm_info: Dict,
) -> Dict:
    p50 = float(np.median(train_raw))
    q75, q25 = np.percentile(train_raw, [75, 25])
    iqr_scale = float((q75 - q25) / 1.349)
    mad_scale = float(np.median(np.abs(train_raw - p50)) * 1.4826)
    scale = max(iqr_scale, mad_scale, 1e-6)

    zs_all = []
    for seg in val_healthy_segments:
        if len(seg) < 12:
            continue
        z = (seg.astype(np.float64) - p50) / scale
        zs_all.append(_causal_ema(z, span=EMA_SPAN_STEPS))
    zs_cat = np.concatenate(zs_all)
    val_p998 = float(np.percentile(zs_cat, 99.8))
    val_max = float(np.max(zs_cat))

    z_alert = max(val_p998 * Z_ALERT_MARGIN, 4.0)
    k = float(-np.log(ALERT_THRESHOLD / 100.0) / z_alert)

    return {
        "p50": round(p50, 6),
        "scale": round(scale, 6),
        "z_alert": round(z_alert, 6),
        "k": round(k, 6),
        "ema_span_steps": EMA_SPAN_STEPS,
        "ema_span_minutes": EMA_SPAN_STEPS * SAMPLING_INTERVAL_MIN,
        "alert_threshold": ALERT_THRESHOLD,
        "persistence_steps": PERSISTENCE_STEPS,
        "persistence_minutes": PERSISTENCE_STEPS * SAMPLING_INTERVAL_MIN,
        "cooldown_hours": COOLDOWN_HOURS,
        "val_healthy_p998_z_smooth": round(val_p998, 4),
        "val_healthy_max_z_smooth": round(val_max, 4),
        "static_alarm_baseline": static_alarm_info,
    }


# ---------------------------------------------------------------------------
# Baseline-Padded Causal Rolling Feature Derivation (Gap-Safe & Pure-NumPy)
# ---------------------------------------------------------------------------
def derive_baseline_padded_features(
    df_raw: pd.DataFrame,
    base_sensors: List[str],
    roll_windows_min: List[int],
    pad_means: Dict[str, float],
    step_min: int = SAMPLING_INTERVAL_MIN,
) -> np.ndarray:
    """
    Strictly causal, time-aware, baseline-padded rolling mean:
      bar_x_W(t) = (sum_{k in (t-W, t]} x_k + (W_bars - n_t) * mu_0) / W_bars
    Prevents 1-bar post-gap cold refills from masquerading as 2-hour continuous leaks.
    """
    ts_sec = df_raw["timestamp"].astype("int64").to_numpy() // 10**9
    X_base = df_raw[base_sensors].to_numpy(dtype=np.float64, copy=False)
    mu_vec = np.array([float(pad_means[c]) for c in base_sensors], dtype=np.float64)
    n_rows, n_base = X_base.shape

    # Cumulative sums for O(N) exact trailing time-window lookup via searchsorted
    csum = np.vstack([np.zeros((1, n_base), dtype=np.float64), np.cumsum(X_base, axis=0)])
    idx_end = np.arange(1, n_rows + 1)

    blocks = []
    for w_min in roll_windows_min:
        w_bars = max(1, int(round(w_min / step_min)))
        w_sec = int(w_min * 60)
        # Include samples strictly inside (t - w_sec, t] (at most w_bars samples)
        left_time = np.searchsorted(ts_sec, ts_sec - w_sec, side="right")
        left_cap = np.maximum(0, idx_end - w_bars)
        left = np.maximum(left_time, left_cap)

        counts = (idx_end - left).astype(np.float64)[:, None]
        win_sum = csum[idx_end] - csum[left]
        padded_mean = (win_sum + np.maximum(0.0, float(w_bars) - counts) * mu_vec[None, :]) / float(w_bars)
        blocks.append(padded_mean)

    return np.hstack(blocks)


def fit_preprocessing(df_train_healthy: pd.DataFrame) -> Dict:
    base_means = {c: round(float(df_train_healthy[c].mean()), 6) for c in BASE_SENSORS}
    base_medians = {c: round(float(df_train_healthy[c].median()), 6) for c in BASE_SENSORS}

    arr = derive_baseline_padded_features(
        df_train_healthy, BASE_SENSORS, ROLL_WINDOWS_MIN, base_means, SAMPLING_INTERVAL_MIN
    )
    center = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    floors = np.array(
        [PHYSICAL_SCALE_FLOORS[f.rsplit("_roll", 1)[0]] for f in ACTIVE_FEATURES],
        dtype=np.float64,
    )
    scale = np.maximum(std, floors)

    print("\nFitted Scaler (Standard Deviation with Physical Floors on Train Healthy):")
    for fname, c_val, s_val, std_val in zip(ACTIVE_FEATURES, center, scale, std):
        print(f"  {fname:24s} | mean={c_val:8.4f} | std={std_val:7.4f} | scale_used={s_val:7.4f}")

    return {
        "pack_id": "compressor_2",
        "base_sensors": BASE_SENSORS,
        "rolling_windows_minutes": ROLL_WINDOWS_MIN,
        "rolling_method": "causal_time_window_baseline_padded",
        "rolling_pad_means": base_means,
        "active_features": ACTIVE_FEATURES,
        "dropped_columns": DROPPED_COLUMNS,
        "sampling_interval_minutes": SAMPLING_INTERVAL_MIN,
        "off_state_filter": None,
        "off_state_policy": "Standby / motor-off bars (Motor_current ~ 0 A) modeled explicitly as healthy operation.",
        "imputation": {
            "ffill_limit": 3,
            "base_sensor_frozen_medians": base_medians,
            "frozen_medians": [round(float(x), 6) for x in center],
        },
        "scaler": {
            "type": "standard_mean_std_physical_floor",
            "center": [round(float(x), 6) for x in center],
            "scale": [round(float(x), 6) for x in scale],
            "clip_bound": CLIP_BOUND,
        },
    }


def preprocess_df(df_raw: pd.DataFrame, prep: Dict) -> np.ndarray:
    d = df_raw.sort_values("timestamp").reset_index(drop=True).copy()
    ffill_lim = int(prep["imputation"]["ffill_limit"])
    med_map = prep["imputation"]["base_sensor_frozen_medians"]
    for c in prep["base_sensors"]:
        d[c] = d[c].ffill(limit=ffill_lim).fillna(float(med_map[c]))

    arr = derive_baseline_padded_features(
        d,
        prep["base_sensors"],
        prep["rolling_windows_minutes"],
        prep["rolling_pad_means"],
        int(prep["sampling_interval_minutes"]),
    )
    meds = np.asarray(prep["imputation"]["frozen_medians"], dtype=np.float64)
    nans = np.isnan(arr)
    if nans.any():
        arr[nans] = np.take(meds, np.where(nans)[1])

    center = np.asarray(prep["scaler"]["center"], dtype=np.float64)
    scale = np.asarray(prep["scaler"]["scale"], dtype=np.float64)
    Z = np.clip((arr - center) / scale, -float(prep["scaler"]["clip_bound"]), float(prep["scaler"]["clip_bound"]))
    return Z.astype(np.float32)


def make_causal_windows(X: np.ndarray, window_len: int) -> np.ndarray:
    N, F = X.shape
    pad = np.repeat(X[0:1], window_len - 1, axis=0)
    Xp = np.vstack([pad, X])
    out = np.empty((N, F, window_len), dtype=np.float32)
    for i in range(N):
        out[i] = Xp[i : i + window_len].T
    return out


def dilate_mask(mask: np.ndarray, pad_steps: int) -> np.ndarray:
    if pad_steps <= 0 or not mask.any():
        return mask.copy()
    kernel = np.ones(2 * pad_steps + 1, dtype=int)
    return np.convolve(mask.astype(int), kernel, mode="same") > 0


def split_contiguous_segments(df: pd.DataFrame, mask: np.ndarray, max_gap_h: float = 2.0) -> List[np.ndarray]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    segs = []
    cur = [int(idx[0])]
    for i in idx[1:]:
        i = int(i)
        gap_h = (df["timestamp"].iloc[i] - df["timestamp"].iloc[cur[-1]]).total_seconds() / 3600.0
        if i == cur[-1] + 1 and gap_h <= max_gap_h:
            cur.append(i)
        else:
            if len(cur) >= 12:
                segs.append(np.array(cur, dtype=int))
            cur = [i]
    if len(cur) >= 12:
        segs.append(np.array(cur, dtype=int))
    return segs


# ---------------------------------------------------------------------------
# Model 1: PCA Reconstruction Error (JSON)
# ---------------------------------------------------------------------------
def train_pca(X_tr: np.ndarray, X_vh_segs: List[np.ndarray], X_vf_list: List[np.ndarray]) -> Dict:
    best_cfg = None
    best_ratio = -1.0
    for n_comp in [3, 4, 5, 6]:
        pca = PCA(n_components=n_comp, random_state=SEED)
        pca.fit(X_tr)
        P = (pca.components_.T @ pca.components_).astype(np.float64)
        mu = pca.mean_.astype(np.float64)

        def _score(X: np.ndarray) -> np.ndarray:
            xc = X.astype(np.float64) - mu
            return np.sum((xc - xc @ P) ** 2, axis=1)

        vh_scores = np.concatenate([_score(v) for v in X_vh_segs])
        vh_p995 = float(np.percentile(vh_scores, 99.5))
        vf_p95 = float(np.mean([np.percentile(_score(v), 95) for v in X_vf_list]))
        ratio = vf_p95 / max(vh_p995, 1e-6)
        if ratio > best_ratio:
            best_ratio = ratio
            best_cfg = {
                "model_type": "pca_reconstruction",
                "n_components": n_comp,
                "explained_variance_ratio_sum": round(float(np.sum(pca.explained_variance_ratio_)), 5),
                "mean": [round(float(v), 8) for v in mu],
                "projection": [[round(float(v), 8) for v in row] for row in P],
                "components": [[round(float(v), 8) for v in row] for row in pca.components_],
            }
    (ART_DIR / "pca_model.json").write_text(json.dumps(best_cfg, indent=2))
    print(f"[PCA] Selected n_components={best_cfg['n_components']} (var={best_cfg['explained_variance_ratio_sum']:.4f}, val_sep={best_ratio:.2f})")
    return best_cfg


def score_pca(X: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(cfg["mean"], dtype=np.float64)
    P = np.asarray(cfg["projection"], dtype=np.float64)
    xc = X.astype(np.float64) - mu
    err = (xc - xc @ P) ** 2
    return err.sum(axis=1), err


# ---------------------------------------------------------------------------
# Model 2: Regularized Mahalanobis Distance — Ledoit-Wolf ZCA Whitening (JSON)
# ---------------------------------------------------------------------------
def train_mahalanobis(X_tr: np.ndarray) -> Dict:
    lw = LedoitWolf(assume_centered=False)
    lw.fit(X_tr.astype(np.float64))
    mu = lw.location_.astype(np.float64)
    cov = lw.covariance_.astype(np.float64)

    eigvals, eigvecs = np.linalg.eigh(cov)
    eig_floor = 0.05
    eigvals_reg = np.maximum(eigvals, eig_floor)
    W = (eigvecs * (1.0 / np.sqrt(eigvals_reg))) @ eigvecs.T

    cfg = {
        "model_type": "ledoit_wolf_mahalanobis_zca",
        "shrinkage": round(float(lw.shrinkage_), 6),
        "eig_floor": eig_floor,
        "min_raw_eig": round(float(eigvals.min()), 6),
        "mean": [round(float(v), 8) for v in mu],
        "zca_whitening": [[round(float(v), 8) for v in row] for row in W],
    }
    (ART_DIR / "mahalanobis_model.json").write_text(json.dumps(cfg, indent=2))
    print(f"[Mahalanobis] Ledoit-Wolf shrinkage={lw.shrinkage_:.5f}, min_raw_eig={eigvals.min():.5f}, floor={eig_floor}")
    return cfg


def score_mahalanobis(X: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(cfg["mean"], dtype=np.float64)
    W = np.asarray(cfg["zca_whitening"], dtype=np.float64)
    whitened = (X.astype(np.float64) - mu) @ W.T
    err = whitened ** 2
    return err.sum(axis=1), err


# ---------------------------------------------------------------------------
# Model 3: MLP Autoencoder (ONNX)
# ---------------------------------------------------------------------------
class CompressorMLPAE(nn.Module):
    def __init__(self, in_dim: int = NUM_FEATURES, hidden_dim: int = 20, latent_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 10),
            nn.SiLU(),
            nn.Linear(10, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 10),
            nn.SiLU(),
            nn.Linear(10, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_mlp_ae(X_tr: np.ndarray, X_vh: np.ndarray) -> Path:
    torch.manual_seed(SEED)
    model = CompressorMLPAE(in_dim=NUM_FEATURES, hidden_dim=20, latent_dim=4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
    loss_fn = nn.MSELoss()

    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr.astype(np.float32)))
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    X_vh_t = torch.from_numpy(X_vh.astype(np.float32))

    best_val = float("inf")
    best_state = None
    for _ in range(60):
        model.train()
        for (xb,) in dl:
            recon = model(xb + torch.randn_like(xb) * 0.05)
            loss = loss_fn(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(X_vh_t), X_vh_t).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    onnx_path = ART_DIR / "mlp_autoencoder.onnx"
    dummy = torch.zeros((2, NUM_FEATURES), dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["recon"],
        dynamic_axes={"input": {0: "batch"}, "recon": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    print(f"[MLP-AE] Best Val Healthy MSE={best_val:.5f} | Exported {onnx_path.name} ({onnx_path.stat().st_size/1024:.1f} KB)")
    return onnx_path


def load_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_mlp_onnx(X: np.ndarray, sess: ort.InferenceSession) -> Tuple[np.ndarray, np.ndarray]:
    inp = X.astype(np.float32)
    recon = sess.run(["recon"], {"input": inp})[0].astype(np.float64)
    err = (inp.astype(np.float64) - recon) ** 2
    return err.sum(axis=1), err


# ---------------------------------------------------------------------------
# Model 4: Lightweight Causal 1D-CNN Autoencoder (ONNX)
# ---------------------------------------------------------------------------
class CompressorCNN1DAE(nn.Module):
    def __init__(self, in_ch: int = NUM_FEATURES):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 18, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(18, 5, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(5, 18, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(18, in_ch, kernel_size=3, padding=1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x_seq))


def train_cnn1d_ae(tr_seqs: List[np.ndarray], vh_seqs: List[np.ndarray]) -> Path:
    torch.manual_seed(SEED)
    model = CompressorCNN1DAE(in_ch=NUM_FEATURES)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    loss_fn = nn.MSELoss()

    X_tr = torch.from_numpy(np.concatenate(tr_seqs, axis=0).astype(np.float32))
    X_vh = torch.from_numpy(np.concatenate(vh_seqs, axis=0).astype(np.float32))
    ds = torch.utils.data.TensorDataset(X_tr)
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)

    best_val = float("inf")
    best_state = None
    for _ in range(50):
        model.train()
        for (xb,) in dl:
            recon = model(xb + torch.randn_like(xb) * 0.05)
            loss = loss_fn(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(X_vh), X_vh).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    onnx_path = ART_DIR / "cnn1d_autoencoder.onnx"
    dummy = torch.zeros((2, NUM_FEATURES, CNN_WINDOW_LEN), dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["recon"],
        dynamic_axes={"input": {0: "batch"}, "recon": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    print(f"[1D-CNN-AE] Best Val Healthy MSE={best_val:.5f} | Exported {onnx_path.name} ({onnx_path.stat().st_size/1024:.1f} KB)")
    return onnx_path


def score_cnn1d_onnx(X: np.ndarray, sess: ort.InferenceSession) -> Tuple[np.ndarray, np.ndarray]:
    X_seq = make_causal_windows(X, CNN_WINDOW_LEN)
    recon = sess.run(["recon"], {"input": X_seq})[0].astype(np.float64)
    err = np.mean((X_seq.astype(np.float64) - recon) ** 2, axis=2)
    return err.sum(axis=1), err


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
def match_failure_episode(
    df: pd.DataFrame,
    episodes: List[Dict],
    err: np.ndarray,
    fail_start_str: str,
    fail_end_str: str,
    lookback_h: float = 48.0,
) -> Dict:
    t_s = pd.Timestamp(fail_start_str)
    t_e = pd.Timestamp(fail_end_str)
    win_start = t_s - pd.Timedelta(hours=lookback_h)

    matched = None
    for ep in episodes:
        ep_s = pd.Timestamp(ep["start_ts"])
        ep_e = pd.Timestamp(ep["end_ts"])
        if ep_e >= win_start and ep_s <= t_e:
            matched = ep
            break

    if matched is None:
        return {
            "detected": False,
            "alert_timestamp": None,
            "lead_before_start_hours": None,
            "lead_before_end_hours": None,
            "top3_features": [],
        }

    trig_ts = pd.Timestamp(matched["start_ts"])
    lead_start = round((t_s - trig_ts).total_seconds() / 3600.0, 2)
    lead_end = round((t_e - trig_ts).total_seconds() / 3600.0, 2)

    ev = err[matched["start_idx"]]
    tot = float(np.sum(ev)) + 1e-12
    top3_i = np.argsort(ev)[::-1][:3]
    top3 = [
        {"feature": ACTIVE_FEATURES[i], "share_pct": round(100.0 * float(ev[i]) / tot, 2)}
        for i in top3_i
    ]
    return {
        "detected": True,
        "alert_timestamp": matched["start_ts"],
        "episode_end_timestamp": matched["end_ts"],
        "episode_alert_steps": matched["alert_steps"],
        "lead_before_start_hours": lead_start,
        "lead_before_end_hours": lead_end,
        "top3_features": top3,
    }


def evaluate_static_rule(df: pd.DataFrame, breach_mask: np.ndarray, failures: List[str]) -> Dict:
    alert = _apply_persistence(breach_mask, PERSISTENCE_STEPS)
    episodes = group_episodes(df["timestamp"], alert, COOLDOWN_HOURS)
    dummy_err = np.zeros((len(df), NUM_FEATURES), dtype=np.float64)
    f_res = {}
    for fid in failures:
        fs, fe = OFFICIAL_FAILURES[fid]
        m = match_failure_episode(df, episodes, dummy_err, fs, fe, lookback_h=24.0)
        f_res[fid] = {
            "detected": m["detected"],
            "timestamp": m["alert_timestamp"],
            "lead_before_start_hours": m["lead_before_start_hours"],
            "lead_before_end_hours": m["lead_before_end_hours"],
        }
    return {
        "episodes_count": len(episodes),
        "total_alert_steps": int(np.sum(alert)),
        "episodes": episodes,
        "failures": f_res,
    }


def eval_healthy_control(df_hc: pd.DataFrame, health: np.ndarray, alert: np.ndarray) -> Dict:
    eps = group_episodes(df_hc["timestamp"], alert, COOLDOWN_HOURS)
    span_weeks = max((df_hc["timestamp"].iloc[-1] - df_hc["timestamp"].iloc[0]).total_seconds() / (86400.0 * 7.0), 1e-6)
    return {
        "rows": int(len(df_hc)),
        "start": df_hc["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M:%S"),
        "end": df_hc["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S"),
        "min_health": round(float(np.min(health)), 2),
        "median_health": round(float(np.median(health)), 2),
        "alert_steps": int(np.sum(alert)),
        "episodes_count": len(eps),
        "false_alarms_per_week": round(len(eps) / span_weeks, 3),
    }


def main() -> None:
    df = pd.read_csv(PROC_CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Split Feb-May vs LOCKED Jun-Aug BEFORE any training-only leak masking
    df_fm = df.loc[df["timestamp"] < UNSEEN_START].reset_index(drop=True)
    ts_fm = df_fm["timestamp"]

    # Provisional baseline means for leak-masking strictly inside Feb-May (does NOT exclude normal cold starts)
    f1_buf = (ts_fm >= pd.Timestamp("2020-04-17 00:00:00")) & (ts_fm <= pd.Timestamp("2020-04-20 00:00:00"))
    f2_buf = (ts_fm >= pd.Timestamp("2020-05-28 23:30:00")) & (ts_fm <= pd.Timestamp("2020-05-31 06:00:00"))
    prov_means = {c: float(df_fm.loc[~(f1_buf | f2_buf), c].mean()) for c in BASE_SENSORS}
    prov_arr = derive_baseline_padded_features(df_fm, BASE_SENSORS, ROLL_WINDOWS_MIN, prov_means)
    prov_df = pd.DataFrame(prov_arr, columns=ACTIVE_FEATURES)

    # Exclude ONLY sustained stuck-load / dryer-pressure leaks inside Feb-May (keep all cold starts!)
    raw_leak_fm = (
        (prov_df["DV_eletric_roll120m"] > 0.55)
        | (prov_df["DV_pressure_roll30m"] > 0.40)
        | (prov_df["DV_eletric_roll30m"] > 0.80)
    ).to_numpy()
    excl_fm = dilate_mask(raw_leak_fm | f1_buf.to_numpy() | f2_buf.to_numpy(), pad_steps=48)

    train_healthy_mask = (ts_fm < TRAIN_END).to_numpy() & (~excl_fm)
    val_healthy_mask = (ts_fm >= TRAIN_END).to_numpy() & (~excl_fm)

    df_train_h = df_fm.loc[train_healthy_mask].reset_index(drop=True)

    ts = df["timestamp"]
    df_unseen = df.loc[ts >= UNSEEN_START].reset_index(drop=True)
    df_hc_a = df.loc[(ts >= HC_A_START) & (ts < HC_A_END)].reset_index(drop=True)
    df_hc_b = df.loc[(ts >= HC_B_START) & (ts < HC_B_END)].reset_index(drop=True)
    df_val_f1 = df.loc[(ts >= "2020-04-15 00:00:00") & (ts <= "2020-04-20 00:00:00")].reset_index(drop=True)
    df_val_f2 = df.loc[(ts >= "2020-05-27 00:00:00") & (ts <= "2020-05-31 12:00:00")].reset_index(drop=True)

    print(f"Train Healthy (Feb 01 - May 08 clean): {int(train_healthy_mask.sum()):,} bars")
    print(f"Val Healthy   (May 09 - May 31 clean): {int(val_healthy_mask.sum()):,} bars")
    print(f"LOCKED Unseen (Jun 01 - Sep 01 FULL):  {len(df_unseen):,} bars")
    print(f"LOCKED Control A (Jun 12 - Jun 26):    {len(df_hc_a):,} bars")
    print(f"LOCKED Control B (Aug 05 - Aug 19):    {len(df_hc_b):,} bars")

    prep = fit_preprocessing(df_train_h)
    (ART_DIR / "preprocessing.json").write_text(json.dumps(prep, indent=2))

    tp3_p01_tr = float(np.percentile(df_train_h["TP3"], 1))
    static_alarm_info = {
        "rule": "TP3 < static_tp3_threshold_bar for persistence_steps consecutive 5-min bars",
        "sensor": "TP3",
        "operator": "<",
        "static_tp3_threshold_bar": 8.0,
        "train_healthy_tp3_p01_bar": round(tp3_p01_tr, 4),
        "persistence_steps": PERSISTENCE_STEPS,
        "persistence_minutes": PERSISTENCE_STEPS * SAMPLING_INTERVAL_MIN,
    }

    X_fm = preprocess_df(df_fm, prep)
    X_tr = X_fm[train_healthy_mask]
    X_vh = X_fm[val_healthy_mask]

    tr_segs_idx = split_contiguous_segments(df_fm, train_healthy_mask)
    vh_segs_idx = split_contiguous_segments(df_fm, val_healthy_mask)
    X_tr_segs = [X_fm[s] for s in tr_segs_idx]
    X_vh_segs = [X_fm[s] for s in vh_segs_idx]

    X_val_f1 = preprocess_df(df_val_f1, prep)
    X_val_f2 = preprocess_df(df_val_f2, prep)
    X_unseen = preprocess_df(df_unseen, prep)
    X_hc_a = preprocess_df(df_hc_a, prep)
    X_hc_b = preprocess_df(df_hc_b, prep)

    st_tp3_unseen = evaluate_static_rule(df_unseen, (df_unseen["TP3"] < 8.0).to_numpy(), ["F3_Jun05", "F4_Jul15"])
    st_lps_unseen = evaluate_static_rule(df_unseen, (df_unseen["LPS"] > 0.5).to_numpy(), ["F3_Jun05", "F4_Jul15"])
    st_tp3_hca = evaluate_static_rule(df_hc_a, (df_hc_a["TP3"] < 8.0).to_numpy(), [])
    st_tp3_hcb = evaluate_static_rule(df_hc_b, (df_hc_b["TP3"] < 8.0).to_numpy(), [])

    print(f"\nStatic Option A (TP3 < 8.0 bar, 30m) on LOCKED Unseen: Eps={st_tp3_unseen['episodes_count']} | "
          f"F3={st_tp3_unseen['failures']['F3_Jun05']} | F4={st_tp3_unseen['failures']['F4_Jul15']}")
    print(f"Static Ref (LPS > 0.5, 30m)          on LOCKED Unseen: Eps={st_lps_unseen['episodes_count']} | "
          f"F3={st_lps_unseen['failures']['F3_Jun05']} | F4={st_lps_unseen['failures']['F4_Jul15']}")

    print("\n--- Training & Exporting 4 Candidate Models ---")
    pca_cfg = train_pca(X_tr, X_vh_segs, [X_val_f1, X_val_f2])
    mah_cfg = train_mahalanobis(X_tr)
    mlp_path = train_mlp_ae(X_tr, X_vh)
    tr_seqs = [make_causal_windows(seg, CNN_WINDOW_LEN) for seg in X_tr_segs]
    vh_seqs = [make_causal_windows(seg, CNN_WINDOW_LEN) for seg in X_vh_segs]
    cnn_path = train_cnn1d_ae(tr_seqs, vh_seqs)

    mlp_sess = load_ort_session(mlp_path)
    cnn_sess = load_ort_session(cnn_path)

    models = {
        "pca": {
            "label": "PCA Reconstruction (JSON)",
            "artifact_file": "pca_model.json",
            "artifact_kb": round((ART_DIR / "pca_model.json").stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_pca(X, pca_cfg),
        },
        "mahalanobis": {
            "label": "Ledoit-Wolf Mahalanobis ZCA (JSON)",
            "artifact_file": "mahalanobis_model.json",
            "artifact_kb": round((ART_DIR / "mahalanobis_model.json").stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_mahalanobis(X, mah_cfg),
        },
        "mlp_ae": {
            "label": "MLP Autoencoder (ONNX)",
            "artifact_file": "mlp_autoencoder.onnx",
            "artifact_kb": round(mlp_path.stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_mlp_onnx(X, mlp_sess),
        },
        "cnn1d_ae": {
            "label": "Causal 1D-CNN Autoencoder (ONNX)",
            "artifact_file": "cnn1d_autoencoder.onnx",
            "artifact_kb": round(cnn_path.stat().st_size / 1024.0, 2),
            "scorer": lambda X: score_cnn1d_onnx(X, cnn_sess),
        },
    }

    results = {
        "static_alarm_baseline": static_alarm_info,
        "static_results": {
            "tp3_lt_8_unseen": st_tp3_unseen,
            "lps_gt_05_unseen": st_lps_unseen,
            "tp3_lt_8_hc_a_jun": st_tp3_hca["episodes_count"],
            "tp3_lt_8_hc_b_aug": st_tp3_hcb["episodes_count"],
        },
        "models": {},
    }

    print("\n" + "=" * 112)
    print("EXHAUSTIVE 4-MODEL BENCHMARK (ZERO-PYTORCH CPU SCORING ON LOCKED UNSEEN JUN-AUG 2020)")
    print("=" * 112)

    f4_mono_mask = (df_unseen["timestamp"] >= "2020-07-14 22:00:00") & (df_unseen["timestamp"] <= "2020-07-15 17:30:00")
    unseen_weeks = (df_unseen["timestamp"].iloc[-1] - df_unseen["timestamp"].iloc[0]).total_seconds() / (86400.0 * 7.0)

    for mkey, minfo in models.items():
        scorer = minfo["scorer"]

        tr_raw_segs = [scorer(seg)[0] for seg in X_tr_segs]
        vh_raw_segs = [scorer(seg)[0] for seg in X_vh_segs]
        cal = fit_calibrator(np.concatenate(tr_raw_segs), vh_raw_segs, static_alarm_info)
        (ART_DIR / f"calibrator_{mkey}.json").write_text(json.dumps(cal, indent=2))

        _ = scorer(X_unseen)
        t0 = time.perf_counter()
        for _ in range(3):
            raw_u, err_u = scorer(X_unseen)
            h_u, a_u, z_u = apply_calibration(raw_u, cal)
        cpu_ms = (time.perf_counter() - t0) / 3.0 * 1000.0

        eps_u = group_episodes(df_unseen["timestamp"], a_u, COOLDOWN_HOURS)
        f3_m = match_failure_episode(df_unseen, eps_u, err_u, *OFFICIAL_FAILURES["F3_Jun05"], lookback_h=48.0)
        f4_m = match_failure_episode(df_unseen, eps_u, err_u, *OFFICIAL_FAILURES["F4_Jul15"], lookback_h=48.0)

        non_fail_eps = []
        for ep in eps_u:
            es, ee = pd.Timestamp(ep["start_ts"]), pd.Timestamp(ep["end_ts"])
            near_f3 = (ee >= pd.Timestamp("2020-06-03 10:00:00")) and (es <= pd.Timestamp("2020-06-08 18:00:00"))
            near_f4 = (ee >= pd.Timestamp("2020-07-13 14:30:00")) and (es <= pd.Timestamp("2020-07-16 06:00:00"))
            if not (near_f3 or near_f4):
                non_fail_eps.append(ep)

        h_f4_ramp = h_u[f4_mono_mask.to_numpy()]
        rho_f4, _ = spearmanr(np.arange(len(h_f4_ramp)), -h_f4_ramp)

        raw_hca, _ = scorer(X_hc_a)
        h_hca, a_hca, _ = apply_calibration(raw_hca, cal)
        hc_a_res = eval_healthy_control(df_hc_a, h_hca, a_hca)

        raw_hcb, _ = scorer(X_hc_b)
        h_hcb, a_hcb, _ = apply_calibration(raw_hcb, cal)
        hc_b_res = eval_healthy_control(df_hc_b, h_hcb, a_hcb)

        raw_f1, err_f1 = scorer(X_val_f1)
        _, a_f1, _ = apply_calibration(raw_f1, cal)
        f1_m = match_failure_episode(df_val_f1, group_episodes(df_val_f1["timestamp"], a_f1, COOLDOWN_HOURS), err_f1, *OFFICIAL_FAILURES["F1_Apr18"], lookback_h=24.0)

        raw_f2, err_f2 = scorer(X_val_f2)
        _, a_f2, _ = apply_calibration(raw_f2, cal)
        f2_m = match_failure_episode(df_val_f2, group_episodes(df_val_f2["timestamp"], a_f2, COOLDOWN_HOURS), err_f2, *OFFICIAL_FAILURES["F2_May29"], lookback_h=24.0)

        np.savez_compressed(
            ART_DIR / f"eval_outputs_{mkey}.npz",
            u_raw=raw_u, u_health=h_u, u_alert=a_u, u_z=z_u, u_err=err_u,
            hca_health=h_hca, hca_alert=a_hca,
            hcb_health=h_hcb, hcb_alert=a_hcb,
        )

        f3_gain = round(f3_m["lead_before_end_hours"] - st_tp3_unseen["failures"]["F3_Jun05"]["lead_before_end_hours"], 2) if f3_m["detected"] else None
        f4_gain = round(f4_m["lead_before_end_hours"] - st_tp3_unseen["failures"]["F4_Jul15"]["lead_before_end_hours"], 2) if f4_m["detected"] else None

        results["models"][mkey] = {
            "label": minfo["label"],
            "artifact_file": minfo["artifact_file"],
            "artifact_kb": minfo["artifact_kb"],
            "cpu_score_unseen_ms": round(cpu_ms, 2),
            "calibrator": cal,
            "unseen_full": {
                "rows": int(len(df_unseen)),
                "min_health": round(float(np.min(h_u)), 2),
                "median_health": round(float(np.median(h_u)), 2),
                "total_alert_steps": int(np.sum(a_u)),
                "total_alert_minutes": int(np.sum(a_u) * SAMPLING_INTERVAL_MIN),
                "episodes_count": len(eps_u),
                "non_failure_episodes_count": len(non_fail_eps),
                "non_failure_fa_per_week": round(len(non_fail_eps) / unseen_weeks, 3),
                "non_failure_episodes": non_fail_eps,
                "episodes": eps_u,
                "F3_Jun05": f3_m,
                "F3_gain_vs_static_hours": f3_gain,
                "F4_Jul15": f4_m,
                "F4_gain_vs_static_hours": f4_gain,
                "F4_ramp_monotonicity_spearman": round(float(rho_f4), 4),
            },
            "hc_a_jun12_jun26": hc_a_res,
            "hc_b_aug05_aug19": hc_b_res,
            "val_F1_Apr18": f1_m,
            "val_F2_May29": f2_m,
        }

        f3_t3 = ", ".join(f"{x['feature']}({x['share_pct']}%)" for x in f3_m["top3_features"])
        f4_t3 = ", ".join(f"{x['feature']}({x['share_pct']}%)" for x in f4_m["top3_features"])
        nf_str = [f"{e['start_ts']}->{e['end_ts']}({e['alert_steps']})" for e in non_fail_eps]
        print(
            f"\n[{mkey.upper()}] {minfo['label']} | Size: {minfo['artifact_kb']} KB | CPU (22k rows): {cpu_ms:.2f} ms\n"
            f"  Calibrator: p50={cal['p50']:.3f}, scale={cal['scale']:.3f}, z_alert={cal['z_alert']:.3f} (valP99.8={cal['val_healthy_p998_z_smooth']}), k={cal['k']:.5f}\n"
            f"  LOCKED F3 (Jun 05 10:00->Jun 07 14:30): Alert={f3_m['alert_timestamp']} | "
            f"LeadStart={f3_m['lead_before_start_hours']}h | LeadEnd={f3_m['lead_before_end_hours']}h [+{f3_gain}h vs Static] | Top3=[{f3_t3}]\n"
            f"  LOCKED F4 (Jul 15 14:30->Jul 15 19:00): Alert={f4_m['alert_timestamp']} | "
            f"LeadStart={f4_m['lead_before_start_hours']}h | LeadEnd={f4_m['lead_before_end_hours']}h [+{f4_gain}h vs Static] | Mono={rho_f4:.4f} | Top3=[{f4_t3}]\n"
            f"  LOCKED Full 92d: TotalEps={len(eps_u)} | NonFailEps={len(non_fail_eps)} ({len(non_fail_eps)/unseen_weeks:.3f}/wk) -> {nf_str}\n"
            f"  LOCKED Control A (Jun 12-26, 14d): Eps={hc_a_res['episodes_count']} | FA/wk={hc_a_res['false_alarms_per_week']} | MinH={hc_a_res['min_health']} | MedH={hc_a_res['median_health']}\n"
            f"  LOCKED Control B (Aug 05-19, 14d): Eps={hc_b_res['episodes_count']} | FA/wk={hc_b_res['false_alarms_per_week']} | MinH={hc_b_res['min_health']} | MedH={hc_b_res['median_health']}\n"
            f"  VAL F1 (Apr 18): Alert={f1_m['alert_timestamp']} (LeadEnd={f1_m['lead_before_end_hours']}h) | "
            f"VAL F2 (May 29): Alert={f2_m['alert_timestamp']} (LeadEnd={f2_m['lead_before_end_hours']}h)"
        )

    (ART_DIR / "benchmark_summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark summary to {ART_DIR / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()