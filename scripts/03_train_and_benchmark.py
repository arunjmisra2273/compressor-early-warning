#!/usr/bin/env python3
"""
Step 4: Train, Calibrate, Export (Zero-PyTorch JSON/ONNX), and Exhaustively Benchmark
4 Candidate Unsupervised Anomaly Detection Models on UCI MetroPT-3 Air Compressor:
  1. PCA Reconstruction Error (pure JSON/NumPy)
  2. Ledoit-Wolf Regularized Mahalanobis Distance — ZCA Whitening (pure JSON/NumPy)
  3. MLP Autoencoder (ONNX export, single-snapshot)
  4. Lightweight Causal 1D-CNN Autoencoder (ONNX export, 12-step / 60-min trailing window)

All 4 models share identical zero-leakage chronological splits (Feb-May Train/Val,
100% of Jun-Aug Locked Unseen), identical 16-feature deterministic causal preprocessing,
and the exact demo_engine causal EMA + persistence + episode calibration formula.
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

# 8 core physical sensors -> 16 deterministic causal rolling features (30m + 180m)
BASE_SENSORS = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Oil_temperature",
    "Motor_current",
    "DV_eletric",
    "COMP",
]
ROLL_WINDOWS_MIN = [30, 180]
ACTIVE_FEATURES = [
    f"{col}_roll{w}m" for w in ROLL_WINDOWS_MIN for col in BASE_SENSORS
]
NUM_FEATURES = len(ACTIVE_FEATURES)

RAW_CSV_SENSORS = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current",
    "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses",
]
DROPPED_COLUMNS = [
    "timestamp", "machine_status",
    "Reservoirs", "MPG", "Oil_level", "Towers", "Pressure_switch", "Caudal_impulses", "LPS",
]

# Exact demo_engine calibration & alerting parameters (5-min cadence)
SAMPLING_INTERVAL_MIN = 5
EMA_SPAN_STEPS = 6         # 30 min causal EMA
PERSISTENCE_STEPS = 6      # 30 min consecutive breach
COOLDOWN_HOURS = 6.0
ALERT_THRESHOLD = 65.0
CLIP_BOUND = 15.0
CNN_WINDOW_LEN = 12        # 60 min causal trailing window
Z_ALERT_MARGIN = 1.15      # 15% headroom above worst Validation Healthy z_smooth

# Official UCI failure windows (verbatim from Data Description_Metro.pdf)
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

    val_max_z = []
    val_p995_z = []
    for seg in val_healthy_segments:
        if len(seg) < 12:
            continue
        z = (seg.astype(np.float64) - p50) / scale
        zs = _causal_ema(z, span=EMA_SPAN_STEPS)
        val_max_z.append(float(np.max(zs)))
        val_p995_z.append(float(np.percentile(zs, 99.5)))

    z_alert = max(max(val_max_z) * Z_ALERT_MARGIN, max(val_p995_z) * 1.30, 4.0)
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
        "val_healthy_max_z_smooth": round(max(val_max_z), 4),
        "static_alarm_baseline": static_alarm_info,
    }


# ---------------------------------------------------------------------------
# Deterministic Feature Derivation & Preprocessing
# ---------------------------------------------------------------------------
def derive_causal_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministically derives 16 causal time-based rolling features from the 8 core
    MetroPT-3 columns. Strictly causal (zero future look-ahead) and respects
    train-parked timestamp gaps.
    """
    d = df_raw.sort_values("timestamp").reset_index(drop=True).copy()
    d_idx = d.set_index("timestamp")[BASE_SENSORS]
    parts = []
    for w in ROLL_WINDOWS_MIN:
        rolled = d_idx.rolling(f"{w}min", min_periods=1).mean()
        rolled.columns = [f"{c}_roll{w}m" for c in BASE_SENSORS]
        parts.append(rolled.reset_index(drop=True))
    feat_df = pd.concat(parts, axis=1)
    return feat_df[ACTIVE_FEATURES]


def fit_preprocessing(df_train_healthy: pd.DataFrame, feat_train_healthy: pd.DataFrame) -> Dict:
    arr = feat_train_healthy[ACTIVE_FEATURES].to_numpy(dtype=np.float64, copy=True)
    center = np.median(arr, axis=0)
    q75, q25 = np.percentile(arr, [75, 25], axis=0)
    iqr_scale = (q75 - q25) / 1.349
    std_scale = np.std(arr, axis=0)
    # Guard against near-zero IQR on channels that spend >75% of time near zero (e.g. DV_pressure)
    scale = np.maximum(iqr_scale, np.maximum(0.25 * std_scale, 0.02))

    raw_medians = {
        c: round(float(df_train_healthy[c].median()), 6) for c in BASE_SENSORS
    }

    return {
        "pack_id": "compressor_2",
        "base_sensors": BASE_SENSORS,
        "rolling_windows_minutes": ROLL_WINDOWS_MIN,
        "active_features": ACTIVE_FEATURES,
        "dropped_columns": DROPPED_COLUMNS,
        "sampling_interval_minutes": SAMPLING_INTERVAL_MIN,
        "off_state_filter": None,
        "off_state_policy": "Standby / motor-off bars (Motor_current ~ 0 A) modeled explicitly as healthy operation.",
        "imputation": {
            "ffill_limit": 3,
            "base_sensor_frozen_medians": raw_medians,
            "frozen_medians": [round(float(x), 6) for x in center],
        },
        "scaler": {
            "type": "robust_median_iqr_std_floor",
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

    feat_df = derive_causal_features(d)
    arr = feat_df[prep["active_features"]].to_numpy(dtype=np.float64, copy=True)
    meds = np.asarray(prep["imputation"]["frozen_medians"], dtype=np.float64)
    nans = np.isnan(arr)
    if nans.any():
        arr[nans] = np.take(meds, np.where(nans)[1])

    center = np.asarray(prep["scaler"]["center"], dtype=np.float64)
    scale = np.asarray(prep["scaler"]["scale"], dtype=np.float64)
    Z = np.clip((arr - center) / scale, -float(prep["scaler"]["clip_bound"]), float(prep["scaler"]["clip_bound"]))
    return Z.astype(np.float32)


def make_causal_windows(X: np.ndarray, window_len: int) -> np.ndarray:
    """Create causal trailing windows (N, F, window_len) with left-edge repeat padding."""
    N, F = X.shape
    pad = np.repeat(X[0:1], window_len - 1, axis=0)
    Xp = np.vstack([pad, X])
    out = np.empty((N, F, window_len), dtype=np.float32)
    for i in range(N):
        out[i] = Xp[i : i + window_len].T
    return out


def split_contiguous_segments(df: pd.DataFrame, mask: np.ndarray, max_gap_h: float = 2.0) -> List[np.ndarray]:
    """Return index arrays of contiguous healthy segments (no cross-failure stitching)."""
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
    for n_comp in [4, 5, 6, 7, 8, 9, 10]:
        pca = PCA(n_components=n_comp, random_state=SEED)
        pca.fit(X_tr)
        P = (pca.components_.T @ pca.components_).astype(np.float64)
        mu = pca.mean_.astype(np.float64)

        def _score(X: np.ndarray) -> np.ndarray:
            xc = X.astype(np.float64) - mu
            return np.sum((xc - xc @ P) ** 2, axis=1)

        vh_p995 = max(float(np.percentile(_score(v), 99.5)) for v in X_vh_segs if len(v) >= 12)
        vf_p90 = float(np.mean([np.percentile(_score(v), 90) for v in X_vf_list]))
        ratio = vf_p90 / max(vh_p995, 1e-6)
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
    # Regularize tiny eigenvalues gently so collinear rolling channels stay numerically stable
    eig_floor = 0.02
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
    def __init__(self, in_dim: int = NUM_FEATURES, hidden_dim: int = 32, latent_dim: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 16),
            nn.SiLU(),
            nn.Linear(16, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.SiLU(),
            nn.Linear(16, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_mlp_ae(X_tr: np.ndarray, X_vh: np.ndarray) -> Path:
    torch.manual_seed(SEED)
    model = CompressorMLPAE(in_dim=NUM_FEATURES, hidden_dim=32, latent_dim=6)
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
            nn.Conv1d(in_ch, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(24, 8, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(8, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(24, in_ch, kernel_size=3, padding=1),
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


def evaluate_static_rule(
    df: pd.DataFrame, breach_mask: np.ndarray, failures: List[str]
) -> Dict:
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

    # Derive features strictly for train/val healthy mask inspection (never touches Jun-Aug)
    feat_all = derive_causal_features(df)
    ts = df["timestamp"]

    # Official failure masks (+/- 24h buffer) ONLY inside Feb-May for clean healthy baseline extraction
    f1_buf = (ts >= pd.Timestamp("2020-04-17 00:00:00")) & (ts <= pd.Timestamp("2020-04-20 00:00:00"))
    f2_buf = (ts >= pd.Timestamp("2020-05-28 23:30:00")) & (ts <= pd.Timestamp("2020-05-31 06:00:00"))
    # Objective healthy-baseline filter inside Feb-May ONLY (excludes unlogged 10-21h stuck leaks found in EDA)
    unlogged_leak_tr = (feat_all["DV_eletric_roll180m"] > 0.55) | (feat_all["DV_pressure_roll30m"] > 0.40) | (feat_all["DV_eletric_roll30m"] > 0.75)

    train_healthy_mask = (ts < TRAIN_END) & (~f1_buf) & (~unlogged_leak_tr)
    val_healthy_mask = (ts >= TRAIN_END) & (ts < UNSEEN_START) & (~f2_buf) & (~unlogged_leak_tr)

    df_train_h = df.loc[train_healthy_mask].reset_index(drop=True)
    feat_train_h = feat_all.loc[train_healthy_mask].reset_index(drop=True)
    df_val_h = df.loc[val_healthy_mask].reset_index(drop=True)

    # Separate slices for validation sanity check and LOCKED UNSEEN test suite
    df_unseen = df.loc[ts >= UNSEEN_START].reset_index(drop=True)
    df_hc_a = df.loc[(ts >= HC_A_START) & (ts < HC_A_END)].reset_index(drop=True)
    df_hc_b = df.loc[(ts >= HC_B_START) & (ts < HC_B_END)].reset_index(drop=True)
    df_val_f1 = df.loc[(ts >= "2020-04-15 00:00:00") & (ts <= "2020-04-20 00:00:00")].reset_index(drop=True)
    df_val_f2 = df.loc[(ts >= "2020-05-27 00:00:00") & (ts <= "2020-05-31 12:00:00")].reset_index(drop=True)

    print(f"Train Healthy (Feb 01 - May 08 clean): {len(df_train_h):,} bars")
    print(f"Val Healthy   (May 09 - May 31 clean): {len(df_val_h):,} bars")
    print(f"LOCKED Unseen (Jun 01 - Sep 01 FULL):  {len(df_unseen):,} bars")
    print(f"LOCKED Control A (Jun 12 - Jun 26):    {len(df_hc_a):,} bars")
    print(f"LOCKED Control B (Aug 05 - Aug 19):    {len(df_hc_b):,} bars")

    # Fit preprocessing strictly on Train Healthy
    prep = fit_preprocessing(df_train_h, feat_train_h)
    (ART_DIR / "preprocessing.json").write_text(json.dumps(prep, indent=2))

    # Static SCADA Alarm Option A: TP3 < 8.0 bar (persistence = 30 min / 6 bars)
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

    # Preprocess each continuous split independently (zero leakage across boundaries!)
    X_feb_may = preprocess_df(df.loc[ts < UNSEEN_START].reset_index(drop=True), prep)
    tr_idx_local = np.flatnonzero(train_healthy_mask.loc[ts < UNSEEN_START].to_numpy())
    vh_idx_local = np.flatnonzero(val_healthy_mask.loc[ts < UNSEEN_START].to_numpy())

    X_tr = X_feb_may[tr_idx_local]
    X_vh = X_feb_may[vh_idx_local]

    # Contiguous healthy segments for causal EMA calibration and 1D-CNN windowing (never stitch across leaks!)
    df_fm = df.loc[ts < UNSEEN_START].reset_index(drop=True)
    tr_segs_idx = split_contiguous_segments(df_fm, train_healthy_mask.loc[ts < UNSEEN_START].to_numpy())
    vh_segs_idx = split_contiguous_segments(df_fm, val_healthy_mask.loc[ts < UNSEEN_START].to_numpy())
    X_tr_segs = [X_feb_may[s] for s in tr_segs_idx]
    X_vh_segs = [X_feb_may[s] for s in vh_segs_idx]

    X_val_f1 = preprocess_df(df_val_f1, prep)
    X_val_f2 = preprocess_df(df_val_f2, prep)
    X_unseen = preprocess_df(df_unseen, prep)
    X_hc_a = preprocess_df(df_hc_a, prep)
    X_hc_b = preprocess_df(df_hc_b, prep)

    # Static baselines on Locked Unseen (Option A: TP3 < 8.0 bar, plus LPS > 0.5 logged for reference)
    st_tp3_unseen = evaluate_static_rule(df_unseen, (df_unseen["TP3"] < 8.0).to_numpy(), ["F3_Jun05", "F4_Jul15"])
    st_lps_unseen = evaluate_static_rule(df_unseen, (df_unseen["LPS"] > 0.5).to_numpy(), ["F3_Jun05", "F4_Jul15"])
    st_tp3_hca = evaluate_static_rule(df_hc_a, (df_hc_a["TP3"] < 8.0).to_numpy(), [])
    st_tp3_hcb = evaluate_static_rule(df_hc_b, (df_hc_b["TP3"] < 8.0).to_numpy(), [])

    print(f"\nStatic Option A (TP3 < 8.0 bar, 30m) on LOCKED Unseen: Eps={st_tp3_unseen['episodes_count']} | "
          f"F3={st_tp3_unseen['failures']['F3_Jun05']} | F4={st_tp3_unseen['failures']['F4_Jul15']}")
    print(f"Static Ref (LPS > 0.5, 30m)          on LOCKED Unseen: Eps={st_lps_unseen['episodes_count']} | "
          f"F3={st_lps_unseen['failures']['F3_Jun05']} | F4={st_lps_unseen['failures']['F4_Jul15']}")

    # Train & export all 4 candidate models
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

    print("\n" + "=" * 110)
    print("EXHAUSTIVE 4-MODEL BENCHMARK (ZERO-PYTORCH CPU SCORING ON LOCKED UNSEEN JUN–AUG 2020)")
    print("=" * 110)

    # F4 monotonic degradation check window (Jul 14 22:00 -> Jul 15 17:30)
    f4_mono_mask = (df_unseen["timestamp"] >= "2020-07-14 22:00:00") & (df_unseen["timestamp"] <= "2020-07-15 17:30:00")

    for mkey, minfo in models.items():
        scorer = minfo["scorer"]

        # Calibrate strictly on Train Healthy + Validation Healthy segments
        tr_raw_segs = [scorer(seg)[0] for seg in X_tr_segs]
        vh_raw_segs = [scorer(seg)[0] for seg in X_vh_segs]
        cal = fit_calibrator(np.concatenate(tr_raw_segs), vh_raw_segs, static_alarm_info)
        (ART_DIR / f"calibrator_{mkey}.json").write_text(json.dumps(cal, indent=2))

        # Benchmark CPU inference latency on full 3-month Locked Unseen (22,134 rows)
        _ = scorer(X_unseen)
        t0 = time.perf_counter()
        for _ in range(3):
            raw_u, err_u = scorer(X_unseen)
            h_u, a_u, z_u = apply_calibration(raw_u, cal)
        cpu_ms = (time.perf_counter() - t0) / 3.0 * 1000.0

        eps_u = group_episodes(df_unseen["timestamp"], a_u, COOLDOWN_HOURS)
        f3_m = match_failure_episode(df_unseen, eps_u, err_u, *OFFICIAL_FAILURES["F3_Jun05"], lookback_h=48.0)
        f4_m = match_failure_episode(df_unseen, eps_u, err_u, *OFFICIAL_FAILURES["F4_Jul15"], lookback_h=48.0)

        # Count non-failure episodes across the full 92-day unseen span (outside F3 & F4 +/- 48h, excl Jun08 maintenance test)
        non_fail_eps = []
        for ep in eps_u:
            es, ee = pd.Timestamp(ep["start_ts"]), pd.Timestamp(ep["end_ts"])
            near_f3 = (ee >= pd.Timestamp("2020-06-03 10:00:00")) and (es <= pd.Timestamp("2020-06-08 18:00:00"))
            near_f4 = (ee >= pd.Timestamp("2020-07-13 14:30:00")) and (es <= pd.Timestamp("2020-07-16 06:00:00"))
            if not (near_f3 or near_f4):
                non_fail_eps.append(ep)

        # Monotonicity on F4 progressive ramp
        h_f4_ramp = h_u[f4_mono_mask.to_numpy()]
        rho_f4, _ = spearmanr(np.arange(len(h_f4_ramp)), -h_f4_ramp)

        # Evaluate BOTH 14-day locked healthy controls independently (exact Tab-B simulation!)
        raw_hca, _ = scorer(X_hc_a)
        h_hca, a_hca, _ = apply_calibration(raw_hca, cal)
        hc_a_res = eval_healthy_control(df_hc_a, h_hca, a_hca)

        raw_hcb, _ = scorer(X_hc_b)
        h_hcb, a_hcb, _ = apply_calibration(raw_hcb, cal)
        hc_b_res = eval_healthy_control(df_hc_b, h_hcb, a_hcb)

        # Also evaluate validation failures F1 & F2
        raw_f1, err_f1 = scorer(X_val_f1)
        _, a_f1, _ = apply_calibration(raw_f1, cal)
        f1_m = match_failure_episode(df_val_f1, group_episodes(df_val_f1["timestamp"], a_f1, COOLDOWN_HOURS), err_f1, *OFFICIAL_FAILURES["F1_Apr18"], lookback_h=24.0)

        raw_f2, err_f2 = scorer(X_val_f2)
        _, a_f2, _ = apply_calibration(raw_f2, cal)
        f2_m = match_failure_episode(df_val_f2, group_episodes(df_val_f2["timestamp"], a_f2, COOLDOWN_HOURS), err_f2, *OFFICIAL_FAILURES["F2_May29"], lookback_h=24.0)

        # Save numpy arrays for Phase 5 charting & sensitivity sweeps
        np.savez_compressed(
            ART_DIR / f"eval_outputs_{mkey}.npz",
            u_raw=raw_u, u_health=h_u, u_alert=a_u, u_z=z_u, u_err=err_u,
            hca_health=h_hca, hca_alert=a_hca,
            hcb_health=h_hcb, hcb_alert=a_hcb,
        )

        f3_gain = round(f3_m["lead_before_end_hours"] - st_tp3_unseen["failures"]["F3_Jun05"]["lead_before_end_hours"], 2) if f3_m["detected"] else None
        f4_gain = round(f4_m["lead_before_end_hours"] - st_tp3_unseen["failures"]["F4_Jul15"]["lead_before_end_hours"], 2) if f4_m["detected"] else None

        unseen_weeks = (df_unseen["timestamp"].iloc[-1] - df_unseen["timestamp"].iloc[0]).total_seconds() / (86400.0 * 7.0)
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
            f"  Calibrator: p50={cal['p50']:.3f}, scale={cal['scale']:.3f}, z_alert={cal['z_alert']:.3f}, k={cal['k']:.5f}\n"
            f"  LOCKED F3 (Jun 05 10:00->Jun 07 14:30): Alert={f3_m['alert_timestamp']} | "
            f"LeadStart={f3_m['lead_before_start_hours']}h | LeadEnd={f3_m['lead_before_end_hours']}h [+{f3_gain}h vs Static] | Top3=[{f3_t3}]\n"
            f"  LOCKED F4 (Jul 15 14:30->Jul 15 19:00): Alert={f4_m['alert_timestamp']} | "
            f"LeadStart={f4_m['lead_before_start_hours']}h | LeadEnd={f4_m['lead_before_end_hours']}h [+{f4_gain}h vs Static] | Mono={rho_f4:.4f} | Top3=[{f4_t3}]\n"
            f"  LOCKED Full 92d: TotalEps={len(eps_u)} | NonFailEps={len(non_fail_eps)} ({len(non_fail_eps)/unseen_weeks:.3f}/wk) -> {nf_str}\n"
            f"  LOCKED Control A (Jun 12–26, 14d): Eps={hc_a_res['episodes_count']} | FA/wk={hc_a_res['false_alarms_per_week']} | MinH={hc_a_res['min_health']} | MedH={hc_a_res['median_health']}\n"
            f"  LOCKED Control B (Aug 05–19, 14d): Eps={hc_b_res['episodes_count']} | FA/wk={hc_b_res['false_alarms_per_week']} | MinH={hc_b_res['min_health']} | MedH={hc_b_res['median_health']}\n"
            f"  VAL F1 (Apr 18): Alert={f1_m['alert_timestamp']} (LeadEnd={f1_m['lead_before_end_hours']}h) | "
            f"VAL F2 (May 29): Alert={f2_m['alert_timestamp']} (LeadEnd={f2_m['lead_before_end_hours']}h)"
        )

    (ART_DIR / "benchmark_summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark summary to {ART_DIR / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()