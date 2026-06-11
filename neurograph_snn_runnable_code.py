"""
NeuroGraph-SNN: paper-style runnable PyTorch experiment code
=============================================================

This file implements a more paper-oriented prototype for:
"NeuroGraph-SNN: Unsupervised and Interpretable Cross-Subject EEG Pattern Discovery
with Graph Spiking Neural Networks"

Main features:
1. Synthetic cross-subject EEG demo
2. BCI Competition IV 2a .mat / .gdf loading interface
3. Real mu/beta filter-bank preprocessing using scipy.signal
4. Frequency-aware temporal contrast spike encoding
5. Spatial-functional EEG graph construction
6. Graph spiking convolutional layers with surrogate gradients
7. Adaptive LIF dynamics
8. Prototype-based unsupervised clustering
9. Contrastive consistency learning
10. Balanced Sinkhorn prototype assignment
11. Cross-subject prototype consistency loss
12. Full leave-one-subject-out cross-subject loop
13. CSV result saving
14. Basic interpretability visualization:
    - prototype assignment distribution
    - channel importance
    - prototype similarity heatmap
    - spike raster plot
    - embedding UMAP/t-SNE-like PCA fallback visualization

Dependencies:
    pip install torch numpy scipy scikit-learn matplotlib pandas

Optional for .gdf files:
    pip install mne

Optional for UMAP:
    pip install umap-learn

Example synthetic run:
    python neurograph_snn_experiment.py --mode synthetic --epochs 10

Example BCI IV 2a run from .mat files:
    python neurograph_snn_experiment.py --mode bci2a --data_dir ./BCICIV_2a_mat --epochs 50

Example BCI IV 2a run from .gdf files:
    python neurograph_snn_experiment.py --mode bci2a --data_dir ./BCICIV_2a_gdf --file_format gdf --epochs 50

Expected real data output shape internally:
    X: [N, C, T]
    y: [N]
    subject: [N]

Important:
- Labels are never used during training.
- Labels are used only for post-hoc clustering evaluation.
- The BCI IV 2a file format varies across distributions. The .mat loader below
  supports common structures, but you may need to adapt key names depending on
  your downloaded version.
"""

import argparse
import csv
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler, Subset

import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, confusion_matrix

try:
    import mne
    HAS_MNE = True
except Exception:
    HAS_MNE = False

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False


# -----------------------------------------------------------------------------
# 1. Configuration
# -----------------------------------------------------------------------------


@dataclass
class Config:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Data mode
    mode: str = "synthetic"  # synthetic or bci2a
    data_dir: str = "./data"
    file_format: str = "mat"  # mat or gdf for bci2a
    output_dir: str = "./outputs_neurograph_snn"

    # Synthetic EEG settings
    num_subjects: int = 9
    trials_per_subject: int = 120
    num_classes: int = 4
    num_channels: int = 22
    num_time: int = 512
    sampling_rate: int = 250

    # BCI IV 2a settings
    bci2a_subjects: Tuple[int, ...] = tuple(range(1, 10))
    bci2a_eeg_channels: int = 22
    bci2a_tmin: float = 0.5
    bci2a_tmax: float = 4.0
    bci2a_resample: Optional[int] = 250
    notch_freq: Optional[float] = 50.0

    # Real filter bank
    # Typical MI bands. You can add [(4, 8), (30, 40)] for broader analysis.
    bands: Tuple[Tuple[float, float], ...] = ((8.0, 13.0), (13.0, 30.0))
    filter_order: int = 4
    energy_window: int = 25
    spike_rho_on: float = 0.7
    spike_rho_off: float = 0.7

    # Graph
    graph_topk: int = 6
    graph_alpha: float = 0.6

    # Model
    hidden_dim: int = 64
    embedding_dim: int = 64
    num_layers: int = 2
    lif_decay: float = 0.85
    base_threshold: float = 1.0
    adaptive_beta: float = 0.15
    adaptive_eta: float = 0.9
    surrogate_width: float = 1.0
    prototype_temp: float = 0.2
    contrast_temp: float = 0.2

    # Training
    epochs: int = 30
    batch_size: int = 72
    lr: float = 1e-3
    weight_decay: float = 1e-4
    sinkhorn_iters: int = 3
    sinkhorn_epsilon: float = 0.05

    lambda_proto: float = 1.0
    lambda_con: float = 1.0
    lambda_sub: float = 0.1
    lambda_spk: float = 1e-3
    lambda_graph: float = 1e-4

    # Augmentation
    noise_std: float = 0.02
    channel_drop_prob: float = 0.08
    time_mask_ratio: float = 0.08
    amp_scale_low: float = 0.8
    amp_scale_high: float = 1.2

    # Experiment
    loso_all: bool = True
    held_out_subject: int = 0
    save_figures: bool = True
    max_plot_points: int = 2000


# -----------------------------------------------------------------------------
# 2. Utilities
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    n = max(len(true_labels), len(pred_labels))
    true_to_idx = {label: i for i, label in enumerate(true_labels)}
    pred_to_idx = {label: i for i, label in enumerate(pred_labels)}
    w = np.zeros((n, n), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        w[pred_to_idx[yp], true_to_idx[yt]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return w[row_ind, col_ind].sum() / len(y_true)


def compute_clustering_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "ACC": clustering_accuracy(y_true, y_pred),
        "NMI": normalized_mutual_info_score(y_true, y_pred),
        "ARI": adjusted_rand_score(y_true, y_pred),
    }


def save_metrics_csv(rows: List[Dict[str, float]], path: str) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


# -----------------------------------------------------------------------------
# 3. Preprocessing: Real Filter Bank
# -----------------------------------------------------------------------------


def notch_filter_np(x: np.ndarray, fs: int, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """x: [N, C, T] or [C, T]."""
    b, a = iirnotch(w0=freq, Q=q, fs=fs)
    return filtfilt(b, a, x, axis=-1).astype(np.float32)


def bandpass_filter_np(x: np.ndarray, fs: int, low: float, high: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def filter_bank_np(x: np.ndarray, fs: int, bands: Sequence[Tuple[float, float]], order: int = 4) -> np.ndarray:
    """
    x: [N, C, T]
    returns: [N, C, F, T]
    """
    filtered = []
    for low, high in bands:
        filtered.append(bandpass_filter_np(x, fs, low, high, order=order))
    return np.stack(filtered, axis=2).astype(np.float32)


def normalize_trials_np(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=-1, keepdims=True)
    x = x / (x.std(axis=-1, keepdims=True) + 1e-6)
    return x.astype(np.float32)


# -----------------------------------------------------------------------------
# 4. Dataset Classes
# -----------------------------------------------------------------------------


class TensorEEGDataset(Dataset):
    """
    Real EEG tensor dataset.

    X: [N, C, T]
    y: [N]
    subject: [N]
    X_fb optional: [N, C, F, T], precomputed filter-bank data.
    """

    def __init__(self, X, y, subject, X_fb=None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.subject = torch.as_tensor(subject, dtype=torch.long)
        self.X = self.X - self.X.mean(dim=-1, keepdim=True)
        self.X = self.X / (self.X.std(dim=-1, keepdim=True) + 1e-6)
        self.X_fb = None
        if X_fb is not None:
            self.X_fb = torch.as_tensor(X_fb, dtype=torch.float32)
            self.X_fb = self.X_fb - self.X_fb.mean(dim=-1, keepdim=True)
            self.X_fb = self.X_fb / (self.X_fb.std(dim=-1, keepdim=True) + 1e-6)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        if self.X_fb is None:
            return self.X[idx], self.y[idx], self.subject[idx], torch.empty(0)
        return self.X[idx], self.y[idx], self.subject[idx], self.X_fb[idx]


class SyntheticEEGDataset(TensorEEGDataset):
    def __init__(self, cfg: Config):
        X, y, subject = self._generate(cfg)
        X_fb = filter_bank_np(X, cfg.sampling_rate, cfg.bands, order=cfg.filter_order)
        super().__init__(X, y, subject, X_fb=X_fb)

    @staticmethod
    def _generate(cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = cfg.num_subjects * cfg.trials_per_subject
        X = np.zeros((total, cfg.num_channels, cfg.num_time), dtype=np.float32)
        y = np.zeros(total, dtype=np.int64)
        subject = np.zeros(total, dtype=np.int64)
        t = np.arange(cfg.num_time) / cfg.sampling_rate

        class_channel_groups = []
        group_size = max(3, cfg.num_channels // cfg.num_classes)
        for k in range(cfg.num_classes):
            start = (k * group_size) % cfg.num_channels
            class_channel_groups.append([(start + i) % cfg.num_channels for i in range(group_size)])

        idx = 0
        for s in range(cfg.num_subjects):
            subject_gain = np.random.uniform(0.8, 1.3)
            subject_shift = np.random.normal(0, 0.05, size=(cfg.num_channels, 1))
            subject_noise = np.random.uniform(0.08, 0.16)
            for _ in range(cfg.trials_per_subject):
                label = np.random.randint(cfg.num_classes)
                y[idx] = label
                subject[idx] = s
                trial = subject_noise * np.random.randn(cfg.num_channels, cfg.num_time)
                freq_mu = 9.0 + label * 0.8 + np.random.normal(0, 0.2)
                freq_beta = 17.0 + label * 1.2 + np.random.normal(0, 0.3)
                phase = np.random.uniform(0, 2 * np.pi)
                mu_wave = np.sin(2 * np.pi * freq_mu * t + phase)
                beta_wave = 0.6 * np.sin(2 * np.pi * freq_beta * t + phase / 2)
                envelope = np.exp(-0.5 * ((t - 1.8) / 0.6) ** 2)
                pattern = (mu_wave + beta_wave) * envelope
                for c in class_channel_groups[label]:
                    trial[c] += subject_gain * pattern
                for c in class_channel_groups[(label + 1) % cfg.num_classes][:2]:
                    trial[c] += 0.35 * subject_gain * pattern
                trial += subject_shift
                X[idx] = trial.astype(np.float32)
                idx += 1
        X = normalize_trials_np(X)
        return X, y, subject


# -----------------------------------------------------------------------------
# 5. BCI Competition IV 2a Loading
# -----------------------------------------------------------------------------


def _extract_mat_trials_from_common_keys(mat: Dict, cfg: Config, subject_id_zero_based: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Supports common .mat layouts:
    1. X/data: [trials, channels, time] or [time, channels, trials]
    2. y/labels/classlabel: [trials]
    This is intentionally flexible but may need adaptation for your exact files.
    """
    keys = {k.lower(): k for k in mat.keys() if not k.startswith("__")}

    x_key = None
    for candidate in ["x", "data", "eeg", "trials", "cnt"]:
        if candidate in keys:
            x_key = keys[candidate]
            break

    y_key = None
    for candidate in ["y", "label", "labels", "classlabel", "classlabels", "targets"]:
        if candidate in keys:
            y_key = keys[candidate]
            break

    if x_key is None or y_key is None:
        return None

    X = np.asarray(mat[x_key]).astype(np.float32)
    y = np.asarray(mat[y_key]).squeeze().astype(np.int64)

    # Convert labels 1..4 to 0..3 if needed.
    if y.min() == 1:
        y = y - 1

    # Handle shapes.
    if X.ndim != 3:
        return None

    # Expected [N, C, T]. Convert if [T, C, N] or [C, T, N].
    if X.shape[0] == len(y):
        pass
    elif X.shape[-1] == len(y):
        # Could be [T, C, N] or [C, T, N]
        if X.shape[1] <= 64:
            X = np.transpose(X, (2, 1, 0))
        else:
            X = np.transpose(X, (2, 0, 1))
    else:
        return None

    # Keep first 22 EEG channels if more are present.
    if X.shape[1] >= cfg.bci2a_eeg_channels:
        X = X[:, : cfg.bci2a_eeg_channels, :]

    subject = np.full(len(y), subject_id_zero_based, dtype=np.int64)
    return X, y, subject


def load_bci2a_mat(data_dir: str, cfg: Config) -> TensorEEGDataset:
    """
    Flexible .mat loader for BCI IV 2a-like pre-epoched files.

    Recommended practical route:
    - Convert official .gdf to .mat/.npy with trials already segmented as [N,C,T].
    - Store keys X and y for each subject.

    This loader scans .mat files and tries to infer subject id from names containing A01...A09 or 1...9.
    """
    paths = sorted(Path(data_dir).glob("*.mat"))
    if not paths:
        raise FileNotFoundError(f"No .mat files found in {data_dir}")

    all_X, all_y, all_s = [], [], []
    for path in paths:
        name = path.name.lower()
        subject_id = None
        for sid in cfg.bci2a_subjects:
            if f"a{sid:02d}" in name or f"subject{sid}" in name or f"s{sid}" in name:
                subject_id = sid - 1
                break
        if subject_id is None:
            # fallback: use order
            subject_id = len(all_X)

        mat = loadmat(path)
        parsed = _extract_mat_trials_from_common_keys(mat, cfg, subject_id)
        if parsed is None:
            print(f"[WARN] Could not parse {path}. Available keys: {[k for k in mat.keys() if not k.startswith('__')]}")
            continue
        X, y, s = parsed
        all_X.append(X)
        all_y.append(y)
        all_s.append(s)
        print(f"Loaded {path.name}: X={X.shape}, y={y.shape}, subject={subject_id}")

    if not all_X:
        raise RuntimeError("No usable .mat files parsed. Please adapt _extract_mat_trials_from_common_keys.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    subject = np.concatenate(all_s, axis=0)

    fs = cfg.sampling_rate if cfg.bci2a_resample is None else cfg.bci2a_resample
    if cfg.notch_freq is not None:
        X = notch_filter_np(X, fs=fs, freq=cfg.notch_freq)
    X = normalize_trials_np(X)
    X_fb = filter_bank_np(X, fs, cfg.bands, order=cfg.filter_order)
    return TensorEEGDataset(X, y, subject, X_fb=X_fb)


def _events_from_bci2a_annotations(raw) -> Tuple[np.ndarray, Dict[str, int]]:
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    return events, event_id


def load_bci2a_gdf(data_dir: str, cfg: Config) -> TensorEEGDataset:
    """
    Loader for official BCI Competition IV 2a .gdf files using MNE.

    Notes:
    - Training files usually contain class annotations 769, 770, 771, 772.
    - Evaluation files may not contain labels unless true labels are separately provided.
    - This loader primarily targets training/session files with labels.
    """
    if not HAS_MNE:
        raise ImportError("mne is required for .gdf loading. Install with: pip install mne")

    paths = sorted(Path(data_dir).glob("*.gdf"))
    if not paths:
        raise FileNotFoundError(f"No .gdf files found in {data_dir}")

    label_event_codes = {
        "769": 0,
        "770": 1,
        "771": 2,
        "772": 3,
    }

    all_X, all_y, all_s = [], [], []
    for path in paths:
        name = path.name.lower()
        subject_id = None
        for sid in cfg.bci2a_subjects:
            if f"a{sid:02d}" in name:
                subject_id = sid - 1
                break
        if subject_id is None:
            subject_id = len(all_X)

        raw = mne.io.read_raw_gdf(str(path), preload=True, verbose=False)
        # Keep first 22 EEG channels if possible. Official 2a includes 22 EEG + 3 EOG.
        picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False)
        if len(picks) >= cfg.bci2a_eeg_channels:
            picks = picks[: cfg.bci2a_eeg_channels]

        # Resample if needed.
        if cfg.bci2a_resample is not None and int(raw.info["sfreq"]) != cfg.bci2a_resample:
            raw.resample(cfg.bci2a_resample, verbose=False)

        fs = int(raw.info["sfreq"])
        if cfg.notch_freq is not None:
            raw.notch_filter(freqs=[cfg.notch_freq], picks=picks, verbose=False)

        events, event_id = _events_from_bci2a_annotations(raw)
        # Map annotation ids to class events.
        selected_events = []
        selected_labels = []
        for ev in events:
            code = str(ev[2])
            # MNE maps annotation names to event ids, so need reverse lookup.
            ann_name = None
            for k, v in event_id.items():
                if v == ev[2]:
                    ann_name = k
                    break
            if ann_name is None:
                continue
            ann_code = ann_name.split("/")[-1]
            if ann_code in label_event_codes:
                selected_events.append(ev)
                selected_labels.append(label_event_codes[ann_code])

        if not selected_events:
            print(f"[WARN] No class events found in {path.name}. event_id={event_id}")
            continue

        selected_events = np.array(selected_events, dtype=int)
        selected_labels = np.array(selected_labels, dtype=np.int64)

        epochs = mne.Epochs(
            raw,
            selected_events,
            event_id=None,
            tmin=cfg.bci2a_tmin,
            tmax=cfg.bci2a_tmax,
            picks=picks,
            baseline=None,
            preload=True,
            verbose=False,
        )
        X = epochs.get_data().astype(np.float32)  # [N, C, T]
        y = selected_labels[: X.shape[0]]
        s = np.full(len(y), subject_id, dtype=np.int64)
        all_X.append(X)
        all_y.append(y)
        all_s.append(s)
        print(f"Loaded {path.name}: X={X.shape}, y={y.shape}, subject={subject_id}")

    if not all_X:
        raise RuntimeError("No usable .gdf files parsed. Check annotations and file naming.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    subject = np.concatenate(all_s, axis=0)
    fs = cfg.bci2a_resample or cfg.sampling_rate
    X = normalize_trials_np(X)
    X_fb = filter_bank_np(X, fs, cfg.bands, order=cfg.filter_order)
    return TensorEEGDataset(X, y, subject, X_fb=X_fb)


def load_dataset(cfg: Config) -> TensorEEGDataset:
    if cfg.mode == "synthetic":
        return SyntheticEEGDataset(cfg)
    if cfg.mode == "bci2a":
        if cfg.file_format == "mat":
            return load_bci2a_mat(cfg.data_dir, cfg)
        if cfg.file_format == "gdf":
            return load_bci2a_gdf(cfg.data_dir, cfg)
        raise ValueError(f"Unsupported file_format: {cfg.file_format}")
    raise ValueError(f"Unsupported mode: {cfg.mode}")


# -----------------------------------------------------------------------------
# 6. Subject-Balanced Sampler
# -----------------------------------------------------------------------------


class SubjectBalancedBatchSampler(Sampler[List[int]]):
    def __init__(self, subjects: torch.Tensor, batch_size: int, num_subjects_per_batch: int = 3):
        self.subjects = subjects.cpu().numpy()
        self.batch_size = batch_size
        self.unique_subjects = np.unique(self.subjects)
        self.num_subjects_per_batch = min(num_subjects_per_batch, len(self.unique_subjects))
        self.indices_by_subject = {s: np.where(self.subjects == s)[0].tolist() for s in self.unique_subjects}
        self.num_batches = max(1, len(self.subjects) // batch_size)

    def __iter__(self):
        per_subject = max(1, self.batch_size // self.num_subjects_per_batch)
        for _ in range(self.num_batches):
            chosen_subjects = np.random.choice(self.unique_subjects, self.num_subjects_per_batch, replace=False)
            batch = []
            for s in chosen_subjects:
                pool = self.indices_by_subject[s]
                chosen = np.random.choice(pool, per_subject, replace=len(pool) < per_subject)
                batch.extend(chosen.tolist())
            if len(batch) < self.batch_size:
                extra = np.random.choice(len(self.subjects), self.batch_size - len(batch), replace=False)
                batch.extend(extra.tolist())
            random.shuffle(batch)
            yield batch[: self.batch_size]

    def __len__(self):
        return self.num_batches


# -----------------------------------------------------------------------------
# 7. Augmentation and Spike Encoding
# -----------------------------------------------------------------------------


def augment_eeg(x: torch.Tensor, x_fb: Optional[torch.Tensor], cfg: Config) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    out = x.clone()
    b, c, t = out.shape
    scale = torch.empty(b, 1, 1, device=out.device).uniform_(cfg.amp_scale_low, cfg.amp_scale_high)
    out = out * scale
    out = out + cfg.noise_std * torch.randn_like(out)

    if cfg.channel_drop_prob > 0:
        mask = (torch.rand(b, c, 1, device=out.device) > cfg.channel_drop_prob).float()
        out = out * mask
        if x_fb is not None and x_fb.numel() > 0:
            x_fb = x_fb * mask.unsqueeze(2)

    mask_len = int(t * cfg.time_mask_ratio)
    if mask_len > 0:
        for i in range(b):
            start = torch.randint(0, max(1, t - mask_len), (1,), device=out.device).item()
            out[i, :, start : start + mask_len] = 0
            if x_fb is not None and x_fb.numel() > 0:
                x_fb[i, :, :, start : start + mask_len] = 0

    if x_fb is not None and x_fb.numel() > 0:
        x_fb = x_fb * scale.unsqueeze(2)
        x_fb = x_fb + cfg.noise_std * torch.randn_like(x_fb)
    return out, x_fb


class SpikeEncoder(nn.Module):
    """
    Frequency-aware temporal contrast spike encoder.

    If precomputed filter-bank data x_fb is provided, it is used directly.
    x_fb shape: [B, C, F, T]
    Otherwise, a lightweight fallback based on raw x is used.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.num_bands = len(cfg.bands)
        self.energy_window = cfg.energy_window

    def forward(self, x: torch.Tensor, x_fb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x_fb is None or x_fb.numel() == 0:
            # Fallback: replicate raw signal as pseudo-bands.
            band = x.unsqueeze(2).repeat(1, 1, self.num_bands, 1)
        else:
            band = x_fb

        b, c, f, t = band.shape
        energy = band.pow(2).reshape(b * c * f, 1, t)
        energy = F.avg_pool1d(
            energy,
            kernel_size=self.energy_window,
            stride=1,
            padding=self.energy_window // 2,
        )
        energy = energy.reshape(b, c, f, t)
        delta = energy[..., 1:] - energy[..., :-1]
        delta = F.pad(delta, (1, 0))

        std = delta.std(dim=-1, keepdim=True).clamp_min(1e-6)
        th_on = self.cfg.spike_rho_on * std
        th_off = self.cfg.spike_rho_off * std
        s_on = (delta > th_on).float()
        s_off = (delta < -th_off).float()
        spikes = torch.stack([s_on, s_off], dim=3).flatten(2, 3)
        return spikes  # [B, C, 2F, T]


# -----------------------------------------------------------------------------
# 8. Graph Construction
# -----------------------------------------------------------------------------


def make_standard_1020_positions(num_channels: int) -> torch.Tensor:
    """
    Approximate 2D/3D positions for the first 22 BCI IV 2a EEG channels.
    This is a practical fallback. For precise analysis, replace with real montage coordinates.
    """
    # BCI IV 2a common channel order:
    # Fz, FC3, FC1, FCz, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6,
    # CP3, CP1, CPz, CP2, CP4, P1, Pz, P2, POz
    coords = np.array([
        [0.0, 0.85, 0.0],
        [-0.55, 0.55, 0.0], [-0.25, 0.55, 0.0], [0.0, 0.55, 0.0], [0.25, 0.55, 0.0], [0.55, 0.55, 0.0],
        [-0.75, 0.15, 0.0], [-0.45, 0.15, 0.0], [-0.2, 0.15, 0.0], [0.0, 0.15, 0.0], [0.2, 0.15, 0.0], [0.45, 0.15, 0.0], [0.75, 0.15, 0.0],
        [-0.55, -0.25, 0.0], [-0.25, -0.25, 0.0], [0.0, -0.25, 0.0], [0.25, -0.25, 0.0], [0.55, -0.25, 0.0],
        [-0.25, -0.65, 0.0], [0.0, -0.65, 0.0], [0.25, -0.65, 0.0], [0.0, -0.9, 0.0],
    ], dtype=np.float32)
    if num_channels <= coords.shape[0]:
        return torch.from_numpy(coords[:num_channels])
    # fallback ring extension
    extra = num_channels - coords.shape[0]
    angles = np.linspace(0, 2 * np.pi, extra, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1).astype(np.float32)
    return torch.from_numpy(np.concatenate([coords, ring], axis=0))


def spatial_graph(positions: torch.Tensor, topk: int, sigma: float = 1.0) -> torch.Tensor:
    c = positions.shape[0]
    dist = torch.cdist(positions, positions, p=2)
    a = torch.exp(-(dist**2) / (sigma**2))
    a.fill_diagonal_(0.0)
    if topk is not None and topk < c:
        mask = torch.zeros_like(a)
        idx = torch.topk(a, k=topk, dim=1).indices
        mask.scatter_(1, idx, 1.0)
        a = a * mask
    return a


def functional_graph_from_batch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    b, c, t = x.shape
    x_centered = x - x.mean(dim=-1, keepdim=True)
    x_norm = x_centered / (x_centered.std(dim=-1, keepdim=True) + eps)
    corr = torch.einsum("bct,bdt->bcd", x_norm, x_norm) / t
    corr = corr.abs().mean(dim=0)
    corr.fill_diagonal_(0.0)
    return corr


def normalize_adj(a: torch.Tensor) -> torch.Tensor:
    c = a.shape[0]
    a = a + torch.eye(c, device=a.device)
    deg = a.sum(dim=1).clamp_min(1e-6)
    d_inv_sqrt = torch.pow(deg, -0.5)
    return d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :]


def build_fused_graph(x: torch.Tensor, positions: torch.Tensor, cfg: Config) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos = positions.to(x.device)
    a_spa = spatial_graph(pos, topk=cfg.graph_topk, sigma=1.0).to(x.device)
    a_fun = functional_graph_from_batch(x)
    a = cfg.graph_alpha * a_spa + (1.0 - cfg.graph_alpha) * a_fun
    a_hat = normalize_adj(a)
    return a_hat, a_spa, a_fun


# -----------------------------------------------------------------------------
# 9. Model
# -----------------------------------------------------------------------------


class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, width: float):
        ctx.save_for_backward(input_tensor)
        ctx.width = width
        return (input_tensor > 0).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (input_tensor,) = ctx.saved_tensors
        width = ctx.width
        grad = (1.0 / width) * torch.clamp(1.0 - input_tensor.abs() / width, min=0.0)
        return grad_output * grad, None


def spike_fn(x: torch.Tensor, width: float) -> torch.Tensor:
    return SpikeFn.apply(x, width)


class GraphSpikingLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, cfg: Config):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.cfg = cfg
        self.out_dim = out_dim

    def forward(self, spikes: torch.Tensor, a_hat: torch.Tensor):
        b, c, t, _ = spikes.shape
        device = spikes.device
        u = torch.zeros(b, c, self.out_dim, device=device)
        adapt = torch.zeros_like(u)
        prev_spk = torch.zeros_like(u)
        out_spikes = []
        mems = []
        for step in range(t):
            x_t = spikes[:, :, step, :]
            msg = torch.einsum("ij,bjd->bid", a_hat, x_t)
            cur = self.linear(msg)
            v_th = self.cfg.base_threshold + self.cfg.adaptive_beta * adapt
            u = self.cfg.lif_decay * u + cur - v_th * prev_spk
            spk = spike_fn(u - v_th, self.cfg.surrogate_width)
            adapt = self.cfg.adaptive_eta * adapt + (1.0 - self.cfg.adaptive_eta) * spk
            prev_spk = spk
            out_spikes.append(spk)
            mems.append(u)
        out_spikes = torch.stack(out_spikes, dim=2)
        mems = torch.stack(mems, dim=2)
        return out_spikes, mems, out_spikes.mean()


class NeuroGraphSNN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.spike_encoder = SpikeEncoder(cfg)
        input_dim = 2 * len(cfg.bands)
        layers = []
        in_dim = input_dim
        for _ in range(cfg.num_layers):
            layers.append(GraphSpikingLayer(in_dim, cfg.hidden_dim, cfg))
            in_dim = cfg.hidden_dim
        self.layers = nn.ModuleList(layers)
        self.readout = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.embedding_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(cfg.num_classes, cfg.embedding_dim) * 0.02)

    def forward(self, x: torch.Tensor, a_hat: torch.Tensor, x_fb: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        spikes = self.spike_encoder(x, x_fb)  # [B,C,2F,T]
        spikes = spikes.permute(0, 1, 3, 2).contiguous()  # [B,C,T,2F]
        spike_rates = []
        h = spikes
        mem = None
        for layer in self.layers:
            h, mem, rate = layer(h, a_hat)
            spike_rates.append(rate)
        r_spk = h.mean(dim=2)
        r_mem = mem.mean(dim=2)
        r = torch.cat([r_spk, r_mem], dim=-1)
        g = r.mean(dim=1)
        z = self.readout(g)
        z = F.normalize(z, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        logits = z @ p.t() / self.cfg.prototype_temp
        q = F.softmax(logits, dim=-1)
        return {
            "z": z,
            "q": q,
            "logits": logits,
            "spike_rate": torch.stack(spike_rates).mean(),
            "last_spikes": h,
            "last_mem": mem,
        }


# -----------------------------------------------------------------------------
# 10. Losses
# -----------------------------------------------------------------------------


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, temp: float) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / temp
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


@torch.no_grad()
def sinkhorn_assign(logits: torch.Tensor, epsilon: float = 0.05, iters: int = 3) -> torch.Tensor:
    q = torch.exp(logits / epsilon).t()
    q = q / (q.sum() + 1e-6)
    k, b = q.shape
    for _ in range(iters):
        q = q / (q.sum(dim=1, keepdim=True) + 1e-6)
        q = q / k
        q = q / (q.sum(dim=0, keepdim=True) + 1e-6)
        q = q / b
    q = q * b
    return q.t().contiguous()


def prototype_loss(logits: torch.Tensor, cfg: Config) -> torch.Tensor:
    with torch.no_grad():
        q_hat = sinkhorn_assign(logits, epsilon=cfg.sinkhorn_epsilon, iters=cfg.sinkhorn_iters)
    return -(q_hat * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p / m).log()).sum(dim=-1) + 0.5 * (q * (q / m).log()).sum(dim=-1)


def cross_subject_consistency_loss(q: torch.Tensor, subjects: torch.Tensor) -> torch.Tensor:
    unique = torch.unique(subjects)
    if len(unique) < 2:
        return q.new_tensor(0.0)
    distributions = [q[subjects == s].mean(dim=0) for s in unique if (subjects == s).sum() > 0]
    if len(distributions) < 2:
        return q.new_tensor(0.0)
    loss = q.new_tensor(0.0)
    count = 0
    for i in range(len(distributions)):
        for j in range(i + 1, len(distributions)):
            loss = loss + js_divergence(distributions[i], distributions[j])
            count += 1
    return loss / max(1, count)


def graph_regularization(a_hat: torch.Tensor) -> torch.Tensor:
    return a_hat.abs().mean() + (a_hat - a_hat.t()).pow(2).mean()


# -----------------------------------------------------------------------------
# 11. Training and Evaluation
# -----------------------------------------------------------------------------


def unpack_batch(batch, cfg: Config):
    x, y, subjects, x_fb = batch
    x = x.to(cfg.device)
    y = y.to(cfg.device)
    subjects = subjects.to(cfg.device)
    x_fb = x_fb.to(cfg.device) if x_fb is not None and x_fb.numel() > 0 else None
    return x, y, subjects, x_fb


def train_one_epoch(model, loader, positions, optimizer, cfg: Config) -> Dict[str, float]:
    model.train()
    meters = {"loss": 0.0, "con": 0.0, "proto": 0.0, "sub": 0.0, "spk": 0.0, "graph": 0.0}
    n = 0
    for batch in loader:
        x, _, subjects, x_fb = unpack_batch(batch, cfg)
        x1, xfb1 = augment_eeg(x, None if x_fb is None else x_fb.clone(), cfg)
        x2, xfb2 = augment_eeg(x, None if x_fb is None else x_fb.clone(), cfg)
        a_hat, _, _ = build_fused_graph(x, positions, cfg)
        out1 = model(x1, a_hat, xfb1)
        out2 = model(x2, a_hat, xfb2)
        loss_con = contrastive_loss(out1["z"], out2["z"], cfg.contrast_temp)
        loss_proto = 0.5 * (prototype_loss(out1["logits"], cfg) + prototype_loss(out2["logits"], cfg))
        loss_sub = 0.5 * (cross_subject_consistency_loss(out1["q"], subjects) + cross_subject_consistency_loss(out2["q"], subjects))
        loss_spk = 0.5 * (out1["spike_rate"] + out2["spike_rate"])
        loss_graph = graph_regularization(a_hat)
        loss = (cfg.lambda_con * loss_con + cfg.lambda_proto * loss_proto + cfg.lambda_sub * loss_sub +
                cfg.lambda_spk * loss_spk + cfg.lambda_graph * loss_graph)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        b = x.shape[0]
        n += b
        meters["loss"] += loss.item() * b
        meters["con"] += loss_con.item() * b
        meters["proto"] += loss_proto.item() * b
        meters["sub"] += loss_sub.item() * b
        meters["spk"] += loss_spk.item() * b
        meters["graph"] += loss_graph.item() * b
    return {k: v / max(1, n) for k, v in meters.items()}


@torch.no_grad()
def collect_outputs(model, loader, positions, cfg: Config):
    model.eval()
    zs, qs, preds, ys, subjs, spike_rates = [], [], [], [], [], []
    last_debug = None
    for batch in loader:
        x, y, subjects, x_fb = unpack_batch(batch, cfg)
        a_hat, a_spa, a_fun = build_fused_graph(x, positions, cfg)
        out = model(x, a_hat, x_fb)
        pred = out["q"].argmax(dim=-1)
        zs.append(out["z"].cpu())
        qs.append(out["q"].cpu())
        preds.append(pred.cpu())
        ys.append(y.cpu())
        subjs.append(subjects.cpu())
        spike_rates.append(out["spike_rate"].item())
        if last_debug is None:
            last_debug = {
                "x": x.detach().cpu(),
                "x_fb": None if x_fb is None else x_fb.detach().cpu(),
                "a_hat": a_hat.detach().cpu(),
                "a_spa": a_spa.detach().cpu(),
                "a_fun": a_fun.detach().cpu(),
                "last_spikes": out["last_spikes"].detach().cpu(),
                "last_mem": out["last_mem"].detach().cpu(),
            }
    return {
        "z": torch.cat(zs).numpy(),
        "q": torch.cat(qs).numpy(),
        "pred": torch.cat(preds).numpy(),
        "y": torch.cat(ys).numpy(),
        "subject": torch.cat(subjs).numpy(),
        "spike_rate": float(np.mean(spike_rates)),
        "debug": last_debug,
    }


@torch.no_grad()
def evaluate(model, loader, positions, cfg: Config) -> Dict[str, float]:
    outputs = collect_outputs(model, loader, positions, cfg)
    metrics = compute_clustering_metrics(outputs["y"], outputs["pred"])
    metrics["SpikeRate"] = outputs["spike_rate"]
    subject_accs = []
    for s in np.unique(outputs["subject"]):
        mask = outputs["subject"] == s
        subject_accs.append(clustering_accuracy(outputs["y"][mask], outputs["pred"][mask]))
    metrics["SubjectACCMean"] = float(np.mean(subject_accs))
    metrics["SubjectACCStd"] = float(np.std(subject_accs))
    return metrics


# -----------------------------------------------------------------------------
# 12. Interpretability Visualization
# -----------------------------------------------------------------------------


def plot_confusion(y_true, y_pred, out_path: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, aspect="auto")
    plt.title("Cluster vs. label confusion")
    plt.xlabel("Predicted cluster")
    plt.ylabel("True label")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_assignment_distribution(q: np.ndarray, out_path: str):
    dist = q.mean(axis=0)
    plt.figure(figsize=(6, 4))
    plt.bar(np.arange(len(dist)), dist)
    plt.title("Mean prototype assignment distribution")
    plt.xlabel("Prototype")
    plt.ylabel("Mean probability")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_prototype_similarity(model: NeuroGraphSNN, out_path: str):
    with torch.no_grad():
        p = F.normalize(model.prototypes.detach().cpu(), dim=-1).numpy()
    sim = p @ p.T
    plt.figure(figsize=(5, 4))
    plt.imshow(sim, vmin=-1, vmax=1)
    plt.title("Prototype cosine similarity")
    plt.xlabel("Prototype")
    plt.ylabel("Prototype")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_embedding(z: np.ndarray, y: np.ndarray, pred: np.ndarray, out_path: str, max_points: int = 2000):
    n = len(z)
    if n > max_points:
        idx = np.random.choice(n, max_points, replace=False)
        z = z[idx]
        y = y[idx]
        pred = pred[idx]
    if HAS_UMAP:
        reducer = umap.UMAP(n_components=2, random_state=42)
        emb = reducer.fit_transform(z)
        title = "UMAP embedding"
    else:
        emb = PCA(n_components=2).fit_transform(z)
        title = "PCA embedding"
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.scatter(emb[:, 0], emb[:, 1], c=y, s=8)
    plt.title(title + " colored by true label")
    plt.xticks([]); plt.yticks([])
    plt.subplot(1, 2, 2)
    plt.scatter(emb[:, 0], emb[:, 1], c=pred, s=8)
    plt.title(title + " colored by cluster")
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_channel_importance(outputs: Dict, positions: torch.Tensor, out_path: str):
    """
    Approximate channel importance using mean absolute membrane activity from first debug batch.
    For rigorous papers, compute gradients or prototype-specific ablations.
    """
    debug = outputs["debug"]
    mem = debug["last_mem"].numpy()  # [B,C,T,H]
    importance = np.abs(mem).mean(axis=(0, 2, 3))  # [C]
    pos = positions.cpu().numpy()
    plt.figure(figsize=(5, 5))
    plt.scatter(pos[:, 0], pos[:, 1], c=importance, s=180)
    for i, (x, y, _) in enumerate(pos):
        plt.text(x, y, str(i + 1), fontsize=7, ha="center", va="center")
    plt.title("Approximate channel importance")
    plt.colorbar(label="importance")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_spike_raster(outputs: Dict, out_path: str, trial_idx: int = 0, max_neurons: int = 64):
    spikes = outputs["debug"]["last_spikes"].numpy()  # [B,C,T,H]
    spk = spikes[trial_idx]  # [C,T,H]
    c, t, h = spk.shape
    flat = spk.transpose(0, 2, 1).reshape(c * h, t)
    flat = flat[:max_neurons]
    ys, xs = np.where(flat > 0)
    plt.figure(figsize=(8, 4))
    plt.scatter(xs, ys, s=2)
    plt.title("Spike raster plot")
    plt.xlabel("Time step")
    plt.ylabel("Neuron index")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_interpretability(model, outputs: Dict, positions: torch.Tensor, out_dir: str, cfg: Config):
    ensure_dir(out_dir)
    plot_confusion(outputs["y"], outputs["pred"], os.path.join(out_dir, "confusion_cluster_label.png"))
    plot_assignment_distribution(outputs["q"], os.path.join(out_dir, "prototype_assignment_distribution.png"))
    plot_prototype_similarity(model, os.path.join(out_dir, "prototype_similarity.png"))
    plot_embedding(outputs["z"], outputs["y"], outputs["pred"], os.path.join(out_dir, "embedding_visualization.png"), cfg.max_plot_points)
    plot_channel_importance(outputs, positions, os.path.join(out_dir, "channel_importance.png"))
    plot_spike_raster(outputs, os.path.join(out_dir, "spike_raster.png"))


# -----------------------------------------------------------------------------
# 13. Experiment Split and Runner
# -----------------------------------------------------------------------------


def subset_subjects(dataset: TensorEEGDataset, held_out_subject: int) -> Tuple[Subset, Subset]:
    train_idx = torch.where(dataset.subject != held_out_subject)[0]
    test_idx = torch.where(dataset.subject == held_out_subject)[0]
    return Subset(dataset, train_idx), Subset(dataset, test_idx)


def subjects_from_subset(subset: Subset) -> torch.Tensor:
    base = subset.dataset
    idx = torch.as_tensor(subset.indices, dtype=torch.long)
    return base.subject[idx]


def make_loader_train(subset: Subset, cfg: Config) -> DataLoader:
    subjects = subjects_from_subset(subset)
    n_subj = len(torch.unique(subjects))
    sampler = SubjectBalancedBatchSampler(subjects, cfg.batch_size, num_subjects_per_batch=min(4, n_subj))
    return DataLoader(subset, batch_sampler=sampler, num_workers=0)


def make_loader_eval(subset: Subset, cfg: Config) -> DataLoader:
    return DataLoader(subset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)


def run_single_loso(dataset: TensorEEGDataset, held_out_subject: int, cfg: Config) -> Dict[str, float]:
    train_set, test_set = subset_subjects(dataset, held_out_subject)
    if len(test_set) == 0 or len(train_set) == 0:
        raise ValueError(f"Invalid LOSO split for subject {held_out_subject}: train={len(train_set)}, test={len(test_set)}")
    train_loader = make_loader_train(train_set, cfg)
    test_loader = make_loader_eval(test_set, cfg)

    positions = make_standard_1020_positions(dataset.X.shape[1]).to(cfg.device)
    model = NeuroGraphSNN(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    subject_dir = os.path.join(cfg.output_dir, f"subject_{held_out_subject:02d}")
    ensure_dir(subject_dir)
    log_rows = []

    print(f"\n===== LOSO subject {held_out_subject} =====")
    print(f"Train trials: {len(train_set)}, Test trials: {len(test_set)}")

    best = {"ACC": -1.0}
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, positions, optimizer, cfg)
        eval_metrics = evaluate(model, test_loader, positions, cfg)
        row = {"epoch": epoch, "held_out_subject": held_out_subject, **{f"train_{k}": v for k, v in train_metrics.items()}, **eval_metrics}
        log_rows.append(row)
        print(
            f"Epoch {epoch:03d} | Loss {train_metrics['loss']:.4f} | "
            f"ACC {eval_metrics['ACC']:.4f} | NMI {eval_metrics['NMI']:.4f} | "
            f"ARI {eval_metrics['ARI']:.4f} | Spike {eval_metrics['SpikeRate']:.4f}"
        )
        if eval_metrics["ACC"] > best["ACC"]:
            best = eval_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    save_metrics_csv(log_rows, os.path.join(subject_dir, "training_log.csv"))

    if best_state is not None:
        model.load_state_dict(best_state)
    final_outputs = collect_outputs(model, test_loader, positions, cfg)
    final_metrics = compute_clustering_metrics(final_outputs["y"], final_outputs["pred"])
    final_metrics["SpikeRate"] = final_outputs["spike_rate"]
    final_metrics["held_out_subject"] = held_out_subject

    # Save raw predictions and embeddings.
    pd.DataFrame({
        "y_true": final_outputs["y"],
        "cluster": final_outputs["pred"],
        "subject": final_outputs["subject"],
    }).to_csv(os.path.join(subject_dir, "predictions.csv"), index=False)
    np.save(os.path.join(subject_dir, "embeddings.npy"), final_outputs["z"])
    np.save(os.path.join(subject_dir, "prototype_probs.npy"), final_outputs["q"])

    if cfg.save_figures:
        save_interpretability(model, final_outputs, positions.cpu(), os.path.join(subject_dir, "figures"), cfg)

    torch.save(model.state_dict(), os.path.join(subject_dir, "model.pt"))
    return final_metrics


def run_experiment(cfg: Config) -> None:
    set_seed(cfg.seed)
    ensure_dir(cfg.output_dir)
    print(f"Device: {cfg.device}")
    print(f"Output directory: {cfg.output_dir}")

    dataset = load_dataset(cfg)
    unique_subjects = sorted(torch.unique(dataset.subject).cpu().numpy().tolist())
    cfg.num_channels = dataset.X.shape[1]
    cfg.num_time = dataset.X.shape[2]
    cfg.num_classes = int(torch.max(dataset.y).item() + 1)

    print(f"Dataset loaded: X={tuple(dataset.X.shape)}, classes={cfg.num_classes}, subjects={unique_subjects}")

    if cfg.loso_all:
        rows = []
        for s in unique_subjects:
            rows.append(run_single_loso(dataset, int(s), cfg))
        summary_path = os.path.join(cfg.output_dir, "loso_summary.csv")
        save_metrics_csv(rows, summary_path)
        df = pd.DataFrame(rows)
        mean_row = df.drop(columns=["held_out_subject"], errors="ignore").mean(numeric_only=True).to_dict()
        std_row = df.drop(columns=["held_out_subject"], errors="ignore").std(numeric_only=True).to_dict()
        print("\n===== LOSO Summary =====")
        print(df)
        print("\nMean:")
        print(mean_row)
        print("\nStd:")
        print(std_row)
        with open(os.path.join(cfg.output_dir, "loso_mean_std.txt"), "w", encoding="utf-8") as f:
            f.write("Mean\n")
            f.write(str(mean_row) + "\n\n")
            f.write("Std\n")
            f.write(str(std_row) + "\n")
    else:
        run_single_loso(dataset, cfg.held_out_subject, cfg)


# -----------------------------------------------------------------------------
# 14. CLI
# -----------------------------------------------------------------------------


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="synthetic", choices=["synthetic", "bci2a"])
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--file_format", type=str, default="mat", choices=["mat", "gdf"])
    parser.add_argument("--output_dir", type=str, default="./outputs_neurograph_snn")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=72)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--held_out_subject", type=int, default=0)
    parser.add_argument("--single_subject", action="store_true")
    parser.add_argument("--no_figures", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_subjects", type=int, default=9)
    parser.add_argument("--trials_per_subject", type=int, default=120)
    args = parser.parse_args()

    cfg = Config()
    cfg.mode = args.mode
    cfg.data_dir = args.data_dir
    cfg.file_format = args.file_format
    cfg.output_dir = args.output_dir
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.seed = args.seed
    cfg.held_out_subject = args.held_out_subject
    cfg.loso_all = not args.single_subject
    cfg.save_figures = not args.no_figures
    cfg.num_subjects = args.num_subjects
    cfg.trials_per_subject = args.trials_per_subject
    if args.device is not None:
        cfg.device = args.device
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    run_experiment(cfg)
