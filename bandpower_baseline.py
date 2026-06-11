import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from save_wavelet_trial_maps import load_trials
from train_dynamic_spiking_brain_graph_smooth import (
    bci2a_22_channel_coords,
    clustering_acc,
    cross_session_split,
    format_subject_id,
    parse_subject_arg,
)


DEFAULT_CHANNELS = "C3,C4,CP3,CP4,Cz,CPz"
DEFAULT_BANDS = "8-13,13-20,20-30"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Classical bandpower baseline for BCI2a: ROI log-bandpower + "
            "lateralization, evaluated with Logistic Regression and KMeans."
        )
    )
    parser.add_argument("--data_mode", type=str, default="auto", choices=["auto", "npy", "bci2a"])
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--file_format", type=str, default="auto", choices=["auto", "mat", "gdf"])
    parser.add_argument("--x_path", type=str, default="")
    parser.add_argument("--y_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./outputs_bandpower_baseline")

    parser.add_argument("--num_channels", type=int, default=22)
    parser.add_argument("--orig_sfreq", type=float, default=None)
    parser.add_argument("--target_sfreq", type=float, default=250.0)
    parser.add_argument("--use_avg_ref", action="store_true")
    parser.add_argument("--notch_freq", type=float, default=None)
    parser.add_argument("--bandpass_low", type=float, default=8.0)
    parser.add_argument("--bandpass_high", type=float, default=30.0)
    parser.add_argument("--trial_wise_norm", action="store_true")
    parser.add_argument("--normalize_window", action="store_true")
    parser.add_argument("--tmin", type=float, default=1.0)
    parser.add_argument("--tmax", type=float, default=4.0)

    parser.add_argument("--channels", type=str, default=DEFAULT_CHANNELS)
    parser.add_argument("--bands", type=str, default=DEFAULT_BANDS)
    parser.add_argument("--temporal_windows", type=str, default="full", help="Comma-separated windows like full or 1.0-2.5,2.5-4.0.")
    parser.add_argument("--use_lateralization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run_all_subjects", action="store_true")
    parser.add_argument("--test_subject", type=str, default="A01")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_bands(spec: str) -> List[Tuple[float, float]]:
    bands = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.replace(":", "-").split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid band spec: {token}")
        low, high = float(parts[0]), float(parts[1])
        if not low < high:
            raise ValueError(f"Invalid band range: {token}")
        bands.append((low, high))
    if not bands:
        raise ValueError("No bands selected.")
    return bands


def parse_windows(spec: str, tmin: float, tmax: float) -> List[Tuple[float, float]]:
    value = spec.strip().lower()
    if value in ("", "full", "all"):
        return [(float(tmin), float(tmax))]
    windows = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.replace(":", "-").split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid temporal window: {token}")
        start, end = float(parts[0]), float(parts[1])
        if not start < end:
            raise ValueError(f"Invalid temporal window: {token}")
        windows.append((start, end))
    if not windows:
        raise ValueError("No temporal windows selected.")
    return windows


def parse_channels(spec: str, num_channels: int) -> List[Tuple[int, str]]:
    names, _ = bci2a_22_channel_coords()
    name_to_idx = {name.upper(): idx for idx, name in enumerate(names)}
    selected = []
    for token in spec.split(","):
        value = token.strip()
        if not value:
            continue
        upper = value.upper()
        if upper in name_to_idx:
            idx = name_to_idx[upper]
            if idx < num_channels:
                selected.append((idx, names[idx]))
            continue
        if value.isdigit():
            idx = int(value)
            if not 0 <= idx < num_channels:
                raise ValueError(f"Channel index out of range: {idx}")
            selected.append((idx, names[idx] if idx < len(names) else f"ch{idx:02d}"))
            continue
        raise ValueError(f"Unknown channel: {value}")
    if not selected:
        raise ValueError("No channels selected.")
    return selected


def window_to_samples(window: Tuple[float, float], tmin: float, sfreq: float, length: int) -> Tuple[int, int]:
    start_s, end_s = window
    start = int(round((start_s - tmin) * sfreq))
    end = int(round((end_s - tmin) * sfreq))
    start = max(0, min(start, length - 1))
    end = max(start + 1, min(end, length))
    return start, end


def log_bandpower(segment: np.ndarray, sfreq: float, bands: List[Tuple[float, float]]) -> np.ndarray:
    # segment: [T, C, Lw]
    length = segment.shape[-1]
    if length < 2:
        return np.zeros((segment.shape[0], segment.shape[1], len(bands)), dtype=np.float32)
    window = np.hanning(length).astype(np.float32)
    fft = np.fft.rfft(segment * window[None, None, :], axis=-1)
    power = (fft.real ** 2 + fft.imag ** 2).astype(np.float32)
    freqs = np.fft.rfftfreq(length, d=1.0 / sfreq)
    features = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            band_power = np.zeros(segment.shape[:2], dtype=np.float32)
        else:
            band_power = power[..., mask].mean(axis=-1)
        features.append(np.log(band_power + 1e-6))
    return np.stack(features, axis=-1).astype(np.float32)


def extract_features(
    X: np.ndarray,
    sfreq: float,
    tmin: float,
    channels: List[Tuple[int, str]],
    bands: List[Tuple[float, float]],
    windows: List[Tuple[float, float]],
    use_lateralization: bool,
) -> Tuple[np.ndarray, List[str]]:
    channel_indices = [idx for idx, _ in channels]
    channel_names = [name for _, name in channels]
    channel_pos = {name: pos for pos, name in enumerate(channel_names)}
    selected = X[:, channel_indices, :]

    feature_blocks = []
    feature_names = []
    for window in windows:
        start, end = window_to_samples(window, tmin=tmin, sfreq=sfreq, length=X.shape[-1])
        bp = log_bandpower(selected[:, :, start:end], sfreq=sfreq, bands=bands)  # [T, C, B]
        feature_blocks.append(bp.reshape(bp.shape[0], -1))
        for channel_name in channel_names:
            for low, high in bands:
                feature_names.append(f"{channel_name}_{low:g}-{high:g}Hz_{window[0]:g}-{window[1]:g}s_logbp")

        if use_lateralization:
            for left, right in (("C3", "C4"), ("CP3", "CP4")):
                if left not in channel_pos or right not in channel_pos:
                    continue
                left_bp = bp[:, channel_pos[left], :]
                right_bp = bp[:, channel_pos[right], :]
                diff = right_bp - left_bp
                ratio = diff / (np.abs(right_bp) + np.abs(left_bp) + 1e-6)
                feature_blocks.extend([diff, ratio])
                for low, high in bands:
                    feature_names.append(f"{right}-{left}_{low:g}-{high:g}Hz_{window[0]:g}-{window[1]:g}s_diff")
                for low, high in bands:
                    feature_names.append(f"{right}-{left}_{low:g}-{high:g}Hz_{window[0]:g}-{window[1]:g}s_normdiff")

    features = np.concatenate(feature_blocks, axis=1).astype(np.float32)
    return features, feature_names


def standardize_train_test(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    return (X_train - mean) / std, (X_test - mean) / std


def evaluate_subject(
    features: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    session_ids: np.ndarray,
    subject_id: int,
    seed: int,
) -> Dict[str, float]:
    try:
        from sklearn.cluster import KMeans
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import adjusted_rand_score, accuracy_score, normalized_mutual_info_score
        from sklearn.svm import SVC
    except Exception as exc:
        raise ImportError("scikit-learn is required for bandpower_baseline.py") from exc

    train_ids, test_ids = cross_session_split(subject_ids, session_ids, subject_id)
    X_train, X_test = features[train_ids], features[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]
    X_train, X_test = standardize_train_test(X_train, X_test)

    logreg = LogisticRegression(
        max_iter=5000,
        C=1.0,
        class_weight="balanced",
        random_state=seed,
    )
    logreg.fit(X_train, y_train)
    pred_logreg = logreg.predict(X_test)

    svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed)
    svm.fit(X_train, y_train)
    pred_svm = svm.predict(X_test)

    kmeans = KMeans(n_clusters=len(np.unique(y)), n_init=50, random_state=seed)
    pred_kmeans = kmeans.fit_predict(X_test)

    return {
        "subject": format_subject_id(subject_id),
        "train_trials": int(len(train_ids)),
        "test_trials": int(len(test_ids)),
        "logreg_acc": float(accuracy_score(y_test, pred_logreg)),
        "svm_acc": float(accuracy_score(y_test, pred_svm)),
        "kmeans_hungarian_acc": float(clustering_acc(y_test, pred_kmeans)),
        "kmeans_nmi": float(normalized_mutual_info_score(y_test, pred_kmeans)),
        "kmeans_ari": float(adjusted_rand_score(y_test, pred_kmeans)),
    }


def summarize(rows: List[Dict[str, float]]) -> Dict[str, float]:
    summary = {"num_subjects": len(rows)}
    metric_keys = [key for key in rows[0].keys() if key not in ("subject", "train_trials", "test_trials")]
    for key in metric_keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return summary


def main():
    args = parse_args()
    np.random.seed(args.seed)

    X, y, subject_ids, session_ids, sfreq, label_mapping = load_trials(args)
    if subject_ids is None or session_ids is None:
        raise RuntimeError("This baseline expects subject/session metadata.")

    channels = parse_channels(args.channels, X.shape[1])
    bands = parse_bands(args.bands)
    windows = parse_windows(args.temporal_windows, args.tmin, args.tmax)
    features, feature_names = extract_features(
        X,
        sfreq=sfreq,
        tmin=args.tmin,
        channels=channels,
        bands=bands,
        windows=windows,
        use_lateralization=args.use_lateralization,
    )
    print(f"Feature matrix: {features.shape}")
    print(f"Channels: {', '.join(name for _, name in channels)}")
    print(f"Bands: {bands}")
    print(f"Windows: {windows}")

    available_subjects = sorted(np.unique(subject_ids).tolist())
    if args.run_all_subjects:
        subject_sequence = [int(v) for v in available_subjects]
    else:
        subject_sequence = [parse_subject_arg(args.test_subject, np.asarray(available_subjects))]

    rows = [
        evaluate_subject(features, y, subject_ids, session_ids, subject_id, seed=args.seed)
        for subject_id in subject_sequence
    ]
    summary = summarize(rows)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_subject_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "rows": rows,
                "feature_names": feature_names,
                "label_mapping": {str(k): int(v) for k, v in label_mapping.items()},
                "args": vars(args),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    for row in rows:
        print(
            f"{row['subject']}: logreg={row['logreg_acc']:.4f} "
            f"svm={row['svm_acc']:.4f} "
            f"kmeans_acc={row['kmeans_hungarian_acc']:.4f} "
            f"NMI={row['kmeans_nmi']:.4f} ARI={row['kmeans_ari']:.4f}"
        )
    print(
        "Summary: "
        f"logreg={summary['logreg_acc_mean']:.4f} +/- {summary['logreg_acc_std']:.4f}, "
        f"svm={summary['svm_acc_mean']:.4f} +/- {summary['svm_acc_std']:.4f}, "
        f"kmeans_acc={summary['kmeans_hungarian_acc_mean']:.4f} +/- {summary['kmeans_hungarian_acc_std']:.4f}"
    )
    print(f"Saved baseline outputs to: {out_dir}")


if __name__ == "__main__":
    main()
