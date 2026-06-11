import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_dynamic_spiking_brain_graph_smooth import (
    TorchHaarSWT,
    detect_bci2a_dataset,
    format_subject_id,
    load_bci2a_gdf,
    load_bci2a_mat,
    preprocess_trials,
    print_preprocessing_summary,
    remap_labels,
    trial_wise_normalize,
)


BCI2A_CLASS_NAMES = {
    0: "left_hand",
    1: "right_hand",
    2: "feet",
    3: "tongue",
}

SESSION_NAMES = {
    0: "T",
    1: "E",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Save per-trial Haar-SWT wavelet maps and subject/session/class "
            "summary maps for MI EEG inspection."
        )
    )
    parser.add_argument("--data_mode", type=str, default="auto", choices=["auto", "npy", "bci2a"])
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--file_format", type=str, default="auto", choices=["auto", "mat", "gdf"])
    parser.add_argument("--x_path", type=str, default="")
    parser.add_argument("--y_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./wavelet_trial_maps")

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

    parser.add_argument("--wavelet_levels", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--value_mode", type=str, default="abs", choices=["signed", "abs", "power"])
    parser.add_argument("--cmap", type=str, default="")
    parser.add_argument("--dpi", type=int, default=140)

    parser.add_argument("--subject", type=str, default="", help="Optional subject filter, e.g. A01.")
    parser.add_argument("--session", type=str, default="", choices=["", "T", "E"])
    parser.add_argument("--max_trials", type=int, default=0, help="0 means save all matching trials.")
    parser.add_argument("--save_npy", action="store_true", help="Also save raw signed wavelet tensors per trial.")
    parser.add_argument(
        "--save_channel_grid",
        action="store_true",
        help="Also save a 22-channel scalogram grid for each trial. This creates many large PNGs.",
    )
    parser.add_argument(
        "--summary_only",
        action="store_true",
        help="Only save class/session summary maps, not per-trial PNGs.",
    )
    return parser.parse_args()


def infer_data_mode(args):
    if args.data_mode == "auto":
        if args.x_path or args.y_path:
            args.data_mode = "npy"
        else:
            data_dir, file_format = detect_bci2a_dataset(
                data_dir=args.data_dir,
                preferred_format=args.file_format,
                search_defaults=not bool(args.data_dir),
            )
            if not data_dir:
                raise FileNotFoundError(
                    "Could not auto-detect data. Provide --data_dir for BCI2a or --x_path/--y_path."
                )
            args.data_mode = "bci2a"
            args.data_dir = data_dir
            if args.file_format == "auto":
                args.file_format = file_format

    if args.data_mode == "bci2a":
        data_dir, file_format = detect_bci2a_dataset(
            data_dir=args.data_dir,
            preferred_format=args.file_format,
            search_defaults=not bool(args.data_dir),
        )
        if not args.data_dir and data_dir:
            args.data_dir = data_dir
        if args.file_format == "auto" and file_format:
            args.file_format = file_format
        if args.file_format == "auto":
            raise FileNotFoundError("Could not infer BCI2a file format. Set --file_format mat or gdf.")


def load_trials(args):
    infer_data_mode(args)
    orig_sfreq = args.orig_sfreq
    preprocessing_note = ""

    if args.data_mode == "bci2a":
        if args.file_format == "mat":
            X, y, subject_ids, session_ids = load_bci2a_mat(
                args.data_dir,
                num_channels=args.num_channels,
                tmin=args.tmin,
                tmax=args.tmax,
            )
            if orig_sfreq is None:
                raise ValueError("--orig_sfreq is required for BCI2a MAT input.")
            X, processed_sfreq = preprocess_trials(
                X,
                orig_sfreq=float(orig_sfreq),
                target_sfreq=args.target_sfreq,
                use_avg_ref=args.use_avg_ref,
                notch_freq=args.notch_freq,
                bandpass_low=args.bandpass_low,
                bandpass_high=args.bandpass_high,
                trial_norm=args.trial_wise_norm,
            )
            preprocessing_note = "mat: preprocessing was applied on trial-level arrays"
        else:
            X, y, subject_ids, session_ids, orig_sfreq = load_bci2a_gdf(
                args.data_dir,
                num_channels=args.num_channels,
                return_sfreq=True,
                target_sfreq=args.target_sfreq,
                use_avg_ref=args.use_avg_ref,
                notch_freq=args.notch_freq,
                bandpass_low=args.bandpass_low,
                bandpass_high=args.bandpass_high,
                tmin=args.tmin,
                tmax=args.tmax,
            )
            X, processed_sfreq = preprocess_trials(
                X,
                orig_sfreq=float(orig_sfreq),
                target_sfreq=None,
                use_avg_ref=False,
                notch_freq=None,
                bandpass_low=None,
                bandpass_high=None,
                trial_norm=args.trial_wise_norm,
            )
            preprocessing_note = (
                "gdf: avg-ref/notch/band-pass/resample were applied on continuous raw; "
                "trial-wise normalization was applied after epoching"
            )
    else:
        if not args.x_path or not args.y_path:
            raise FileNotFoundError("Provide both --x_path and --y_path for npy input.")
        if orig_sfreq is None:
            raise ValueError("--orig_sfreq is required for npy input.")
        X = np.load(args.x_path)
        y = np.load(args.y_path)
        subject_ids = np.zeros(len(y), dtype=np.int64)
        session_ids = np.full(len(y), -1, dtype=np.int64)
        X, processed_sfreq = preprocess_trials(
            X,
            orig_sfreq=float(orig_sfreq),
            target_sfreq=args.target_sfreq,
            use_avg_ref=args.use_avg_ref,
            notch_freq=args.notch_freq,
            bandpass_low=args.bandpass_low,
            bandpass_high=args.bandpass_high,
            trial_norm=args.trial_wise_norm,
        )
        preprocessing_note = "npy: preprocessing was applied on trial-level arrays"

    if args.normalize_window:
        X = trial_wise_normalize(X)

    y, label_mapping = remap_labels(y)
    print_preprocessing_summary(
        orig_sfreq=float(orig_sfreq),
        processed_sfreq=float(processed_sfreq),
        use_avg_ref=args.use_avg_ref,
        notch_freq=args.notch_freq,
        bandpass_low=args.bandpass_low,
        bandpass_high=args.bandpass_high,
        trial_norm=args.trial_wise_norm or args.normalize_window,
        pipeline_note=preprocessing_note,
    )
    return X.astype(np.float32), y, subject_ids, session_ids, float(processed_sfreq), label_mapping


def parse_subject_filter(subject: str) -> Optional[int]:
    value = subject.strip().upper()
    if not value:
        return None
    if value.startswith("A") and value[1:].isdigit():
        return int(value[1:]) - 1
    if value.isdigit():
        numeric = int(value)
        return numeric - 1 if numeric > 0 else 0
    raise ValueError(f"Invalid --subject value: {subject}")


def session_label(session_id: int) -> str:
    return SESSION_NAMES.get(int(session_id), "NA")


def class_label(class_id: int) -> str:
    return BCI2A_CLASS_NAMES.get(int(class_id), f"class_{int(class_id)}")


def class_dir_name(class_id: int) -> str:
    return f"class_{int(class_id)}_{class_label(class_id)}"


def scale_labels(levels: int):
    return [f"D{i + 1}" for i in range(levels)] + [f"A{levels}"]


def display_values(coeffs: np.ndarray, mode: str) -> np.ndarray:
    if mode == "signed":
        return coeffs
    if mode == "abs":
        return np.abs(coeffs)
    if mode == "power":
        return coeffs * coeffs
    raise ValueError(f"Unknown value mode: {mode}")


def robust_limits(values: np.ndarray, signed: bool) -> Tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    if signed:
        high = float(np.percentile(np.abs(finite), 99.0))
        high = max(high, 1e-6)
        return -high, high
    high = float(np.percentile(finite, 99.0))
    high = max(high, 1e-6)
    return 0.0, high


def default_cmap(value_mode: str) -> str:
    return "coolwarm" if value_mode == "signed" else "magma"


def plot_scalogram(
    scalogram: np.ndarray,
    out_path: Path,
    title: str,
    sfreq: float,
    tmin: float,
    levels: int,
    value_mode: str,
    cmap: str,
    dpi: int,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    signed = value_mode == "signed"
    vmin, vmax = robust_limits(scalogram, signed=signed)
    times = tmin + np.arange(scalogram.shape[-1], dtype=np.float32) / float(sfreq)
    extent = [float(times[0]), float(times[-1]), scalogram.shape[0] - 0.5, -0.5]

    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    im = ax.imshow(
        scalogram,
        aspect="auto",
        interpolation="nearest",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time after cue (s)")
    ax.set_yticks(np.arange(scalogram.shape[0]))
    ax.set_yticklabels(scale_labels(levels))
    ax.set_ylabel("Scale")
    fig.colorbar(im, ax=ax, shrink=0.85, label=value_mode)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_channel_grid(
    channel_maps: np.ndarray,
    out_path: Path,
    title: str,
    sfreq: float,
    tmin: float,
    levels: int,
    value_mode: str,
    cmap: str,
    dpi: int,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_channels = channel_maps.shape[0]
    cols = 5
    rows = int(math.ceil(num_channels / cols))
    signed = value_mode == "signed"
    vmin, vmax = robust_limits(channel_maps, signed=signed)
    times = tmin + np.arange(channel_maps.shape[-1], dtype=np.float32) / float(sfreq)
    extent = [float(times[0]), float(times[-1]), channel_maps.shape[1] - 0.5, -0.5]

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 1.8), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    last_im = None
    for ch_idx, ax in enumerate(axes):
        if ch_idx >= num_channels:
            ax.axis("off")
            continue
        last_im = ax.imshow(
            channel_maps[ch_idx],
            aspect="auto",
            interpolation="nearest",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"Ch {ch_idx:02d}", fontsize=8)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle(title, fontsize=11)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes.tolist(), shrink=0.65, label=value_mode)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def update_sum(
    sums: Dict[Tuple[int, int, int], np.ndarray],
    counts: Dict[Tuple[int, int, int], int],
    key: Tuple[int, int, int],
    value: np.ndarray,
):
    if key not in sums:
        sums[key] = np.zeros_like(value, dtype=np.float64)
        counts[key] = 0
    sums[key] += value.astype(np.float64)
    counts[key] += 1


def iter_batches(indices: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def save_summary_maps(
    out_dir: Path,
    sums: Dict[Tuple[int, int, int], np.ndarray],
    counts: Dict[Tuple[int, int, int], int],
    sfreq: float,
    tmin: float,
    levels: int,
    value_mode: str,
    cmap: str,
    dpi: int,
):
    summary_dir = out_dir / "summary"

    means = {}
    for key, total in sums.items():
        means[key] = total / max(counts[key], 1)
        subject_id, session_id, class_id = key
        subject_name = "all_subjects" if subject_id == -1 else format_subject_id(subject_id)
        sess = session_label(session_id)
        cls = class_dir_name(class_id)
        title = f"{subject_name} session {sess} {cls} mean n={counts[key]}"
        plot_scalogram(
            means[key],
            summary_dir / subject_name / f"session_{sess}" / f"{cls}_mean.png",
            title=title,
            sfreq=sfreq,
            tmin=tmin,
            levels=levels,
            value_mode=value_mode,
            cmap=cmap,
            dpi=dpi,
        )

    diff_dir = summary_dir / "session_diff_T_minus_E"
    subjects = sorted({key[0] for key in means.keys()})
    classes = sorted({key[2] for key in means.keys()})
    for subject_id in subjects:
        for class_id in classes:
            key_t = (subject_id, 0, class_id)
            key_e = (subject_id, 1, class_id)
            if key_t not in means or key_e not in means:
                continue
            diff = means[key_t] - means[key_e]
            subject_name = "all_subjects" if subject_id == -1 else format_subject_id(subject_id)
            cls = class_dir_name(class_id)
            title = f"{subject_name} {cls}: session T minus E"
            plot_scalogram(
                diff,
                diff_dir / subject_name / f"{cls}_T_minus_E.png",
                title=title,
                sfreq=sfreq,
                tmin=tmin,
                levels=levels,
                value_mode="signed",
                cmap="coolwarm",
                dpi=dpi,
            )


def main():
    args = parse_args()
    X, y, subject_ids, session_ids, sfreq, label_mapping = load_trials(args)

    subject_filter = parse_subject_filter(args.subject)
    session_filter = {"T": 0, "E": 1}.get(args.session, None)

    selected = np.arange(len(y), dtype=np.int64)
    if subject_filter is not None:
        selected = selected[subject_ids[selected] == subject_filter]
    if session_filter is not None:
        selected = selected[session_ids[selected] == session_filter]
    if args.max_trials > 0:
        selected = selected[:args.max_trials]
    if len(selected) == 0:
        raise ValueError("No trials matched the requested filters.")

    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wavelet = TorchHaarSWT(levels=args.wavelet_levels).to(device).eval()
    cmap = args.cmap or default_cmap(args.value_mode)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "num_input_trials": int(len(X)),
        "num_selected_trials": int(len(selected)),
        "x_shape": list(X.shape),
        "processed_sfreq": sfreq,
        "label_mapping": {str(k): int(v) for k, v in label_mapping.items()},
        "class_names": BCI2A_CLASS_NAMES,
        "args": vars(args),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    index_path = out_dir / "trial_index.csv"
    sums: Dict[Tuple[int, int, int], np.ndarray] = {}
    counts: Dict[Tuple[int, int, int], int] = {}

    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "trial_id",
                "subject",
                "session",
                "class_id",
                "class_name",
                "mean_png",
                "channel_grid_png",
                "npy",
            ],
        )
        writer.writeheader()

        saved = 0
        with torch.no_grad():
            for batch_indices in iter_batches(selected, args.batch_size):
                x_batch = torch.from_numpy(X[batch_indices]).float().to(device)
                coeffs = wavelet(x_batch).cpu().numpy()
                disp = display_values(coeffs, args.value_mode)

                for local_idx, trial_id in enumerate(batch_indices):
                    subject_id = int(subject_ids[trial_id])
                    session_id = int(session_ids[trial_id])
                    class_id = int(y[trial_id])
                    subject_name = format_subject_id(subject_id) if subject_id >= 0 else "unknown_subject"
                    sess = session_label(session_id)
                    cls = class_dir_name(class_id)

                    channel_maps = disp[local_idx]
                    mean_map = channel_maps.mean(axis=0)
                    update_sum(sums, counts, (subject_id, session_id, class_id), mean_map)
                    update_sum(sums, counts, (-1, session_id, class_id), mean_map)

                    trial_stem = f"trial_{int(trial_id):05d}"
                    trial_dir = out_dir / "trials" / subject_name / f"session_{sess}" / cls
                    mean_png = trial_dir / f"{trial_stem}_mean_channels.png"
                    grid_png: Optional[Path] = None
                    npy_path: Optional[Path] = None

                    if not args.summary_only:
                        title = f"{subject_name} session {sess} {cls} trial {int(trial_id)} mean channels"
                        plot_scalogram(
                            mean_map,
                            mean_png,
                            title=title,
                            sfreq=sfreq,
                            tmin=args.tmin,
                            levels=args.wavelet_levels,
                            value_mode=args.value_mode,
                            cmap=cmap,
                            dpi=args.dpi,
                        )

                        if args.save_channel_grid:
                            grid_png = trial_dir / f"{trial_stem}_channel_grid.png"
                            plot_channel_grid(
                                channel_maps,
                                grid_png,
                                title=f"{subject_name} session {sess} {cls} trial {int(trial_id)}",
                                sfreq=sfreq,
                                tmin=args.tmin,
                                levels=args.wavelet_levels,
                                value_mode=args.value_mode,
                                cmap=cmap,
                                dpi=args.dpi,
                            )

                        if args.save_npy:
                            npy_path = trial_dir / f"{trial_stem}_coeffs_signed.npy"
                            npy_path.parent.mkdir(parents=True, exist_ok=True)
                            np.save(npy_path, coeffs[local_idx].astype(np.float32))

                    writer.writerow(
                        {
                            "trial_id": int(trial_id),
                            "subject": subject_name,
                            "session": sess,
                            "class_id": class_id,
                            "class_name": class_label(class_id),
                            "mean_png": str(mean_png) if not args.summary_only else "",
                            "channel_grid_png": str(grid_png) if grid_png is not None else "",
                            "npy": str(npy_path) if npy_path is not None else "",
                        }
                    )
                    saved += 1
                print(f"Processed {saved}/{len(selected)} trials")

    save_summary_maps(
        out_dir=out_dir,
        sums=sums,
        counts=counts,
        sfreq=sfreq,
        tmin=args.tmin,
        levels=args.wavelet_levels,
        value_mode=args.value_mode,
        cmap=cmap,
        dpi=args.dpi,
    )

    print(f"Saved wavelet maps to: {out_dir}")
    print(f"Trial index: {index_path}")
    print(f"Summary maps: {out_dir / 'summary'}")


if __name__ == "__main__":
    main()
