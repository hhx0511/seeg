import argparse
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from save_wavelet_trial_maps import (
    BCI2A_CLASS_NAMES,
    SESSION_NAMES,
    class_label,
    default_cmap,
    display_values,
    load_trials,
    robust_limits,
    scale_labels,
)
from train_dynamic_spiking_brain_graph_smooth import (
    TorchHaarSWT,
    bci2a_22_channel_coords,
    format_subject_id,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Create channel-wise wavelet diagnostics: four-class panels and "
            "class contrast maps for selected EEG channels."
        )
    )
    parser.add_argument("--data_mode", type=str, default="auto", choices=["auto", "npy", "bci2a"])
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--file_format", type=str, default="auto", choices=["auto", "mat", "gdf"])
    parser.add_argument("--x_path", type=str, default="")
    parser.add_argument("--y_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./wavelet_channel_diagnostics")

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
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--value_mode", type=str, default="abs", choices=["signed", "abs", "power"])
    parser.add_argument("--cmap", type=str, default="")
    parser.add_argument("--dpi", type=int, default=150)

    parser.add_argument(
        "--channels",
        type=str,
        default="C3,C4,Cz,CP3,CP4",
        help="Comma-separated channel names or 0-based indices.",
    )
    parser.add_argument("--subject", type=str, default="", help="Optional subject filter, e.g. A01.")
    parser.add_argument("--session", type=str, default="", choices=["", "T", "E"])
    return parser.parse_args()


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


def parse_channel_selection(channels: str, num_channels: int) -> List[Tuple[int, str]]:
    names, _ = bci2a_22_channel_coords()
    name_to_idx = {name.upper(): idx for idx, name in enumerate(names)}
    selected = []
    for token in channels.split(","):
        value = token.strip()
        if not value:
            continue
        upper = value.upper()
        if upper in name_to_idx:
            idx = name_to_idx[upper]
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


def session_label(session_id: int) -> str:
    return SESSION_NAMES.get(int(session_id), "NA")


def subject_label(subject_id: int) -> str:
    return "all_subjects" if int(subject_id) == -1 else format_subject_id(subject_id)


def iter_batches(indices: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def update_sum(
    sums: Dict[Tuple[int, int, int, int], np.ndarray],
    counts: Dict[Tuple[int, int, int, int], int],
    key: Tuple[int, int, int, int],
    value: np.ndarray,
):
    if key not in sums:
        sums[key] = np.zeros_like(value, dtype=np.float64)
        counts[key] = 0
    sums[key] += value.astype(np.float64)
    counts[key] += 1


def time_extent(num_timepoints: int, sfreq: float, tmin: float, num_scales: int):
    times = tmin + np.arange(num_timepoints, dtype=np.float32) / float(sfreq)
    return [float(times[0]), float(times[-1]), num_scales - 0.5, -0.5]


def plot_four_class_panel(
    class_maps: Dict[int, np.ndarray],
    class_counts: Dict[int, int],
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
    ordered_classes = sorted(class_maps.keys())
    stack = np.stack([class_maps[class_id] for class_id in ordered_classes], axis=0)
    vmin, vmax = robust_limits(stack, signed=value_mode == "signed")
    extent = time_extent(stack.shape[-1], sfreq, tmin, stack.shape[-2])

    rows = 2
    cols = int(math.ceil(len(ordered_classes) / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.0, rows * 2.8), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    last_im = None
    for idx, ax in enumerate(axes):
        if idx >= len(ordered_classes):
            ax.axis("off")
            continue
        class_id = ordered_classes[idx]
        last_im = ax.imshow(
            class_maps[class_id],
            aspect="auto",
            interpolation="nearest",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"class {class_id} {class_label(class_id)} n={class_counts[class_id]}", fontsize=9)
        ax.set_xlabel("Time after cue (s)")
        ax.set_yticks(np.arange(stack.shape[-2]))
        ax.set_yticklabels(scale_labels(levels))
        ax.set_ylabel("Scale")
    fig.suptitle(title, fontsize=12)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes.tolist(), shrink=0.8, label=value_mode)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_contrast(
    contrast: np.ndarray,
    out_path: Path,
    title: str,
    sfreq: float,
    tmin: float,
    levels: int,
    dpi: int,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vmin, vmax = robust_limits(contrast, signed=True)
    extent = time_extent(contrast.shape[-1], sfreq, tmin, contrast.shape[-2])
    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    im = ax.imshow(
        contrast,
        aspect="auto",
        interpolation="nearest",
        extent=extent,
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time after cue (s)")
    ax.set_yticks(np.arange(contrast.shape[0]))
    ax.set_yticklabels(scale_labels(levels))
    ax.set_ylabel("Scale")
    fig.colorbar(im, ax=ax, shrink=0.85, label="difference")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main():
    args = parse_args()
    X, y, subject_ids, session_ids, sfreq, _ = load_trials(args)
    selected_channels = parse_channel_selection(args.channels, X.shape[1])
    subject_filter = parse_subject_filter(args.subject)
    session_filter = {"T": 0, "E": 1}.get(args.session, None)

    selected = np.arange(len(y), dtype=np.int64)
    if subject_filter is not None:
        selected = selected[subject_ids[selected] == subject_filter]
    if session_filter is not None:
        selected = selected[session_ids[selected] == session_filter]
    if len(selected) == 0:
        raise ValueError("No trials matched the requested filters.")

    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wavelet = TorchHaarSWT(levels=args.wavelet_levels).to(device).eval()

    sums: Dict[Tuple[int, int, int, int], np.ndarray] = {}
    counts: Dict[Tuple[int, int, int, int], int] = {}

    selected_channel_indices = [idx for idx, _ in selected_channels]
    with torch.no_grad():
        processed = 0
        for batch_indices in iter_batches(selected, args.batch_size):
            x_batch = torch.from_numpy(X[batch_indices]).float().to(device)
            coeffs = wavelet(x_batch).cpu().numpy()
            values = display_values(coeffs, args.value_mode)
            values = values[:, selected_channel_indices]

            for local_idx, trial_id in enumerate(batch_indices):
                subject_id = int(subject_ids[trial_id])
                session_id = int(session_ids[trial_id])
                class_id = int(y[trial_id])
                for selected_pos, (channel_idx, _) in enumerate(selected_channels):
                    channel_map = values[local_idx, selected_pos]
                    update_sum(sums, counts, (subject_id, session_id, channel_idx, class_id), channel_map)
                    update_sum(sums, counts, (-1, session_id, channel_idx, class_id), channel_map)
            processed += len(batch_indices)
            print(f"Processed {processed}/{len(selected)} trials")

    means = {key: total / max(counts[key], 1) for key, total in sums.items()}
    out_dir = Path(args.output_dir)
    cmap = args.cmap or default_cmap(args.value_mode)

    subjects = sorted({key[0] for key in means.keys()})
    sessions = sorted({key[1] for key in means.keys()})
    class_ids = sorted({key[3] for key in means.keys()})

    channel_names = {idx: name for idx, name in selected_channels}
    for subject_id in subjects:
        for session_id in sessions:
            for channel_idx, channel_name in selected_channels:
                class_maps = {}
                class_counts = {}
                for class_id in class_ids:
                    key = (subject_id, session_id, channel_idx, class_id)
                    if key in means:
                        class_maps[class_id] = means[key]
                        class_counts[class_id] = counts[key]
                if len(class_maps) < 2:
                    continue
                sub = subject_label(subject_id)
                sess = session_label(session_id)
                plot_four_class_panel(
                    class_maps,
                    class_counts,
                    out_dir / "class_panels" / sub / f"session_{sess}" / f"{channel_name}_four_classes.png",
                    title=f"{sub} session {sess} channel {channel_name}: four-class wavelet maps",
                    sfreq=sfreq,
                    tmin=args.tmin,
                    levels=args.wavelet_levels,
                    value_mode=args.value_mode,
                    cmap=cmap,
                    dpi=args.dpi,
                )

                contrast_pairs = [
                    (0, 1, "left_minus_right"),
                    (0, 2, "left_minus_feet"),
                    (1, 2, "right_minus_feet"),
                    (3, 2, "tongue_minus_feet"),
                ]
                for a, b, name in contrast_pairs:
                    if a not in class_maps or b not in class_maps:
                        continue
                    contrast = class_maps[a] - class_maps[b]
                    title = f"{sub} session {sess} {channel_name}: class {a} minus class {b}"
                    plot_contrast(
                        contrast,
                        out_dir / "contrasts" / sub / f"session_{sess}" / channel_name / f"{name}.png",
                        title=title,
                        sfreq=sfreq,
                        tmin=args.tmin,
                        levels=args.wavelet_levels,
                        dpi=args.dpi,
                    )

    print(f"Saved channel-wise diagnostics to: {out_dir}")
    print(f"Channels: {', '.join(channel_names.values())}")


if __name__ == "__main__":
    main()
