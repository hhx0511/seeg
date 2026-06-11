import argparse
import json
import os
import math
import random
from fractions import Fraction
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from scipy.io import loadmat
    HAS_SCIPY_IO = True
except Exception:
    HAS_SCIPY_IO = False

try:
    from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
    HAS_SCIPY_SIGNAL = True
except Exception:
    HAS_SCIPY_SIGNAL = False

try:
    # MNE may import numba-decorated helpers at module import time. In this
    # environment, the default cache location is unusable, which causes the
    # import to fail before any GDF loading starts.
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import mne
    HAS_MNE = True
except Exception:
    HAS_MNE = False


# ============================================================
# 1. Utilities
# ============================================================

# ----------------------------------------------------------------------
# 全局维度符号约定
# ----------------------------------------------------------------------
# 为了避免在不同模块里反复猜测张量形状，下面统一约定常用维度符号：
#
#   B   = batch size，DataLoader 每次取出的窗口个数
#   N   = EEG 通道数，也就是图中的节点数
#   L   = 单个 EEG trial 的时间长度
#   S   = 小波尺度数，固定为 wavelet_levels + 1
#   T_s = 脉冲网络内部仿真步数，即 sim_steps
#   D   = 图节点特征维度，即 dim
#   K   = 聚类数 / 类别数，即 num_clusters
#   C   = 卷积层中的通道数（feature map channels）
#   H   = 二维特征图“高”，在本脚本里通常对应 scale 维
#   W   = 二维特征图“宽”，在本脚本里通常对应 time 维
#
# 如果没有特别说明：
#   - EEG 原始窗口统一写成 [B, N, L]
#   - 图卷积输入统一写成 [T_s, B, N, D]
#   - 最终分类/聚类输出统一写成 [B, K]
# ----------------------------------------------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def detect_bci2a_dataset(
    data_dir: str = "",
    preferred_format: str = "auto",
    search_defaults: bool = True,
) -> Tuple[str, str]:
    """
    Find a usable BCI Competition IV 2a directory and infer whether it stores
    `.gdf` or `.mat` files.
    """
    candidates = []
    if data_dir:
        candidates.append(Path(data_dir).expanduser())

    if search_defaults:
        base_dirs = [Path.cwd(), Path(__file__).resolve().parent]
        common_names = ["BCICIV_2a_gdf", "BCICIV_2a_mat", "BCICIV_2a"]
        for base_dir in base_dirs:
            for name in common_names:
                candidates.append(base_dir / name)
            candidates.append(base_dir)

    if preferred_format == "auto":
        format_order = ["gdf", "mat"]
    else:
        format_order = [preferred_format]

    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not candidate.is_dir():
            continue
        seen.add(resolved)

        for file_format in format_order:
            pattern = f"*.{file_format}"
            if next(candidate.glob(pattern), None) is not None:
                return str(candidate), file_format

    return "", ""


def surrogate_spike(x: torch.Tensor, alpha: float = 4.0):
    """
    Straight-through surrogate spike.
    Forward: hard threshold.
    Backward: sigmoid surrogate gradient.
    """
    hard = (x >= 0).to(x.dtype)
    soft = torch.sigmoid(alpha * x)
    return hard.detach() - soft.detach() + soft


class MultiStepLIF(nn.Module):
    """
    无状态的多步 LIF 神经元。

    这里把第 0 维视作“脉冲仿真时间步” T，后面的维度可以是任意形状：
        输入:  [T, ...]
        输出:  [T, ...]

    每一步都做：
        1. 膜电位积分: mem = decay * mem + input
        2. 阈值发放: spike = H(mem - threshold)
        3. 发放后重置: mem = mem - spike * threshold
    """
    def __init__(self, threshold=1.0, decay=0.5, alpha=4.0):
        super().__init__()
        self.threshold = threshold
        self.decay = decay
        self.alpha = alpha

    def forward(self, x_seq: torch.Tensor):
        # x_seq: [T, ...]
        # 例子:
        #   [T_s, B*N, D]
        #   [T_s, B, N, D]
        #   [T_s, B, C, H, W]
        #
        # 这里 LIF 不关心后面具体是什么维度，只要求第 0 维是时间步 T。
        mem = torch.zeros_like(x_seq[0])  # [...]
        spikes = []

        for t in range(x_seq.shape[0]):
            # x_seq[t]: [...]
            mem = self.decay * mem + x_seq[t]                 # [...]
            spk = surrogate_spike(mem - self.threshold, self.alpha)  # [...]
            mem = mem - spk.detach() * self.threshold         # [...]
            spikes.append(spk)

        # [T, ...]
        return torch.stack(spikes, dim=0)


# ============================================================
# 2. Dataset
# ============================================================

class MITrialDataset(Dataset):
    """
    以整个 trial 为单位构造 MI EEG 数据集。

    原始输入:
        X: [num_trials, num_channels, num_timepoints]
        y: [num_trials]

    取样输出:
        x_trial: [N, L]
        label:   []

    DataLoader 再把多个 trial 堆叠成:
        [B, N, L]
    """
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        trial_indices: np.ndarray,
        normalize_trial: bool = False,
        return_trial_id: bool = False,
    ):
        super().__init__()

        assert X.ndim == 3, "X should be [num_trials, num_channels, num_timepoints]."
        assert len(X) == len(y), "X and y should have the same number of trials."

        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.trial_indices = np.asarray(trial_indices, dtype=np.int64)
        self.normalize_trial = normalize_trial
        self.return_trial_id = return_trial_id

    def __len__(self):
        return len(self.trial_indices)

    def __getitem__(self, idx):
        ti = int(self.trial_indices[idx])
        x_trial = self.X[ti]  # [N, L]
        y = self.y[ti]

        if self.normalize_trial:
            mean = x_trial.mean(axis=-1, keepdims=True)
            std = x_trial.std(axis=-1, keepdims=True) + 1e-6
            x_trial = (x_trial - mean) / std

        x_tensor = torch.from_numpy(x_trial).float()
        y_tensor = torch.tensor(y).long()
        if self.return_trial_id:
            return x_tensor, y_tensor, torch.tensor(ti).long()
        return x_tensor, y_tensor

#把原始标签重新映射成从 0 开始的连续整数；y_new   = 映射后的标签；mapping = 原标签到新标签的对应关系
def remap_labels(y: np.ndarray):
    y = np.asarray(y).reshape(-1)
    classes = sorted(np.unique(y).tolist())
    mapping = {c: i for i, c in enumerate(classes)}
    y_new = np.array([mapping[v] for v in y], dtype=np.int64)
    return y_new, mapping


def trial_wise_normalize(X: np.ndarray, eps: float = 1e-6):
    """
    对每个 trial 的每个通道沿时间维做 z-score。

    输入:
        X: [num_trials, N, L]
    输出:
        X_norm: [num_trials, N, L]

    具体做法:
        对固定的一个 trial、一个通道 x[c, :]，
        单独计算它在时间维上的均值和标准差:

            mean = x[c, :].mean()
            std  = x[c, :].std()

        然后做:
            x_norm[c, :] = (x[c, :] - mean) / (std + eps)

    所以它规范化的是“同一个 trial 内、同一个通道的时间序列”，
    而不是把所有 trial 或所有通道混在一起归一化。

    为什么这样做:
        1. 不同 trial 的整体幅值可能不一样
        2. 不同受试者 / 不同 session 的量纲漂移可能很明显
        3. z-score 后，模型更关注波形相对变化，而不是绝对电压大小

    维度变化:
        只改数值，不改形状
        [num_trials, N, L] -> [num_trials, N, L]
    """
    # mean/std 都是在最后一维时间轴上统计，所以输出形状是:
    #   mean: [num_trials, N, 1]
    #   std:  [num_trials, N, 1]
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + eps

    # 广播回原始时间维后，形状仍然不变:
    #   [num_trials, N, L] -> [num_trials, N, L]
    return (X - mean) / std


def average_reference(X: np.ndarray):
    """
    平均参考。

    输入:
        X: [num_trials, N, L]
    输出:
        X_ref: [num_trials, N, L]

    具体做法:
        对于每个 trial 的每个时间点 t，
        先计算所有通道在这个时刻的平均值:

            avg_t = mean over channels

        再让每个通道减去这个平均值:

            x_ref[:, t] = x[:, t] - avg_t

    也就是说，它是在“通道维”上做去均值，而不是在时间维上做。

    为什么这样做:
        average reference 常用于 EEG，
        目的是减弱公共参考电极或全局共模成分带来的影响，
        让每个通道更突出相对空间差异。

    对 MI 任务的直观意义:
        运动想象更关心不同脑区之间的相对活动模式，
        average reference 往往能让空间分布更稳定一些。

    维度变化:
        只改数值，不改形状
        [num_trials, N, L] -> [num_trials, N, L]
    """
    # X.mean(axis=1, keepdims=True) 表示:
    #   在通道维 N 上求平均
    # 所以中间结果形状是:
    #   [num_trials, 1, L]
    return X - X.mean(axis=1, keepdims=True)


def notch_filter_trials(X: np.ndarray, sfreq: float, notch_freq: float, q: float = 30.0):
    """
    对每个 trial、每个通道做陷波滤波。

    输入/输出:
        [num_trials, N, L] -> [num_trials, N, L]

    作用:
        陷波(notch)专门用来压制某一个很窄频点附近的干扰，
        最常见的是工频噪声:
            - 50 Hz
            - 60 Hz

    为什么不默认强制开启:
        1. 有些数据在发布前已经做过工频处理
        2. 不同国家工频不同
        3. 有些任务频段本来就离 50/60 Hz 很远

    维度变化:
        滤波只改变每条时间序列的数值，不改变数组形状
        [num_trials, N, L] -> [num_trials, N, L]
    """
    if not HAS_SCIPY_SIGNAL:
        raise ImportError("scipy.signal is required for notch filtering.")

    # 根据采样率 sfreq 和目标陷波频点 notch_freq 设计 IIR notch 滤波器。
    b, a = iirnotch(w0=notch_freq, Q=q, fs=sfreq)

    # axis=-1 表示沿最后一维时间轴滤波:
    #   对每个 trial、每个通道的时间序列分别处理
    #   [num_trials, N, L] -> [num_trials, N, L]
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def bandpass_filter_trials(X: np.ndarray, sfreq: float, low: float, high: float, order: int = 4):
    """
    对每个 trial、每个通道做带通滤波。

    输入/输出:
        [num_trials, N, L] -> [num_trials, N, L]

    作用:
        只保留 [low, high] Hz 之间的频率成分，
        把太慢的漂移和太快的高频噪声压掉。

    为什么默认 8-30 Hz:
        对运动想象(MI)来说，常关注的是:
            - mu 节律，大约 8-13 Hz
            - beta 节律，大约 13-30 Hz

        所以 8-30 Hz 是一个很常见、很实用的 MI 起点。

    维度变化:
        带通滤波不会改变 trial 数、通道数和时间点数
        [num_trials, N, L] -> [num_trials, N, L]
    """
    if not HAS_SCIPY_SIGNAL:
        raise ImportError("scipy.signal is required for band-pass filtering.")

    # 这里用 butter 生成带通滤波器的二阶节(sos)形式，
    # 数值上通常比直接用 b/a 系数更稳定。
    sos = butter(order, [low, high], btype="bandpass", fs=sfreq, output="sos")

    # 同样是在最后一维时间轴上做零相位滤波:
    #   [num_trials, N, L] -> [num_trials, N, L]
    return sosfiltfilt(sos, X, axis=-1).astype(np.float32)


def resample_trials(X: np.ndarray, orig_sfreq: float, target_sfreq: float):
    """
    沿时间维统一重采样。

    输入:
        X: [num_trials, N, L_old]
    输出:
        X_rs: [num_trials, N, L_new]

    作用:
        把不同来源数据集统一到同一个采样率，方便后续:
            1. 用相同的 win_len 表示相同物理时长
            2. 用同一套模型结构训练不同数据
            3. 减少不同采样率带来的实现分叉

    为什么你现在需要它:
        BCI2a 默认是 250 Hz，确实可以不重采样；
        但你后面还要接 ISRUC / FACED / SEED-V / BCIC2020-3 / TUEV，
        那么统一采样率会让代码结构更干净。

    时间长度怎么变:
        若原长度是 L_old，则新长度大致满足:

            L_new ~= L_old * target_sfreq / orig_sfreq

        所以前两维不变，只有最后一维时间长度会变化:
            [num_trials, N, L_old] -> [num_trials, N, L_new]
    """
    if not HAS_SCIPY_SIGNAL:
        raise ImportError("scipy.signal is required for resampling.")

    if float(orig_sfreq) == float(target_sfreq):
        # 采样率本来就一样，直接原样返回。
        return X.astype(np.float32)

    # 用分数近似目标倍率，便于 resample_poly 做有理数重采样。
    ratio = Fraction(str(target_sfreq / orig_sfreq)).limit_denominator()
    up, down = ratio.numerator, ratio.denominator

    # 沿最后一维时间轴重采样:
    #   [num_trials, N, L_old] -> [num_trials, N, L_new]
    X_rs = resample_poly(X, up=up, down=down, axis=-1)
    return X_rs.astype(np.float32)


def validate_preprocessing_params(
    sfreq: float,
    target_sfreq: Optional[float],
    notch_freq: Optional[float],
    bandpass_low: Optional[float],
    bandpass_high: Optional[float],
):
    """
    统一检查预处理参数是否合法。

    这里的 sfreq 指“当前这一步操作之前”的采样率。
    对连续 raw 和已经切好的 trial 都适用。
    """
    if float(sfreq) <= 0:
        raise ValueError(f"sfreq must be positive, got {sfreq}.")

    if target_sfreq is not None and float(target_sfreq) <= 0:
        raise ValueError(f"target_sfreq must be positive, got {target_sfreq}.")

    if notch_freq is not None and not (0.0 < float(notch_freq) < float(sfreq) / 2.0):
        raise ValueError(
            f"notch_freq must be in (0, Nyquist). Got notch_freq={notch_freq}, sfreq={sfreq}."
        )

    if bandpass_low is not None and bandpass_high is not None:
        if not (0.0 < float(bandpass_low) < float(bandpass_high) < float(sfreq) / 2.0):
            raise ValueError(
                "band-pass range must satisfy 0 < low < high < Nyquist. "
                f"Got low={bandpass_low}, high={bandpass_high}, sfreq={sfreq}."
            )
        if target_sfreq is not None and float(target_sfreq) / 2.0 <= float(bandpass_high):
            raise ValueError(
                "target_sfreq is too low for the requested band-pass. Need "
                f"target_sfreq / 2 > bandpass_high, got target_sfreq={target_sfreq}, "
                f"bandpass_high={bandpass_high}."
            )


def preprocess_raw_mne(
    raw,
    target_sfreq: Optional[float] = None,
    use_avg_ref: bool = False,
    notch_freq: Optional[float] = None,
    bandpass_low: Optional[float] = 8.0,
    bandpass_high: Optional[float] = 30.0,
    events: Optional[np.ndarray] = None,
):
    """
    对 MNE 的连续 Raw 做预处理。

    输入:
        raw:
            MNE Raw，表示连续 EEG
        events:
            [num_events, 3] 的事件矩阵，可选

    输出:
        raw_proc:
            预处理后的连续 Raw
        sfreq_proc:
            预处理后的采样率
        events_proc:
            如果传入了 events，且发生了重采样，
            这里返回与重采样后的 raw 对齐的新事件位置

    推荐顺序:
        average reference
        -> notch
        -> band-pass
        -> resample

    这一步还没有切 trial。

    说明:
        MNE 官方文档提到，如果对连续 raw 直接重采样，
        事件时间点可能会发生轻微抖动。
        因此更稳妥的做法是:

            1. 先在原始 raw 上构造事件矩阵
            2. 调用 raw.resample(..., events=events)

        这样 MNE 会同时返回重采样后的事件位置。

    维度变化:
        raw 本身不是普通 ndarray，这里不直接写成 [N, L]。
        但从数据语义上看:
            通道数不变
            只有时间轴长度可能因为 resample 发生变化
    """
    if not HAS_MNE:
        raise ImportError("mne is required for raw preprocessing.")

    sfreq = float(raw.info["sfreq"])
    validate_preprocessing_params(
        sfreq=sfreq,
        target_sfreq=target_sfreq,
        notch_freq=notch_freq,
        bandpass_low=bandpass_low,
        bandpass_high=bandpass_high,
    )

    events_proc = None if events is None else np.asarray(events, dtype=int)

    if use_avg_ref:
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose=False)

    if notch_freq is not None:
        raw.notch_filter(freqs=float(notch_freq), picks="eeg", verbose=False)

    if bandpass_low is not None and bandpass_high is not None:
        raw.filter(
            l_freq=float(bandpass_low),
            h_freq=float(bandpass_high),
            picks="eeg",
            verbose=False,
        )

    if target_sfreq is not None and float(target_sfreq) != sfreq:
        if events_proc is not None:
            raw, events_proc = raw.resample(
                float(target_sfreq),
                events=events_proc,
                verbose=False,
            )
        else:
            raw.resample(float(target_sfreq), verbose=False)

    return raw, float(raw.info["sfreq"]), events_proc


def preprocess_trials(
    X: np.ndarray,
    orig_sfreq: float,
    target_sfreq: Optional[float] = None,
    use_avg_ref: bool = False,
    notch_freq: Optional[float] = None,
    bandpass_low: Optional[float] = 8.0,
    bandpass_high: Optional[float] = 30.0,
    trial_norm: bool = False,
):
    """
    统一的 trial 级 EEG 预处理入口。

    这个函数主要用于:
        1. 已经切好 trial 的 .mat / .npy 数据
        2. 未来其他“拿不到连续 raw，只拿到 epoch/trial 数组”的数据集

    注意:
        对 BCI2a 的 .gdf 路径，现在更规范的顺序是:
            连续 raw
            -> average reference
            -> notch
            -> band-pass
            -> resample
            -> epoch/trial
            -> trial-wise normalization

        所以 GDF 路径里，average reference / notch / band-pass / resample
        已经前移到 preprocess_raw_mne() 里做了。
        这个函数在那条路径上最多只需要承担 trial-wise normalization。

    输入:
        X: [num_trials, N, L_raw]

    输出:
        X_proc: [num_trials, N, L_proc]
        sfreq: 预处理后的采样率

    顺序:
        average reference
        -> notch
        -> band-pass
        -> resample
        -> trial-wise normalization

    可以把它理解成:
        先做“参考和频域清洗”
        再做“采样率统一”
        最后做“每个 trial 内的幅值标准化”

    这里所有操作都在 trial 级数组上完成，
    不会改变前两维:

        [num_trials, N, ...] -> [num_trials, N, ...]

    唯一可能变化的是最后一维时间长度:
        - average reference / notch / band-pass / trial norm:
            时间长度不变
        - resample:
            最后一维 L_raw 会变成新的 L_proc

    对主流程的意义:
        这个函数是“所有真实 EEG trial 进入模型前的统一入口”。
        不管前面是从 .gdf 读出来，还是从 .mat / .npy 读出来，
        只要已经整理成 [num_trials, N, L]，就都从这里往后走。
    """
    X = X.astype(np.float32, copy=False)
    sfreq = float(orig_sfreq)

    validate_preprocessing_params(
        sfreq=sfreq,
        target_sfreq=target_sfreq,
        notch_freq=notch_freq,
        bandpass_low=bandpass_low,
        bandpass_high=bandpass_high,
    )

    if use_avg_ref:
        # Step 1. average reference
        # 在通道维上减去同一时刻的全通道平均值。
        # [num_trials, N, L] -> [num_trials, N, L]
        X = average_reference(X)

    if notch_freq is not None:
        # Step 2. notch
        # 沿时间维压制某个窄频干扰点，例如 50/60 Hz 工频。
        # [num_trials, N, L] -> [num_trials, N, L]
        X = notch_filter_trials(X, sfreq=sfreq, notch_freq=notch_freq)

    if bandpass_low is not None and bandpass_high is not None:
        # Step 3. band-pass
        # 默认保留 8-30 Hz，对 MI 更常见。
        # [num_trials, N, L] -> [num_trials, N, L]
        X = bandpass_filter_trials(X, sfreq=sfreq, low=bandpass_low, high=bandpass_high)

    if target_sfreq is not None:
        # Step 4. resample
        # 统一采样率，方便多个数据集共用同一套窗口长度和模型。
        # 只有重采样这一步会改最后一维时间长度:
        # [num_trials, N, L_raw] -> [num_trials, N, L_proc]
        X = resample_trials(X, orig_sfreq=sfreq, target_sfreq=float(target_sfreq))
        sfreq = float(target_sfreq)

    if trial_norm:
        # Step 5. trial-wise normalization
        # 对每个 trial 的每个通道在时间维上做 z-score。
        # [num_trials, N, L_proc] -> [num_trials, N, L_proc]
        X = trial_wise_normalize(X)

    return X.astype(np.float32), sfreq


def print_preprocessing_summary(
    orig_sfreq: float,
    processed_sfreq: float,
    use_avg_ref: bool,
    notch_freq: Optional[float],
    bandpass_low: Optional[float],
    bandpass_high: Optional[float],
    trial_norm: bool,
    pipeline_note: Optional[str] = None,
):
    """
    打印本次运行实际启用的预处理配置。

    这里打印的是“真实生效的流程”，
    不是论文里理想化写法。
    """
    print("Preprocessing summary:")
    print(f"  average_reference: {'on' if use_avg_ref else 'off'}")
    print(f"  notch: {f'on ({notch_freq} Hz)' if notch_freq is not None else 'off'}")
    if bandpass_low is not None and bandpass_high is not None:
        print(f"  band_pass: on ({bandpass_low}-{bandpass_high} Hz)")
    else:
        print("  band_pass: off")

    if float(orig_sfreq) == float(processed_sfreq):
        print(f"  resample: off (kept {processed_sfreq} Hz)")
    else:
        print(f"  resample: on ({orig_sfreq} Hz -> {processed_sfreq} Hz)")

    print(f"  trial_wise_normalization: {'on' if trial_norm else 'off'}")
    if pipeline_note:
        print(f"  note: {pipeline_note}")


def parse_bci2a_subject_session(path: Path) -> Tuple[int, int]:
    """
    Parse BCI2a filenames like A01T.gdf / A01E.mat.

    Returns:
        subject_id: 0-based integer, e.g. A01 -> 0
        session_id: 0 for T(train/session T), 1 for E(eval/session E)
    """
    stem = Path(path).stem.upper()
    if len(stem) < 4 or stem[0] != "A" or not stem[1:3].isdigit():
        raise ValueError(f"Cannot parse BCI2a subject/session from filename: {path}")

    subject_id = int(stem[1:3]) - 1
    session_char = stem[3]
    if session_char == "T":
        session_id = 0
    elif session_char == "E":
        session_id = 1
    else:
        raise ValueError(f"Expected session T/E in filename, got: {path}")

    return subject_id, session_id


def format_subject_id(subject_id: int) -> str:
    return f"A{int(subject_id) + 1:02d}"


def parse_subject_arg(subject_arg: str, available_subjects: np.ndarray) -> int:
    """
    Accept A01-style IDs, 1-based numeric IDs, or 0 for the first subject.
    """
    available = {int(v) for v in np.asarray(available_subjects).reshape(-1).tolist()}
    value = str(subject_arg).strip().upper()
    if not value:
        raise ValueError(
            "Please provide --test_subject, e.g. --test_subject A01."
        )

    if value.startswith("A") and value[1:].isdigit():
        subject_id = int(value[1:]) - 1
    elif value.isdigit():
        numeric_id = int(value)
        if numeric_id == 0:
            subject_id = 0
        else:
            subject_id = numeric_id - 1
    else:
        raise ValueError(f"Invalid --test_subject value: {subject_arg}")

    if subject_id not in available:
        readable = ", ".join(format_subject_id(v) for v in sorted(available))
        raise ValueError(
            f"Requested subject {format_subject_id(subject_id)} is not available. "
            f"Available subjects: {readable}"
        )
    return subject_id


def loso_subject_split(subject_ids: np.ndarray, test_subject: int):
    """
    Leave-one-subject-out split.

    Train:
        all trials from subjects other than test_subject

    Test:
        all trials from test_subject
    """
    subject_ids = np.asarray(subject_ids).reshape(-1)
    train_ids = np.where(subject_ids != test_subject)[0]
    test_ids = np.where(subject_ids == test_subject)[0]
    if len(train_ids) == 0 or len(test_ids) == 0:
        raise ValueError(
            f"Invalid LOSO split for {format_subject_id(test_subject)}: "
            f"train_trials={len(train_ids)}, test_trials={len(test_ids)}"
        )
    return train_ids.astype(np.int64), test_ids.astype(np.int64)


def cross_session_split(
    subject_ids: np.ndarray,
    session_ids: np.ndarray,
    test_subject: int,
    train_session: int = 0,
    test_session: int = 1,
):
    """
    Same-subject cross-session split.

    Default BCI2a protocol:
        AiT -> train
        AiE -> test
    """
    subject_ids = np.asarray(subject_ids).reshape(-1)
    session_ids = np.asarray(session_ids).reshape(-1)
    if subject_ids.shape != session_ids.shape:
        raise ValueError("subject_ids and session_ids must have the same shape.")

    is_subject = subject_ids == test_subject
    train_ids = np.where(is_subject & (session_ids == train_session))[0]
    test_ids = np.where(is_subject & (session_ids == test_session))[0]
    if len(train_ids) == 0 or len(test_ids) == 0:
        raise ValueError(
            f"Invalid cross-session split for {format_subject_id(test_subject)}: "
            f"train_trials={len(train_ids)} session={train_session}, "
            f"test_trials={len(test_ids)} session={test_session}. "
            "Check that both T and E sessions were loaded with labels."
        )
    return train_ids.astype(np.int64), test_ids.astype(np.int64)


def epoch_bci2a_mat_runs(
    data_obj,
    num_channels: int,
    tmin: float,
    tmax: float,
):
    """
    Parse the official BCI2a MAT structure:
        data[run].X     : continuous samples, [time, channels]
        data[run].trial : cue sample positions
        data[run].y     : labels, 1..4

    Returns trial-level arrays:
        X: [num_trials, num_channels, num_timepoints]
        y: [num_trials], 0..3
    """
    runs = np.asarray(data_obj, dtype=object).reshape(-1)
    all_X, all_y = [], []

    for run in runs:
        if not all(hasattr(run, name) for name in ("X", "trial", "y", "fs")):
            continue

        trial_starts = np.asarray(run.trial).reshape(-1).astype(np.int64)
        labels = np.asarray(run.y).reshape(-1).astype(np.int64)
        if len(trial_starts) == 0 or len(labels) == 0:
            continue
        if len(trial_starts) != len(labels):
            raise ValueError("MAT run has mismatched trial and label counts.")

        raw = np.asarray(run.X, dtype=np.float32)
        if raw.ndim != 2:
            continue
        if raw.shape[1] < num_channels:
            print(f"[WARN] Skip MAT run: expected at least {num_channels} channels, got {raw.shape[1]}.")
            continue
        raw = raw[:, :num_channels]

        fs = float(run.fs)
        start_offset = int(round(float(tmin) * fs))
        win_len = int(round((float(tmax) - float(tmin)) * fs))
        if win_len <= 0:
            raise ValueError(f"Invalid MAT epoch window from tmin={tmin} to tmax={tmax}.")

        run_X, run_y = [], []
        for start, label in zip(trial_starts, labels):
            # MATLAB trial positions are 1-based sample indices.
            start_idx = int(start) - 1 + start_offset
            end_idx = start_idx + win_len
            if start_idx < 0 or end_idx > raw.shape[0]:
                continue
            run_X.append(raw[start_idx:end_idx].T)
            run_y.append(int(label) - 1 if int(label) >= 1 else int(label))

        if run_X:
            all_X.append(np.stack(run_X, axis=0).astype(np.float32))
            all_y.append(np.asarray(run_y, dtype=np.int64))

    if not all_X:
        return None, None
    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0)

#按照 trial 级别划分训练集和测试集，并尽量保持每个类别比例一致。
#先划分 trial：train_trialstest_trials,然后再在各自 trial 内切 window。
def stratified_trial_split(y: np.ndarray, train_ratio: float, seed: int = 42):
    """
    Split trial indices by class so both splits keep roughly the same label mix.

    This is safer than a plain random shuffle on small EEG datasets, where one
    split can easily lose a class entirely.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).reshape(-1)

    train_ids = []
    test_ids = []
    #遍历每个类别，先把属于这个类别的 trial 全部找出来，然后在这些 trial 里随机划分训练集和测试集。
    for cls in np.unique(y):
        cls_ids = np.where(y == cls)[0]
        rng.shuffle(cls_ids)

        if len(cls_ids) <= 1:
            n_train = len(cls_ids)
        else:
            n_train = int(round(len(cls_ids) * train_ratio))
            n_train = min(max(n_train, 1), len(cls_ids) - 1)

        train_ids.extend(cls_ids[:n_train].tolist())
        test_ids.extend(cls_ids[n_train:].tolist())

    rng.shuffle(train_ids)
    rng.shuffle(test_ids)

    return np.asarray(train_ids, dtype=np.int64), np.asarray(test_ids, dtype=np.int64)


def load_bci2a_mat(
    data_dir: str,
    num_channels: int = 22,
    tmin: float = 1.0,
    tmax: float = 4.0,
):
    """
    Load pre-epoched BCI Competition IV 2a-style .mat files.

    Expected output:
        X: [num_trials, num_channels, num_timepoints]
        y: [num_trials]

    This loader is intentionally flexible, but the .mat files should contain
    either:
        - keys like X/data/eeg and y/labels/classlabel
        - or arrays named in a common BCI export convention

    最终返回给训练主流程的形状必须统一成:
        X: [num_trials, N, L_total]
        y: [num_trials]

    这里的 L_total 是“trial 的完整时间长度”，
    后面会直接作为 whole-trial 输入送进模型。
    """
    if not HAS_SCIPY_IO:
        raise ImportError("scipy is required for .mat loading.")

    paths = sorted(Path(data_dir).glob("*.mat"))
    if not paths:
        raise FileNotFoundError(f"No .mat files found in {data_dir}")

    all_X, all_y = [], []
    all_subject_ids, all_session_ids = [], []
    for path in paths:
        subject_id, session_id = parse_bci2a_subject_session(path)
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        keys = {k.lower(): k for k in mat.keys() if not k.startswith("__")}

        X = None
        y = None

        # Official BCI2a MAT structure: data[run].X / trial / y / fs
        if "data" in keys:
            X, y = epoch_bci2a_mat_runs(
                mat[keys["data"]],
                num_channels=num_channels,
                tmin=tmin,
                tmax=tmax,
            )

        # Fallback to pre-epoched generic MAT arrays.
        if X is None or y is None:
            x_key = None
            for candidate in ("x", "eeg", "trials", "cnt"):
                if candidate in keys:
                    x_key = keys[candidate]
                    break

            y_key = None
            for candidate in ("y", "label", "labels", "classlabel", "classlabels", "targets"):
                if candidate in keys:
                    y_key = keys[candidate]
                    break

            if x_key is None or y_key is None:
                print(f"[WARN] Skip {path.name}: cannot find usable data/label structure.")
                continue

            X = np.asarray(mat[x_key]).astype(np.float32)
            y = np.asarray(mat[y_key]).reshape(-1).astype(np.int64)

            if y.size > 0 and y.min() == 1:
                y = y - 1

            if X.ndim != 3:
                print(f"[WARN] Skip {path.name}: X.ndim != 3, got {X.shape}.")
                continue

            if X.shape[0] == len(y):
                pass
            elif X.shape[-1] == len(y):
                if X.shape[1] <= 64:
                    X = np.transpose(X, (2, 1, 0))
                else:
                    X = np.transpose(X, (2, 0, 1))
            else:
                print(f"[WARN] Skip {path.name}: cannot align X and y shapes.")
                continue

            if X.shape[1] > num_channels:
                X = X[:, :num_channels, :]

            if X.shape[1] != num_channels:
                print(f"[WARN] Skip {path.name}: expected {num_channels} channels, got {X.shape[1]}.")
                continue

        all_X.append(X)
        all_y.append(y)
        all_subject_ids.append(np.full(len(y), subject_id, dtype=np.int64))
        all_session_ids.append(np.full(len(y), session_id, dtype=np.int64))
        print(f"Loaded {path.name}: X={X.shape}, y={y.shape}")

    if not all_X:
        raise RuntimeError("No usable .mat files parsed.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    subject_ids = np.concatenate(all_subject_ids, axis=0)
    session_ids = np.concatenate(all_session_ids, axis=0)
    return X, y, subject_ids, session_ids


def load_bci2a_gdf(
    data_dir: str,
    num_channels: int = 22,
    return_sfreq: bool = False,
    target_sfreq: Optional[float] = 250.0,
    use_avg_ref: bool = False,
    notch_freq: Optional[float] = None,
    bandpass_low: Optional[float] = 8.0,
    bandpass_high: Optional[float] = 30.0,
    tmin: float = 1.0,
    tmax: float = 4.0,
):
    """
    Load official BCI Competition IV 2a .gdf files with MNE.

    Output:
        X: [num_trials, num_channels, num_timepoints]
        y: [num_trials]
        subject_ids: [num_trials]
        session_ids: [num_trials]
        sfreq: float (only returned when return_sfreq=True)

    这里现在遵循更规范的 EEG 预处理顺序:
        1. 读取连续 GDF 脑电 raw
        2. 提取事件点
        3. 在连续 raw 上做:
           average reference
           -> notch
           -> band-pass
           -> resample
        4. 再按事件点把连续脑电切成一个个 trial(epoch)

    所以这个函数返回的 X 已经是 trial 级别:
        X: [num_trials, N, L_trial]

    但注意:
        这里做的是“连续 raw 阶段”的预处理；
        trial-wise normalization 仍然放在切完 trial 之后做。

    也就是说，当前数据流是:
        连续 raw
            -> 提取事件
            -> average reference / notch / band-pass / resample
            -> 按事件切 epoch
            -> 得到 trial 级 X
            -> trial-wise normalization
            -> whole-trial EEG
            -> 模型训练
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

    all_X, all_y = [], []
    all_subject_ids, all_session_ids = [], []
    all_sfreq = []
    for path in paths:
        subject_id, session_id = parse_bci2a_subject_session(path)
        # ----------------------------------------------------------
        # 第 1 步: 读取一个 .gdf 文件里的连续脑电
        #
        # raw 仍然是“连续时间轴”的 EEG，
        # 还不是 trial，也还没有切窗。
        # ----------------------------------------------------------
        raw = mne.io.read_raw_gdf(str(path), preload=True, verbose=False)
        file_sfreq = float(raw.info["sfreq"])

        # ----------------------------------------------------------
        # 第 2 步: 只保留 EEG 通道
        #
        # BCI2a 的 GDF 里可能同时带有 EOG/刺激等非 EEG 通道，
        # 这里只挑 EEG 通道，并限制最多取前 num_channels 个。
        # ----------------------------------------------------------
        picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False)
        if len(picks) >= num_channels:
            picks = picks[:num_channels]

        # ----------------------------------------------------------
        # 第 3 步: 先从原始连续 raw 中提取事件点
        #
        # events 是一个整数数组，形状通常是:
        #     [num_events, 3]
        #
        # 每一行 ev = [sample_index, 0, event_code_int]
        # 例如:
        #     [1250, 0, 7]
        #
        # 如果采样率是 250 Hz:
        #     sample_index=1250 表示事件发生在 1250 / 250 = 5.0 秒
        #
        # event_id 是一个字典:
        #     注释字符串 -> MNE 内部整数事件码
        # 例如可能类似:
        #     {"769": 7, "770": 8, "771": 9, "772": 10}
        # ----------------------------------------------------------
        events, event_id = mne.events_from_annotations(raw, verbose=False)

        # ----------------------------------------------------------
        # 第 4 步: 在连续 raw 上做预处理
        #
        # 这里还没有切 trial，
        # 所以滤波和重采样是在完整连续时间轴上进行的。
        #
        # 如果发生重采样，events 也会一起更新到新采样率坐标下。
        # ----------------------------------------------------------
        raw, file_sfreq_proc, events = preprocess_raw_mne(
            raw,
            target_sfreq=target_sfreq,
            use_avg_ref=use_avg_ref,
            notch_freq=notch_freq,
            bandpass_low=bandpass_low,
            bandpass_high=bandpass_high,
            events=events,
        )

        # ----------------------------------------------------------
        # 第 5 步: 只保留四类 MI 事件
        #
        # 官方 BCI2a 的 MI 类别事件通常用 769/770/771/772 表示。
        # 这里把它们映射成模型更方便用的 0/1/2/3 标签。
        #
        # selected_events:
        #     过滤后的事件位置，稍后用于切 epoch
        # selected_labels:
        #     与 selected_events 一一对应的类别标签
        # ----------------------------------------------------------
        selected_events = []
        selected_labels = []
        for ev in events:
            # ev 本身是一条事件记录:
            #   ev = [sample_index, 0, event_code_int]
            #
            # 例如:
            #   ev = [1250, 0, 7]
            #
            # 其中:
            #   ev[0] = 事件发生在第几个采样点
            #   ev[2] = MNE 内部事件码
            ann_name = None
            for k, v in event_id.items():
                # ev[2] 是 MNE 内部整数事件码，例如 7/8/9/10。
                # 我们要把它反查回原始注释字符串，例如 "769"。
                if v == ev[2]:
                    ann_name = k
                    break

            # 如果这个事件码在 event_id 里反查不到原始名字，就直接跳过。
            if ann_name is None:
                continue

            # 有些注释名可能不是裸 "769"，而是 "Event/769"，
            # 所以这里统一取最后一段来做匹配。
            ann_code = ann_name.split("/")[-1]

            # 只保留四类运动想象事件。
            if ann_code in label_event_codes:
                selected_events.append(ev)
                selected_labels.append(label_event_codes[ann_code])

        if not selected_events:
            print(f"[INFO] Skip {path.name}: unlabeled evaluation session.")
            continue

        selected_events = np.asarray(selected_events, dtype=int)
        selected_labels = np.asarray(selected_labels, dtype=np.int64)

        # ----------------------------------------------------------
        # 第 6 步: 以事件点为中心，把“已经预处理好的连续 raw”切成 trial
        #
        # tmin=0.5, tmax=2.5 的意思是:
        #   从“事件发生后 0.5 秒”开始截取
        #   一直到“事件发生后 2.5 秒”结束
        #
        # 注意:
        #   不是事件前 0.5 秒
        #   而是事件后 0.5 秒
        #
        # 所以 trial 的理论时间跨度是 2.0 秒。
        #
        # 如果采样率是 250 Hz，且事件发生在第 1250 个采样点:
        #   起点约为 1250 + 0.5 * 250 = 1375
        #   终点约为 1250 + 2.5 * 250 = 1875
        #
        # 因此这里切出来的单个 trial 形状是:
        #   [num_channels, num_timepoints]
        #
        # 而整个文件切出来后是:
        #   [num_trials_this_file, num_channels, num_timepoints]
        # ----------------------------------------------------------
        epochs = mne.Epochs(
            raw,
            selected_events,
            event_id=None,
            tmin=tmin,
            tmax=tmax,
            picks=picks,
            baseline=None,
            preload=True,
            verbose=False,
        )

        # 从 MNE 的 Epochs 容器里真正取出 trial 数组:
        #   X: [num_trials_this_file, num_channels, num_timepoints]
        X = epochs.get_data().astype(np.float32)

        # 这里不能简单写 selected_labels[:X.shape[0]]。
        # 因为如果有个别事件由于靠近文件边界而被 MNE 自动丢弃，
        # 被丢弃的不一定正好都在最后面。
        #
        # epochs.selection 给出“最终保留下来的 epoch 对应的是
        # 原 selected_events / selected_labels 里的哪些下标”，
        # 所以这样对齐才是严格正确的。
        y = selected_labels[epochs.selection]

        if X.shape[1] != num_channels:
            print(f"[WARN] Skip {path.name}: expected {num_channels} channels, got {X.shape[1]}.")
            continue

        all_sfreq.append(file_sfreq_proc)
        all_X.append(X)
        all_y.append(y)
        all_subject_ids.append(np.full(len(y), subject_id, dtype=np.int64))
        all_session_ids.append(np.full(len(y), session_id, dtype=np.int64))
        print(f"Loaded {path.name}: sfreq={file_sfreq} -> {file_sfreq_proc}, X={X.shape}, y={y.shape}")

    if not all_X:
        raise RuntimeError("No usable .gdf files parsed.")

    sfreq_values = sorted({round(v, 6) for v in all_sfreq})
    if len(sfreq_values) != 1:
        raise RuntimeError(f"Inconsistent sampling rates across GDF files: {sfreq_values}")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    subject_ids = np.concatenate(all_subject_ids, axis=0)
    session_ids = np.concatenate(all_session_ids, axis=0)
    if return_sfreq:
        return X, y, subject_ids, session_ids, float(sfreq_values[0])
    return X, y, subject_ids, session_ids


# ============================================================
# 3. KNN Physical Graph
#根据 EEG 电极在头皮上的空间位置，构造一个 KNN 物理图 Aphy，给后面的 Spiking GCN 使用。
# ============================================================

def bci2a_22_channel_coords():
    """
    Approximate 2D coordinates for BCI Competition IV 2a 22 EEG channels.

    Channel order:
    Fz,
    FC3, FC1, FCz, FC2, FC4,
    C5, C3, C1, Cz, C2, C4, C6,
    CP3, CP1, CPz, CP2, CP4,
    P1, Pz, P2,
    POz
    """
    names = [
        "Fz",
        "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
        "P1", "Pz", "P2",
        "POz"
    ]

    coords = np.array([
        [0,  3],
        [-3, 2], [-1, 2], [0, 2], [1, 2], [3, 2],
        [-5, 1], [-3, 1], [-1, 1], [0, 1], [1, 1], [3, 1], [5, 1],
        [-3, 0], [-1, 0], [0, 0], [1, 0], [3, 0],
        [-1, -1], [0, -1], [1, -1],
        [0, -2],
    ], dtype=np.float32)

    return names, coords

#这个函数是一个备用/debug 用的坐标生成函数，会把 N 个节点均匀分布在一个单位圆上。
def circle_coords(num_nodes: int):
    theta = np.linspace(0, 2 * np.pi, num_nodes, endpoint=False)
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
    return coords

#图会告诉 Spiking GCN 哪些通道应该互相传递和融合特征，哪些通道之间不直接传递。
#前面的 SWT/RSTC/RSTFC 主要提取“每个通道自己内部的时频特征”；KNN 图 + Spiking GCN 则让不同通道之间互相交流，从而建模“通道之间的空间关系”。
def build_knn_graph(coords: np.ndarray, k: int = 4):
    """
    根据电极空间坐标构图。

    输入:
        coords: [N, 2]

    输出:
        A_hat: [N, N]

    这里返回的是加自环并归一化后的邻接矩阵，可直接送入 GCN。

    直观上可以把它理解成：
        第 i 个通道会和它空间上最近的 k 个通道连边，
        然后再补上自己到自己的 self-loop。
    """
    N = coords.shape[0]
    #计算所有通道之间的距离，得到一个 [N, N] 的距离矩阵 dist，其中 dist[i, j] 是通道 i 和通道 j 之间的欧氏距离。
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    #创建空邻接矩阵，这一步创建一个全 0 矩阵，一开始表示所有通道之间都没有连接。
    A = np.zeros((N, N), dtype=np.float32)
    #每个通道连接最近的 k 个通道，注意这里 argsort 后第一个是自己，所以从第二个开始取 k 个。
    for i in range(N):
        nn_idx = np.argsort(dist[i])[1:k + 1]
        A[i, nn_idx] = 1.0

    # 把图变成无向图，即如果 i 连 j，那么 j 也连 i。
    A = np.maximum(A, A.T)

    # 加 self-loop，让每个节点也和自己连边。
    A = A + np.eye(N, dtype=np.float32)

    # Symmetric normalization: D^{-1/2} A D^{-1/2}
    #每个节点的度数就是它连接了多少个节点，包括自己（因为加了自环）。所以 deg[i] 就是第 i 个节点的度数。
    deg = A.sum(axis=1)
    #做 GCN 归一化，作用是防止连接多的节点数值过大。
    deg_inv_sqrt = np.power(deg + 1e-6, -0.5)
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt

    return torch.from_numpy(A_hat).float()


# ============================================================
# 4. Differentiable Haar SWT / MODWT-like Layer
#把每个 EEG window 的每个通道，从一条时间序列 [L] 变成一张多尺度小波时频图 [S, L]。用 4 种逐渐变大的时间尺度去分析 EEG 信号。
#普通 DWT 每分解一层会下采样，所以长度会变短；而这里的 SWT/MODWT 是不下采样的，所以每层分解后长度保持不变。
#标准 DWT 的 D1=L/2 是因为它不是普通 stride=1 卷积，而是“卷积之后再下采样 2 倍”，或者等价地用 stride=2。位置1: [x0, x1]位置2: [x2, x3]位置3: [x4, x5]，每次卷积后输出长度是 L/2；而 SWT/MODWT 的 D1=L 是因为它是 stride=1 卷积，并且在卷积前做 circular padding 来保持长度不变。
#Stationary Wavelet Transform-like，它不下采样，而是通过 dilation 扩大小波滤波器的感受野，所以每一层输出长度都保持为 L。
#circular padding + stride=1
# ============================================================

class TorchHaarSWT(nn.Module):
    """
    可微分的 Haar stationary wavelet transform 近似层。

    Input:
        x: [B, N, L]

    Output:
        coeffs: [B, N, S, L]
        S = levels + 1；S = 小波尺度数 + 1（因为还要加上最后的 approximation）
        details at each level + final approximation.

    This keeps the temporal length L at every scale.

    可以把输出理解成：
        对 batch 里的每个样本、每个通道，
        生成一张大小为 [S, L] 的时频图。

    所以整体上：
        [B, N, L] -> [B, N, S, L]
    """
    def __init__(self, levels: int = 4):
        super().__init__()
        self.levels = levels
        #定义了 Haar 小波的两个滤波器 low 和 high，分别用于提取 approximation 和 detail 系数。
        sqrt2 = math.sqrt(2.0)
        #low_filter / high_filter 是固定 Haar 小波滤波器不会被 optimizer 更新，所以用 register_buffer 注册成模型的 buffer，这样它们会随模型一起移动到 GPU，但不会被当成可训练参数。
        #[1/√2, 1/√2] 是 Haar 小波的 low-pass 滤波器系数，表示对相邻两个时间点取平均，从而得到 approximation。
        # [1/√2, -1/√2] 是 high-pass 滤波器系数，表示对相邻两个时间点取差分，从而得到 detail。
        low = torch.tensor([1.0 / sqrt2, 1.0 / sqrt2]).view(1, 1, 2)
        high = torch.tensor([1.0 / sqrt2, -1.0 / sqrt2]).view(1, 1, 2)

        self.register_buffer("low_filter", low)
        self.register_buffer("high_filter", high)

    def forward(self, x: torch.Tensor):
        # x: [B, N, L]
        # B = batch size
        # N = channel/node 数
        # L = 时间长度
        B, N, L = x.shape

        # 先把 batch 维和通道维合并，逐通道做 1D 小波卷积：[32, 22, 256]→ [704, 1, 256]
        # 把每个样本的每个 EEG 通道都当成一条独立的一维信号，逐通道做小波卷积。也就是说，它不会混合不同 EEG 通道。通道之间的关系是后面的 Spiking GCN 负责建模的。
        #   [B, N, L] -> [B*N, 1, L]
        a = x.reshape(B * N, 1, L)  # [B*N, 1, L]

        coeffs = []
        for level in range(self.levels):
            #level 0: dilation = 1；level 1: dilation = 2；level 2: dilation = 4；level 3: dilation = 8
            #dilation 越大，滤波器看的时间间隔越大。dilation=1：看很短的局部变化；dilation=8：看更长时间范围的变化。这就是多尺度分析。
            dilation = 2 ** level#任何非 0 数的 0 次方都是 1

            # Circular padding to keep length unchanged.
            #从序列末尾拿一部分值，补到序列开头，形成循环卷积，这样卷积后输出的长度仍然是 L。
            #Conv1d 的输出长度大致是：Lout	​=Lin+padding−dilation
            #为什么不用 zero padding？因为 zero padding 会在序列边界引入不自然的零值，可能会干扰卷积结果；而 circular padding 则更适合周期性信号，可以更自然地处理边界问题。
            a_pad = F.pad(a, (dilation, 0), mode="circular")

            # [B*N, 1, L] -> [B*N, 1, L]
            #dilation=2 的意思是卷积核两个点之间隔开 1 个位置。[x0, x1, x2, x3, x4]，dilation=2 的卷积核在 x0 上时会覆盖 x0 和 x2，在 x1 上时会覆盖 x1 和 x3，在 x2 上时会覆盖 x2 和 x4，以此类推。这样就实现了多尺度分析。
            #如果不 padding，dilation=2 的卷积核能滑动的位置就会变少，输出长度会变短；但加了 circular padding 后，卷积核在序列开头也能正常工作，输出长度保持不变。
            #左边 circular 补 2 个:[x3, x4, x0, x1, x2, x3, x4]，刚好滑 5 次。所以输出长度还是 5。
            #前面的 low = torch.tensor(...) / high = torch.tensor(...) 是“定义小波滤波器”；后面的 F.conv1d(...) 是“用这些滤波器去处理 EEG 信号，得到小波系数”。
            low = F.conv1d(a_pad, self.low_filter, dilation=dilation)
            high = F.conv1d(a_pad, self.high_filter, dilation=dilation)
            #a = [x0, x1, x2, x3, x4]如果 dilation=1，low_filter 会看相邻两个点：[x4, x0][x0, x1][x1, x2][x2, x3][x3, x4]；如果 dilation=2，low_filter 会看隔一个点的两个点：[x3, x0][x4, x1][x0, x2][x1, x3][x2, x4]；如果 dilation=4，low_filter 会看隔三个点的两个点：[x0, x0][x1, x1][x2, x2][x3, x3][x4, x4]（因为 circular padding 的关系）。high_filter 也是一样的，只不过它是取差分，所以会捕捉不同的细节信息。
            #然后计算类似：low[0] = (x4 + x0) / √2 low[1] = (x0 + x1) / √2 ... high[0] = (x4 - x0) / √2 high[1] = (x0 - x1) / √2 ...




            coeffs.append(high)#high 是当前 level 的 detail 小波系数，它捕捉了当前尺度下的细节信息。
            a = low#low 是当前 level 的 approximation，会继续进入下一层，被进一步分解成更粗糙的 approximation 和 detail。
            #原始信号，最后保留：D1, D2, D3, D4, A4
                #→ level 1: 得到 D1 和 A1
                #→ level 2: 对 A1 再分解，得到 D2 和 A2
                #→ level 3: 对 A2 再分解，得到 D3 和 A3
                #→ level 4: 对 A3 再分解，得到 D4 和 A4
        coeffs.append(a)

        # 把每一层 detail 和最终 approximation 沿“尺度维”拼接:
        # [B*N, 1, L] * S -> [B*N, S, L]
        out = torch.cat(coeffs, dim=1)

        # 再还原成 batch x channel x scale x time
        # [B*N, S, L] -> [B, N, S, L]
        out = out.reshape(B, N, self.levels + 1, L)
        return out


# ============================================================
# 5. Residual Spiking Conv Blocks
# ============================================================

class ResidualSpikingConv2DBlock(nn.Module):
    """
    残差式脉冲 Conv2D 模块。

    Input:
        x: [T, B, C, H, W]

    Output:
        y: [T, B, C_out, H, W]

    注意：
        这里虽然叫 Conv2D，但外面还包了一层脉冲时间维 T，
        所以真正输入其实是 5 维张量 [T, B, C, H, W]。
    """
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Tuple[int, int],
        padding: Tuple[int, int],
        threshold=1.0,
        decay=0.5,
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)

        if in_ch != out_ch:
            self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            self.proj_bn = nn.BatchNorm2d(out_ch)
        else:
            self.proj = None

        self.lif = MultiStepLIF(threshold=threshold, decay=decay)

    def forward(self, x: torch.Tensor):
        # x: [T, B, C, H, W]
        T, B, C, H, W = x.shape

        # Conv2d / BatchNorm2d 按常规 4D 张量处理，所以先把 T 和 B 合并:
        # [T, B, C, H, W] -> [T*B, C, H, W]
        x_flat = x.reshape(T * B, C, H, W)

        y = self.conv(x_flat)  # [T*B, C, H, W] -> [T*B, C_out, H_out, W_out]
        y = self.bn(y)         # [T*B, C_out, H_out, W_out]
        #如果输入通道数和输出通道数不一样，就用 1x1 卷积做一个线性投影，把输入 x_flat 从 C 维投影到 C_out 维，这样才能和 y 的维度匹配，进行残差连接。
        if self.proj is not None:
            res = self.proj_bn(self.proj(x_flat))
        #如果 in_ch == out_ch，就不需要 projection，直接用原输入：
        else:
            res = x_flat
        
        #1. 保留原始小波特征；2. 避免深层网络信息丢失；3. 让 SNN 更容易训练；4. 缓解 LIF 后 spike 过稀疏的问题
        y = y + res
        _, C_out, H_out, W_out = y.shape
        y = y.reshape(T, B, C_out, H_out, W_out)  # [T, B, C_out, H_out, W_out]

        # 最后再在“脉冲时间维 T”上做 LIF 发放:
        # [T, B, C_out, H_out, W_out] -> [T, B, C_out, H_out, W_out]
        y = self.lif(y)  # [T, B, C_out, H_out, W_out]
        return y


class SpikingTimeFrequencyStem(nn.Module):
    """
    动态图版本的时频节点编码器。

    和原始版本最大的区别：
        原始版本会对整张 [S, L] 时频图做全局池化，直接得到每个通道一个整体向量：
            [B, N, S, L] -> [T_s, B, N, D]
        这样时间维 L 被提前压掉，后面的 GCN 只能做静态图。

        这个版本不会把时间维整体池化掉，而是先把时间维压成 K 个 temporal bins：
            [B, N, S, L] -> [K, B, N, D]
        其中第 k 个 bin 表示一个短时间段内每个 EEG 通道的节点特征。

    因此后面的动态图 GCN 可以在每个 bin 内构造一个 A_k：
        第 k 个时间段：不同通道之间如何协同。

    Input:
        coeffs: [B, N, S, L]

    Output:
        node_spikes: [K, B, N, D]
        node_pre:    [K, B, N, D]
    """
    def __init__(
        self,
        scales: int,
        temporal_bins: int = 8,
        hidden_ch: int = 32,
        out_dim: int = 128,
        threshold=1.0,
        decay=0.5,
    ):
        super().__init__()

        self.scales = scales
        self.temporal_bins = temporal_bins

        # 先在每个通道自己的小波时频图上做局部特征提取。
        # 注意：这里仍然是逐 EEG 通道处理，不混合 EEG 通道。
        # 跨通道协同由后面的 DynamicSpikingGCNEncoder 完成。
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, hidden_ch, kernel_size=(1, 7), padding=(0, 3), bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.GELU(),
        )
        self.tf_conv = nn.Sequential(
            nn.Conv2d(hidden_ch, 64, kernel_size=(3, 5), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        # 只沿时间维压成 K 个 temporal bins，完整保留尺度维 S。
        self.temporal_pool = nn.AdaptiveAvgPool2d((scales, temporal_bins))
        self.fc = nn.Linear(64 * scales, out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)
        self.lif = MultiStepLIF(threshold=threshold, decay=decay)

    def forward(self, coeffs: torch.Tensor):
        # coeffs: [B, N, S, L]
        B, N, S, L = coeffs.shape
        if S != self.scales:
            raise ValueError(f"Expected {self.scales} wavelet scales, got {S}.")

        # 每个样本的每个 EEG 通道，单独作为一张 [S, L] 时频图处理：
        # [B, N, S, L] -> [B*N, 1, S, L]
        x = coeffs.reshape(B * N, 1, S, L)

        # 局部时频特征：
        # [B*N, 1, S, L] -> [B*N, 64, S, L]
        x = self.temporal_conv(x)
        x = self.tf_conv(x)

        # 只把时间维 L 压成 K 个 temporal bins，完整保留尺度维 S：
        # [B*N, 64, S, L] -> [B*N, 64, S, K]
        x = self.temporal_pool(x)
        K = x.shape[-1]

        # 每个 temporal bin 拼接所有尺度信息，再映射到节点维 D：
        # [B*N, 64, S, K] -> [B*N, K, 64*S]
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.reshape(B, N, K, 64 * self.scales).permute(0, 2, 1, 3).contiguous()

        # 投影到节点维度 D：
        # [B, K, N, 64*S] -> [B, K, N, D]
        x_flat = x.reshape(B * K * N, 64 * self.scales)
        x_flat = self.fc(x_flat)
        x_flat = self.bn(x_flat)
        node_pre = x_flat.reshape(B, K, N, -1).permute(1, 0, 2, 3).contiguous()
        # node_pre: [K, B, N, D]

        # LIF 沿真实 temporal bins 积分发放：
        # 这里的第 0 维 K 不再是人工 repeat 的 sim_steps，而是真实短时间段。
        node_spikes = self.lif(node_pre)  # [K, B, N, D]
        return node_spikes, node_pre


class FilterBankBandPowerStem(nn.Module):
    """
    Filter-bank log-bandpower node encoder.

    Input:
        x: [B, N, L]

    Output:
        node_spikes: [K, B, N, D]
        node_pre:    [K, B, N, D]

    It keeps all EEG electrodes as graph nodes. For each temporal bin, every
    node receives F filter-bank log-power features, then a shared linear layer
    maps them to D-dimensional node features.
    """
    def __init__(
        self,
        num_channels: int,
        temporal_bins: int = 8,
        out_dim: int = 128,
        sfreq: float = 250.0,
        bands: Tuple[Tuple[float, float], ...] = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0)),
        window_sec: float = 1.0,
        step_sec: float = 0.5,
        window_mode: str = "sliding",
        threshold=1.0,
        decay=0.5,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.temporal_bins = temporal_bins
        self.sfreq = float(sfreq)
        self.bands = tuple((float(low), float(high)) for low, high in bands)
        self.window_sec = float(window_sec)
        self.step_sec = float(step_sec)
        self.window_mode = window_mode
        if self.window_mode not in ("sliding", "chunk"):
            raise ValueError(f"Unknown bandpower window_mode: {window_mode}")
        if self.window_mode == "sliding" and (self.window_sec <= 0 or self.step_sec <= 0):
            raise ValueError("Sliding bandpower windows require positive window_sec and step_sec.")
        self.fc = nn.Linear(len(self.bands), out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)
        self.lif = MultiStepLIF(threshold=threshold, decay=decay)

    def _iter_windows(self, x: torch.Tensor):
        L = x.shape[-1]
        if self.window_mode == "chunk":
            if L < self.temporal_bins:
                raise ValueError(f"Expected trial length >= temporal_bins, got L={L}, K={self.temporal_bins}.")
            return list(torch.chunk(x, self.temporal_bins, dim=-1))

        win_len = max(2, int(round(self.window_sec * self.sfreq)))
        step_len = max(1, int(round(self.step_sec * self.sfreq)))
        if L < win_len:
            raise ValueError(f"Expected trial length >= bandpower window length, got L={L}, window={win_len}.")

        chunks = []
        start = 0
        while start + win_len <= L:
            chunks.append(x[..., start:start + win_len])
            start += step_len
        if not chunks:
            raise ValueError("No sliding bandpower windows were generated.")
        return chunks

    def forward(self, x: torch.Tensor):
        # x: [B, N, L]
        if x.ndim != 3:
            raise ValueError(f"Expected x [B, N, L], got {tuple(x.shape)}.")
        B, N, L = x.shape
        if N != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {N}.")

        chunks = self._iter_windows(x)
        bin_features = []
        for chunk in chunks:
            bin_len = chunk.shape[-1]
            window = torch.hann_window(bin_len, device=x.device, dtype=x.dtype).view(1, 1, bin_len)
            fft = torch.fft.rfft(chunk * window, dim=-1)
            power = fft.real.pow(2) + fft.imag.pow(2)
            freqs = torch.fft.rfftfreq(bin_len, d=1.0 / self.sfreq).to(device=x.device)

            band_power = []
            for low, high in self.bands:
                mask = (freqs >= low) & (freqs < high)
                if not bool(mask.any()):
                    p = power.new_zeros(B, N)
                else:
                    p = power[..., mask].mean(dim=-1)
                band_power.append(torch.log(p + 1e-6))
            bin_features.append(torch.stack(band_power, dim=-1))  # [B, N, F]

        features = torch.stack(bin_features, dim=0)  # [K, B, N, F]
        K, B, N, Fdim = features.shape
        flat = features.reshape(K * B * N, Fdim)
        flat = self.fc(flat)
        flat = self.bn(flat)
        node_pre = flat.reshape(K, B, N, -1)
        node_spikes = self.lif(node_pre)
        return node_spikes, node_pre


class FilterBankBinConvStem(nn.Module):
    """
    Filter-bank + temporal-bin Conv2D node encoder.

    Input:
        x: [B, N, L]

    Output:
        node_spikes: [K, B, N, D]
        node_pre:    [K, B, N, D]

    This keeps every electrode as a graph node. For each electrode, it builds a
    compact band-time map [F, K], applies a shared Conv2D inside that map, then
    emits one node feature for each temporal bin. Cross-electrode interaction is
    still handled by the following Spiking GCN.
    """
    def __init__(
        self,
        num_channels: int,
        temporal_bins: int = 8,
        out_dim: int = 128,
        sfreq: float = 250.0,
        bands: Tuple[Tuple[float, float], ...] = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0)),
        window_sec: float = 1.0,
        step_sec: float = 0.5,
        window_mode: str = "sliding",
        hidden_ch: int = 32,
        threshold=1.0,
        decay=0.5,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.temporal_bins = temporal_bins
        self.sfreq = float(sfreq)
        self.bands = tuple((float(low), float(high)) for low, high in bands)
        self.window_sec = float(window_sec)
        self.step_sec = float(step_sec)
        self.window_mode = window_mode
        if self.window_mode not in ("sliding", "chunk"):
            raise ValueError(f"Unknown bandpower window_mode: {window_mode}")
        if self.window_mode == "sliding" and (self.window_sec <= 0 or self.step_sec <= 0):
            raise ValueError("Sliding bandpower windows require positive window_sec and step_sec.")

        # Shared across electrodes: learn local mu/beta temporal patterns per node.
        self.bin_conv = nn.Sequential(
            nn.Conv2d(1, hidden_ch, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.GELU(),
            nn.Conv2d(hidden_ch, 64, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.fc = nn.Linear(64 * len(self.bands), out_dim, bias=False)
        self.bn = nn.BatchNorm1d(out_dim)
        self.lif = MultiStepLIF(threshold=threshold, decay=decay)

    def _iter_windows(self, x: torch.Tensor):
        L = x.shape[-1]
        if self.window_mode == "chunk":
            if L < self.temporal_bins:
                raise ValueError(f"Expected trial length >= temporal_bins, got L={L}, K={self.temporal_bins}.")
            return list(torch.chunk(x, self.temporal_bins, dim=-1))

        win_len = max(2, int(round(self.window_sec * self.sfreq)))
        step_len = max(1, int(round(self.step_sec * self.sfreq)))
        if L < win_len:
            raise ValueError(f"Expected trial length >= bandpower window length, got L={L}, window={win_len}.")

        chunks = []
        start = 0
        while start + win_len <= L:
            chunks.append(x[..., start:start + win_len])
            start += step_len
        if not chunks:
            raise ValueError("No sliding bandpower windows were generated.")
        return chunks

    def _bandpower_bins(self, x: torch.Tensor):
        chunks = self._iter_windows(x)
        bin_features = []
        for chunk in chunks:
            bin_len = chunk.shape[-1]
            window = torch.hann_window(bin_len, device=x.device, dtype=x.dtype).view(1, 1, bin_len)
            fft = torch.fft.rfft(chunk * window, dim=-1)
            power = fft.real.pow(2) + fft.imag.pow(2)
            freqs = torch.fft.rfftfreq(bin_len, d=1.0 / self.sfreq).to(device=x.device)

            band_power = []
            for low, high in self.bands:
                mask = (freqs >= low) & (freqs < high)
                if not bool(mask.any()):
                    p = power.new_zeros(x.shape[0], x.shape[1])
                else:
                    p = power[..., mask].mean(dim=-1)
                band_power.append(torch.log(p + 1e-6))
            bin_features.append(torch.stack(band_power, dim=-1))  # [B, N, F]
        return torch.stack(bin_features, dim=0)  # [K, B, N, F]

    def forward(self, x: torch.Tensor):
        # x: [B, N, L]
        if x.ndim != 3:
            raise ValueError(f"Expected x [B, N, L], got {tuple(x.shape)}.")
        B, N, _ = x.shape
        if N != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {N}.")

        features = self._bandpower_bins(x)  # [K, B, N, F]
        K, B, N, Fdim = features.shape

        # [K, B, N, F] -> [B*N, 1, F, K]
        band_time = features.permute(1, 2, 3, 0).contiguous()
        band_time = band_time.reshape(B * N, 1, Fdim, K)

        # Conv over every electrode's band-time map, without mixing electrodes.
        y = self.bin_conv(band_time)  # [B*N, 64, F, K]

        # Emit one node feature per temporal bin:
        # [B*N, 64, F, K] -> [K, B, N, 64*F]
        y = y.permute(0, 3, 1, 2).contiguous()
        y = y.reshape(B, N, K, 64 * Fdim).permute(2, 0, 1, 3).contiguous()

        flat = y.reshape(K * B * N, 64 * Fdim)
        flat = self.fc(flat)
        flat = self.bn(flat)
        node_pre = flat.reshape(K, B, N, -1)
        node_spikes = self.lif(node_pre)
        return node_spikes, node_pre



# ============================================================
# 6. Residual Spiking GCN Encoder
# ============================================================

class ResidualSpikingGCNBlock(nn.Module):
    """
    残差式脉冲 GCN 模块。

    Input:
        x: [T_s, B, N, D_in]
        A_hat: [N, N]

    Output:
        spikes:     [T_s, B, N, D_out]
        pre_spike:  [T_s, B, N, D_out]

    这个模块可以理解成：
        对每个脉冲时间步 t，
        在图的节点维 N 上做一次消息传播。

    输入/输出都保留时间维 T_s，不会把不同时间步混在一起。
    """
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        threshold=1.0,
        decay=0.5,
    ):
        super().__init__()

        self.linear = nn.Linear(dim_in, dim_out, bias=False)
        self.bn = nn.BatchNorm1d(dim_out)

        if dim_in != dim_out:
            self.res_proj = nn.Linear(dim_in, dim_out, bias=False)
        else:
            self.res_proj = None

        self.lif = MultiStepLIF(threshold=threshold, decay=decay)

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor):
        # x: [T, B, N, D]
        residual = self.res_proj(x) if self.res_proj is not None else x
        
        #图聚合：最核心的一步
        # 在节点维做图聚合，A_hat[i, j] 表示 j -> i 的贡献:
        # [N, N] x [T, B, N, D] -> [T, B, N, D]
        y = torch.einsum("ij,tbjd->tbid", A_hat, x)

        # 节点特征线性变换:
        # [T, B, N, D_in] -> [T, B, N, D_out]
        y = self.linear(y)

        T, B, N, D = y.shape
        y_flat = y.reshape(T * B * N, D)  # [T*B*N, D]
        # BatchNorm1d 只能处理 2D 张量，所以先把 T、B、N 维合并成一个维度，再做 BN，再还原回来。
        #对 GCN 聚合 + Linear 之后的节点特征做 Batch Normalization，让特征数值更稳定。
        #BN 帮助把进入 LIF 的电流调到一个比较合理的范围，避免 spike activity 过强或过弱。
        y_flat = self.bn(y_flat)          # [T*B*N, D]
        y = y_flat.reshape(T, B, N, D)    # [T, B, N, D]

        y = y + residual
        pre_spike = y
        spikes = self.lif(pre_spike)  # [T, B, N, D]
        return spikes, pre_spike

#一层 GCN 只能聚合 一跳邻居。比如 C3 的邻居是：C1, C5, FC3, CP3那么第 1 层后，C3 会融合这些邻居的信息。两层 GCN 后，C3 不仅能看到直接邻居，还能间接看到邻居的邻居。
#所以多层 GCN 可以让每个节点看到更大范围的图结构信息，从而建模更复杂的空间关系。让 EEG 通道特征从局部邻近关系，逐渐扩展到更大范围的脑区空间关系。
class SpikingGCNEncoder(nn.Module):
    """
    多层 GCN 堆叠后的编码器。

    维度在每一层之间保持不变：
        输入:  [T_s, B, N, D]
        第1层: [T_s, B, N, D]
        第2层: [T_s, B, N, D]
        ...
        输出:  [T_s, B, N, D]
        以及最后一层的连续 pre-LIF 特征，供监督分类头使用
    """
    def __init__(
        self,
        dim: int = 128,
        num_layers: int = 3,
        threshold=1.0,
        decay=0.5,
    ):
        super().__init__()

        self.blocks = nn.ModuleList([
            ResidualSpikingGCNBlock(
                dim_in=dim,
                dim_out=dim,
                threshold=threshold,
                decay=decay,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor):
        # x: [T_s, B, N, D]
        pre_spike = x
        for block in self.blocks:
            x, pre_spike = block(x, A_hat)
        # x: [T_s, B, N, D]
        # pre_spike: [T_s, B, N, D]
        return x, pre_spike


class DynamicGraphBuilder(nn.Module):
    """
    根据每个 temporal bin 内的节点脉冲/特征动态构图。

    输入:
        x: [K, B, N, D]

    输出:
        A: [K, B, N, N]

    含义:
        A[k, b, i, j] 表示第 b 个样本在第 k 个时间段内，
        第 j 个 EEG 通道对第 i 个 EEG 通道的动态影响强度。

    默认使用 spike/feature synchrony 构图：
        两个通道的节点向量越相似，它们在当前时间段的边权越大。
    """
    def __init__(
        self,
        dim: int,
        temperature: float = 0.2,
        topk: int = 0,
        static_graph_weight: float = 0.15,
    ):
        super().__init__()
        self.temperature = temperature
        self.topk = topk
        self.static_graph_weight = static_graph_weight
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, A_static: Optional[torch.Tensor] = None):
        # x: [K, B, N, D]
        K, B, N, D = x.shape
        q = F.normalize(self.q_proj(x), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x), dim=-1, eps=1e-6)

        # 动态功能连接分数：同一个 bin 内，所有通道两两计算相似度。
        # scores: [K, B, N, N]
        scores = torch.einsum("kbid,kbjd->kbij", q, k) / max(self.temperature, 1e-6)

        # 可选：只保留每个节点最相关的 top-k 个动态邻居，减少噪声边。
        if self.topk is not None and self.topk > 0 and self.topk < N:
            vals, idx = scores.topk(self.topk, dim=-1)
            mask = torch.full_like(scores, float("-inf"))
            mask.scatter_(-1, idx, vals)
            scores = mask

        A_dyn = torch.softmax(scores, dim=-1)  # row-normalized, [K, B, N, N]

        # 加 self-loop，防止动态构图早期过度依赖错误邻居。
        eye = torch.eye(N, device=x.device, dtype=x.dtype).view(1, 1, N, N)
        A_dyn = A_dyn + eye
        A_dyn = A_dyn / (A_dyn.sum(dim=-1, keepdim=True) + 1e-6)

        # 可选融合物理 KNN 图：
        # A_static 是电极几何邻接，A_dyn 是当前 bin 的功能连接。
        if A_static is not None and self.static_graph_weight > 0:
            A_s = A_static.to(device=x.device, dtype=x.dtype)
            if A_s.shape != (N, N):
                raise ValueError(f"Expected A_static [{N}, {N}], got {tuple(A_s.shape)}.")
            A_s = A_s / (A_s.sum(dim=-1, keepdim=True) + 1e-6)
            A_s = A_s.view(1, 1, N, N)
            alpha = self.static_graph_weight
            A = (1.0 - alpha) * A_dyn + alpha * A_s
            A = A / (A.sum(dim=-1, keepdim=True) + 1e-6)
        else:
            A = A_dyn

        return A


class DynamicSpikingGCNBlock(nn.Module):
    """
    动态脉冲 GCN block。

    输入:
        x: [K, B, N, D]
        A: [K, B, N, N]

    先在每个 bin 内做空间图聚合：
        同一时间段，看不同通道如何协同。

    再用 LIF 沿 K 个 temporal bins 积分：
        同一通道，看不同时间如何演化。
    """
    def __init__(self, dim: int, threshold=1.0, decay=0.5):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.lif = MultiStepLIF(threshold=threshold, decay=decay)

    def forward(self, x: torch.Tensor, A: torch.Tensor):
        # x: [K, B, N, D]
        # A: [K, B, N, N]
        residual = x

        # 每个 temporal bin 内独立做空间聚合：
        # A[k,b,i,j] 表示 j -> i 的贡献。
        y = torch.einsum("kbij,kbjd->kbid", A, x)
        y = self.linear(y)

        K, B, N, D = y.shape
        y_flat = y.reshape(K * B * N, D)
        y_flat = self.bn(y_flat)
        y = y_flat.reshape(K, B, N, D)

        pre_spike = y + residual
        # pre_spike 是 LIF 前的连续特征，供下一层动态图构建使用。
        spikes = self.lif(pre_spike)  # LIF 沿 K 个真实时间 bin 积分
        return spikes, pre_spike


class DynamicSpikingGCNEncoder(nn.Module):
    """
    多层动态图脉冲 GCN。

    每一层都根据当前连续 pre-spike 特征重新构造 A_k，
    同时保留 spike 特征作为 Spiking GCN 的消息传播输入。
    这样图结构会随时间 bin 和层数变化，但不会被稀疏 spike 直接限制。
    """
    def __init__(
        self,
        dim: int = 128,
        num_layers: int = 3,
        threshold=1.0,
        decay=0.5,
        graph_temperature: float = 0.2,
        graph_topk: int = 0,
        static_graph_weight: float = 0.15,
    ):
        super().__init__()
        self.graph_builders = nn.ModuleList([
            DynamicGraphBuilder(
                dim=dim,
                temperature=graph_temperature,
                topk=graph_topk,
                static_graph_weight=static_graph_weight,
            )
            for _ in range(num_layers)
        ])
        self.blocks = nn.ModuleList([
            DynamicSpikingGCNBlock(dim=dim, threshold=threshold, decay=decay)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        spike_x: torch.Tensor,
        graph_x: Optional[torch.Tensor] = None,
        A_static: Optional[torch.Tensor] = None,
    ):
        """
        spike_x:
        [K, B, N, D]，用于 Spiking GCN 消息传播的 spike 特征。

        graph_x:
        [K, B, N, D]，用于动态图构建的连续 pre-spike 特征。
        若为 None，则回退到 spike_x。

        A_static:
        [N, N]，物理 KNN 图，可选。
        """
        if graph_x is None:
            graph_x = spike_x
        if graph_x.shape != spike_x.shape:
            raise ValueError(
                f"Expected graph_x to have shape {tuple(spike_x.shape)}, "
                f"got {tuple(graph_x.shape)}."
            )

        x = spike_x
        graph_feat = graph_x
        pre_spike = graph_feat
        last_A = None

        graph_entropy = spike_x.new_tensor(0.0)
        graph_smoothness = spike_x.new_tensor(0.0)
        num_graphs = 0

        for builder, block in zip(self.graph_builders, self.blocks):
            # 1. 当前层动态构图：用连续 pre-spike 特征，避免稀疏 spike 破坏相似度。
            # last_A: [K, B, N, N]
            # A_static 是物理 KNN 图，提供稳定的空间先验，防止动态图过早收敛到错误结构。
            last_A = builder(graph_feat, A_static=A_static)

            # 2. 相邻 temporal bins 的动态图平滑正则
            # 注意：这里用 sum(dim=(-1, -2))，不要用全局 mean。
            # 否则 22x22 条边会被全部平均，smoothness 会非常小。
            if last_A.shape[0] > 1:
                graph_smoothness = graph_smoothness + (
                    (last_A[1:] - last_A[:-1])
                    .pow(2)
                    .sum(dim=(-1, -2))   # 对 N x N 所有边的变化求和
                    .mean()              # 再对 temporal gaps 和 batch 求平均
                )

            # 3. 图熵，只用于监控动态图是否过于平均或过于尖锐
            graph_entropy = graph_entropy + (
                -(last_A * (last_A + 1e-8).log()).sum(dim=-1).mean())

            num_graphs += 1

            # 4. 动态图 GCN
            x, pre_spike = block(x, last_A)
            graph_feat = pre_spike

        if num_graphs > 0:
            graph_entropy = graph_entropy / num_graphs
            graph_smoothness = graph_smoothness / num_graphs

        return x, pre_spike, last_A, graph_entropy, graph_smoothness


class DynamicANNGCNBlock(nn.Module):
    """
    Dynamic continuous GCN block used for ANN ablation.

    It keeps the same dynamic graph input as the spiking block, but replaces
    LIF spike generation with a continuous residual MLP-style activation.
    """
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, A: torch.Tensor):
        # x: [K, B, N, D]
        # A: [K, B, N, N]
        residual = x
        y = torch.einsum("kbij,kbjd->kbid", A, x)
        y = self.linear(y)

        K, B, N, D = y.shape
        y_flat = y.reshape(K * B * N, D)
        y_flat = self.bn(y_flat)
        y = y_flat.reshape(K, B, N, D)

        y = F.gelu(y)
        y = self.dropout(y)
        out = self.norm(y + residual)
        return out, out


class DynamicANNGCNEncoder(nn.Module):
    """
    ANN GCN ablation of DynamicSpikingGCNEncoder.

    Dynamic graph construction is identical and still uses continuous
    pre-activation features. The message-passing state is also continuous,
    allowing us to test whether LIF/spike dynamics are the bottleneck.
    """
    def __init__(
        self,
        dim: int = 128,
        num_layers: int = 3,
        graph_temperature: float = 0.2,
        graph_topk: int = 0,
        static_graph_weight: float = 0.15,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.graph_builders = nn.ModuleList([
            DynamicGraphBuilder(
                dim=dim,
                temperature=graph_temperature,
                topk=graph_topk,
                static_graph_weight=static_graph_weight,
            )
            for _ in range(num_layers)
        ])
        self.blocks = nn.ModuleList([
            DynamicANNGCNBlock(dim=dim, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        spike_x: torch.Tensor,
        graph_x: Optional[torch.Tensor] = None,
        A_static: Optional[torch.Tensor] = None,
    ):
        if graph_x is None:
            graph_x = spike_x
        if graph_x.shape != spike_x.shape:
            raise ValueError(
                f"Expected graph_x to have shape {tuple(spike_x.shape)}, "
                f"got {tuple(graph_x.shape)}."
            )

        x = graph_x
        graph_feat = graph_x
        last_A = None

        graph_entropy = graph_x.new_tensor(0.0)
        graph_smoothness = graph_x.new_tensor(0.0)
        num_graphs = 0

        for builder, block in zip(self.graph_builders, self.blocks):
            last_A = builder(graph_feat, A_static=A_static)

            if last_A.shape[0] > 1:
                graph_smoothness = graph_smoothness + (
                    (last_A[1:] - last_A[:-1])
                    .pow(2)
                    .sum(dim=(-1, -2))
                    .mean()
                )

            graph_entropy = graph_entropy + (
                -(last_A * (last_A + 1e-8).log()).sum(dim=-1).mean()
            )
            num_graphs += 1

            x, graph_feat = block(x, last_A)

        if num_graphs > 0:
            graph_entropy = graph_entropy / num_graphs
            graph_smoothness = graph_smoothness / num_graphs

        # Return continuous features in both slots so downstream cluster/readout
        # code is unchanged. This makes ann vs spiking a clean encoder ablation.
        return x, graph_feat, last_A, graph_entropy, graph_smoothness



# ============================================================
# 7. Spike-WTA Clustering Head
# ============================================================

class SpikeWTAClusteringHead(nn.Module):
    """
    基于 prototype 的 Spike-WTA 聚类/分类头。

    Input:
        h: [T_s, B, N, D]

    Output:
        logits: [B, K]
        counts: [B, K]

    这里做的事可以分成三步：
        1. 每个节点特征和 K 个 prototype 计算相似度
        2. 在每个脉冲时间步上做一次 WTA 竞争
        3. 把时间维 T_s 和节点维 N 上的投票累加成最终 cluster 分数

    所以：
        [T_s, B, N, D] -> [B, K]
    """
    def __init__(
        self,
        dim: int = 128,
        num_clusters: int = 4,
        threshold: float = 0.5,
        decay: float = 0.5,
        gamma: float = 2.0,
        beta_inhibit: float = 0.5,
        eta_mem: float = 0.1,
        alpha: float = 4.0,
    ):
        super().__init__()

        self.dim = dim
        self.num_clusters = num_clusters
        self.threshold = threshold
        self.decay = decay
        self.gamma = gamma
        self.beta_inhibit = beta_inhibit
        self.eta_mem = eta_mem
        self.alpha = alpha
        #cluster 0，1， 2，3 有一个 128 维中心向量，这些中心向量是可训练的参数，模型会学习把它们调整到合适的位置，让不同类别的节点特征能更好地聚集在对应的 prototype 周围。
        self.prototypes = nn.Parameter(torch.randn(num_clusters, dim) * 0.02)
    #让不同 cluster prototypes 不要太像。如果 prototypes 之间太相似，模型就很难区分不同的 cluster，导致聚类效果不好。通过增加一个 prototype separation loss，可以鼓励模型把 prototypes 分散开来，从而让不同 cluster 更容易区分。
    def prototype_separation_loss(self):
        p = F.normalize(self.prototypes, dim=-1)
        sim = p @ p.t()
        eye = torch.eye(sim.shape[0], device=sim.device)
        off_diag = sim * (1.0 - eye)
        return (off_diag ** 2).sum() / (self.num_clusters * (self.num_clusters - 1) + 1e-6)

    def forward(self, h: torch.Tensor):
        # h: [T, B, N, D]
        T, B, N, D = h.shape
        K = self.num_clusters
        #forward() 第一步：归一化特征和 prototype，计算相似度电流 current
        h_norm = F.normalize(h, dim=-1, eps=1e-6)
        p_norm = F.normalize(self.prototypes, dim=-1, eps=1e-6)

        # 计算每个节点特征对每个 prototype 的相似度电流:
        # [T, B, N, D] x [K, D] -> [T, B, N, K]
        #gamma 是放大系数，可以让相似度分数更大，增强 WTA 竞争的效果。因为 WTA 机制会让每个节点在每个时间步只能投票给一个 cluster，所以放大相似度分数可以让 winner 更明显，减少并列的情况。
        current = self.gamma * torch.einsum("tbnd,kd->tbnk", h_norm, p_norm)
        #mem 是 cluster neurons 的膜电位：每个 cluster neuron 都会根据输入的 current 来更新自己的膜电位，并在膜电位超过 threshold 时发放 spike。mem 的维度是 [B, N, K]，表示每个样本的每个节点对每个 cluster 的膜电位。
        mem = torch.zeros(B, N, K, device=h.device, dtype=h.dtype)  # [B, N, K]
        prev_spike = torch.zeros_like(mem)

        spikes = []
        #在每个时间步 t，先计算 lateral inhibition：如果某个节点在上一个时间步对某个 cluster 发了 spike，那么它就会抑制同一节点对其他 cluster 的膜电位，抑制强度由 beta_inhibit 控制。这样可以增强 WTA 竞争的效果，让每个节点在每个时间步更倾向于只投票给一个 cluster。
        for t in range(T):
            # Lateral inhibition from previous cluster spikes.
            inhibition = self.beta_inhibit * (prev_spike.sum(dim=-1, keepdim=True) - prev_spike)

            mem = self.decay * mem + current[t] - inhibition

            raw_spike = surrogate_spike(mem - self.threshold, self.alpha)

            # Hard WTA: each node can vote for at most one cluster at each time step.
            #前向传播：像硬阈值一样，输出 0/1，但反向传播时用一个平滑的 surrogate gradient，让模型能学习调整 prototypes 和其他参数。
            #K 个 cluster neuron 里面膜电位最大的那个是 winner，它的 winner_onehot 是 1，其他都是 0。这样每个节点在每个时间步只能投票给一个 cluster。
            winner = mem.argmax(dim=-1)  # [B, N]
            winner_onehot = F.one_hot(winner, num_classes=K).to(h.dtype)  # [B, N, K]
            #只保留 winner 的 spike，其他 cluster 的 spike 都被抑制为 0，这就是 Winner-Takes-All 的机制。
            spike = raw_spike * winner_onehot

            # Soft reset.
            # 因为如果不 reset，已经发过 spike 的神经元膜电位会一直很高，后面可能连续无脑发 spike。通过 soft reset，发过 spike 的神经元膜电位会被减去一个 threshold，这样它就需要重新积累输入 current 才能再次发 spike，这样可以让 spike 更有节奏感，避免过度活跃。
            mem = mem - spike.detach() * self.threshold

            spikes.append(spike)
            prev_spike = spike

        spike_seq = torch.stack(spikes, dim=0)  # [T, B, N, K]

        # 对时间维 T 和节点维 N 累加，得到每个样本对每个 cluster 的投票数:
        #把所有时间步、所有 EEG 通道节点对每个 cluster 的 spike 数加起来，得到一个 [B, K] 的矩阵，表示每个样本对每个 cluster 的总投票数。这个 counts 可以直接用来做聚类/分类的 logits，也可以作为辅助信息来分析模型的行为。
        # [T, B, N, K] -> [B, K]
        counts = spike_seq.sum(dim=(0, 2))  # [B, K]

        # 剩余膜电位作为辅助打分，避免纯 count 并列时完全不可分:
        # [B, N, K] -> [B, K]
        mem_res = mem.mean(dim=1) / self.threshold  # [B, K]
        #最终的 logits 是 counts 和 mem_res 的加权和，eta_mem 控制了膜电位残余在最终打分中的权重。这样即使 counts 出现并列，mem_res 也能提供额外的区分信息，让模型更容易学习到有意义的 prototypes。
        logits = counts + self.eta_mem * mem_res  # [B, K]
        # cluster_spike_rate表示 cluster spike 的平均发放率，可以用来分析模型的稀疏性和活跃度；
        # cluster_counts 是每个样本对每个 cluster 的总投票数，可以用来分析模型的聚类行为和类别分布。
        aux = {
            "cluster_spike_rate": spike_seq.mean(),
            "cluster_counts": counts.detach(),
        }

        return logits, counts, aux

class TemporalBinAttentionReadout(nn.Module):
    """
    Per-electrode temporal-bin attention readout.

    Input:
        x: [K, B, N, D]

    Output:
        class_feat: [B, N, D]
        embedding:   [B, D]
        attn:        [B, N, K]

    作用：
        每个电极单独学习 temporal bin 的重要性，而不是所有电极共享一套时间权重。
    """
    def __init__(self, dim: int, hidden_dim: int = 128, attention_dropout: float = 0.0):
        super().__init__()
        if not 0.0 <= attention_dropout < 1.0:
            raise ValueError(f"attention_dropout must be in [0, 1), got {attention_dropout}.")
        self.attention_dropout = float(attention_dropout)
        self.score = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        # x: [K, B, N, D]
        K, B, N, D = x.shape

        # [K, B, N, D] -> [B, K, N, D]
        x_bknd = x.permute(1, 0, 2, 3).contiguous()

        # 给每个电极、每个 temporal bin 单独算重要性分数。
        # [B, K, N, D] -> [B, K, N]
        score = self.score(x_bknd).squeeze(-1)

        # 归一化成注意力权重
        # [B, K, N] -> [B, N, K]
        attn = torch.softmax(score.permute(0, 2, 1).contiguous(), dim=-1)

        # 训练时随机屏蔽一部分 temporal-bin 权重，并重新归一化。
        # 这能避免 attention 过早只押少数 bin，导致某些类别被读出层忽略。
        if self.training and self.attention_dropout > 0:
            attn_drop = F.dropout(attn, p=self.attention_dropout, training=True)
            denom = attn_drop.sum(dim=-1, keepdim=True)
            uniform = torch.full_like(attn_drop, 1.0 / max(K, 1))
            attn = torch.where(denom > 1e-6, attn_drop / (denom + 1e-6), uniform)

        # 用每个电极自己的注意力权重对 K 个 bin 加权求和。
        # [B, K, N, D] -> [B, N, D]
        class_feat = (x_bknd.permute(0, 2, 1, 3).contiguous() * attn[:, :, :, None]).sum(dim=2)

        # 保存一个 [B, D] embedding，方便后面可视化
        embedding = class_feat.mean(dim=1)

        return class_feat, embedding, attn


class MotorROIBandPowerExtractor(nn.Module):
    """
    Differentiable motor-ROI bandpower features for MI EEG.

    It extracts log mu/beta power from C3/C4/CP3/CP4/Cz/CPz when those
    channels exist, plus simple left-right lateralization terms.
    """
    def __init__(
        self,
        num_channels: int,
        sfreq: float = 250.0,
        bands: Tuple[Tuple[float, float], ...] = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0)),
    ):
        super().__init__()
        self.num_channels = num_channels
        self.sfreq = float(sfreq)
        self.bands = tuple((float(low), float(high)) for low, high in bands)

        names, _ = bci2a_22_channel_coords()
        name_to_idx = {name: idx for idx, name in enumerate(names)}
        roi_names = ["C3", "C4", "CP3", "CP4", "Cz", "CPz"]
        roi_indices = [name_to_idx[name] for name in roi_names if name in name_to_idx and name_to_idx[name] < num_channels]
        if len(roi_indices) == 0:
            roi_indices = list(range(num_channels))
            roi_names = [f"ch{idx:02d}" for idx in roi_indices]

        self.roi_names = tuple(roi_names[:len(roi_indices)])
        self.roi_index_map = {name: pos for pos, name in enumerate(self.roi_names)}
        self.register_buffer("roi_indices", torch.tensor(roi_indices, dtype=torch.long), persistent=False)

        self.lateral_pairs = tuple(
            (left, right)
            for left, right in (("C3", "C4"), ("CP3", "CP4"))
            if left in self.roi_index_map and right in self.roi_index_map
        )
        self.feature_dim = len(roi_indices) * len(self.bands) + len(self.lateral_pairs) * len(self.bands) * 2

    def forward(self, x: torch.Tensor):
        # x: [B, N, L]
        if x.ndim != 3:
            raise ValueError(f"Expected x [B, N, L], got {tuple(x.shape)}.")
        roi_x = x.index_select(dim=1, index=self.roi_indices.to(x.device))
        B, R, L = roi_x.shape
        if L < 2:
            return x.new_zeros(B, self.feature_dim)

        window = torch.hann_window(L, device=x.device, dtype=x.dtype).view(1, 1, L)
        fft = torch.fft.rfft(roi_x * window, dim=-1)
        power = fft.real.pow(2) + fft.imag.pow(2)
        freqs = torch.fft.rfftfreq(L, d=1.0 / self.sfreq).to(device=x.device)

        band_features = []
        for low, high in self.bands:
            mask = (freqs >= low) & (freqs < high)
            if not bool(mask.any()):
                band_power = power.new_zeros(B, R)
            else:
                band_power = power[..., mask].mean(dim=-1)
            band_features.append(torch.log(band_power + 1e-6))
        roi_bandpower = torch.stack(band_features, dim=-1)  # [B, R, F]

        features = [roi_bandpower.flatten(1)]
        lateral_features = []
        for left_name, right_name in self.lateral_pairs:
            left = roi_bandpower[:, self.roi_index_map[left_name], :]
            right = roi_bandpower[:, self.roi_index_map[right_name], :]
            lateral_features.append(right - left)
            lateral_features.append((right - left) / (right.abs() + left.abs() + 1e-6))
        if lateral_features:
            features.append(torch.cat(lateral_features, dim=-1))
        return torch.cat(features, dim=-1)


# ============================================================
# 8. Full Model
# ============================================================

class SpikingWaveletGCNWTA(nn.Module):
    """
    Dynamic Spiking Brain Graph Network 版本。

    整体数据流：

        x
        [B, N, L]
          -> wavelet
        [B, N, S, L]
          -> time-frequency bin stem
        [K, B, N, D]
          -> dynamic graph builder + spiking GCN
        [K, B, N, D]
          -> cluster/classification heads

    这里的 K 是 temporal bins，不是类别数。
    每个 bin 内构造动态图 A_k：实现“同一时间看不同通道”。
    LIF 沿 K 个 bins 积分：实现“同一通道看不同时间”。
    """
    def __init__(
        self,
        num_channels: int,
        num_clusters: int = 4,
        wavelet_levels: int = 4,
        sim_steps: int = 4,
        dim: int = 128,
        gcn_layers: int = 3,
        threshold: float = 1.0,
        decay: float = 0.5,
        temporal_bins: int = 8,
        graph_temperature: float = 0.2,
        graph_topk: int = 0,
        static_graph_weight: float = 0.15,
        attention_dropout: float = 0.0,
        node_feature_stem: str = "filterbank_bandpower",
        gcn_backend: str = "spiking",
        use_roi_bandpower: bool = False,
        sfreq: float = 250.0,
        bandpower_window_sec: float = 1.0,
        bandpower_step_sec: float = 0.5,
        bandpower_window_mode: str = "sliding",
    ):
        super().__init__()

        self.num_channels = num_channels
        self.temporal_bins = temporal_bins
        self.node_feature_stem = node_feature_stem
        self.gcn_backend = gcn_backend

        if node_feature_stem == "wavelet":
            self.wavelet = TorchHaarSWT(levels=wavelet_levels)
            # sim_steps 参数保留是为了兼容原命令行；动态图版本真正的时间步是 temporal_bins。
            self.tf_stem = SpikingTimeFrequencyStem(
                scales=wavelet_levels + 1,
                temporal_bins=temporal_bins,
                hidden_ch=32,
                out_dim=dim,
                threshold=threshold,
                decay=decay,
            )
            self.bandpower_stem = None
        elif node_feature_stem == "filterbank_bandpower":
            self.wavelet = None
            self.tf_stem = None
            self.bandpower_stem = FilterBankBandPowerStem(
                num_channels=num_channels,
                temporal_bins=temporal_bins,
                out_dim=dim,
                sfreq=sfreq,
                window_sec=bandpower_window_sec,
                step_sec=bandpower_step_sec,
                window_mode=bandpower_window_mode,
                threshold=threshold,
                decay=decay,
            )
        elif node_feature_stem == "filterbank_binconv":
            self.wavelet = None
            self.tf_stem = None
            self.bandpower_stem = FilterBankBinConvStem(
                num_channels=num_channels,
                temporal_bins=temporal_bins,
                out_dim=dim,
                sfreq=sfreq,
                window_sec=bandpower_window_sec,
                step_sec=bandpower_step_sec,
                window_mode=bandpower_window_mode,
                threshold=threshold,
                decay=decay,
            )
        else:
            raise ValueError(f"Unknown node_feature_stem: {node_feature_stem}")

        if gcn_backend == "spiking":
            self.gcn = DynamicSpikingGCNEncoder(
                dim=dim,
                num_layers=gcn_layers,
                threshold=threshold,
                decay=decay,
                graph_temperature=graph_temperature,
                graph_topk=graph_topk,
                static_graph_weight=static_graph_weight,
            )
        elif gcn_backend == "ann":
            self.gcn = DynamicANNGCNEncoder(
                dim=dim,
                num_layers=gcn_layers,
                graph_temperature=graph_temperature,
                graph_topk=graph_topk,
                static_graph_weight=static_graph_weight,
                dropout=attention_dropout,
            )
        else:
            raise ValueError(f"Unknown gcn_backend: {gcn_backend}")

        self.temporal_readout = TemporalBinAttentionReadout(
            dim=dim,
            hidden_dim=dim,
            attention_dropout=attention_dropout,)

        self.cluster_head = SpikeWTAClusteringHead(
            dim=dim,
            num_clusters=num_clusters,
            threshold=threshold,
            decay=decay,)
        self.use_roi_bandpower = bool(use_roi_bandpower)
        if self.use_roi_bandpower:
            self.roi_bandpower = MotorROIBandPowerExtractor(
                num_channels=num_channels,
                sfreq=sfreq,
            )
            roi_feature_dim = self.roi_bandpower.feature_dim
        else:
            self.roi_bandpower = None
            roi_feature_dim = 0
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_channels * dim + roi_feature_dim, num_clusters),
        )

    def _validate_trial_input(
        self,
        x: torch.Tensor,
        A_hat: Optional[torch.Tensor] = None,
    ):
        """
        x:
          [B, N, L]
        A_hat:
          [N, N]，可选物理 KNN 图。动态图版本会把它作为弱先验。
        """
        if x.ndim != 3:
            raise ValueError(f"Expected x to have shape [B, N, L], got {tuple(x.shape)}.")

        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"Expected {self.num_channels} channels, got {x.shape[1]}. "
                "Check the channel order and graph construction."
            )

        if A_hat is not None and A_hat.shape != (self.num_channels, self.num_channels):
            raise ValueError(
            f"Expected A_hat to have shape [{self.num_channels}, {self.num_channels}], "
            f"got {tuple(A_hat.shape)}."
        )

    def encode_trial_graph(
        self,
        x: torch.Tensor,
        A_hat: Optional[torch.Tensor] = None,
    ):
        self._validate_trial_input(x, A_hat)

        if self.node_feature_stem == "wavelet":
            # 1. 原始 EEG -> 小波时频图
            # [B, N, L] -> [B, N, S, L]
            coeffs = self.wavelet(x)

            # 2. 时频图 -> temporal bins 节点特征
            # [B, N, S, L] -> [K, B, N, D]
            node_spikes, node_pre = self.tf_stem(coeffs)
        elif self.node_feature_stem in ("filterbank_bandpower", "filterbank_binconv"):
            # 1. 原始 EEG -> filter-bank temporal-bin log bandpower 节点特征
            # [B, N, L] -> [K, B, N, D]
            node_spikes, node_pre = self.bandpower_stem(x)
        else:
            raise ValueError(f"Unknown node_feature_stem: {self.node_feature_stem}")

        # 3. 动态图构建 + GCN
        # spiking backend: node_pre 构图，node_spikes 传播。
        # ann backend: node_pre 构图并作为连续传播输入。
        # [K, B, N, D] -> [K, B, N, D]
        gcn_input = node_spikes if self.gcn_backend == "spiking" else node_pre
        gcn_spikes, gcn_pre, A_dyn, graph_entropy, graph_smoothness = self.gcn(
            gcn_input,
            graph_x=node_pre,
            A_static=A_hat,
        )
        return node_spikes, node_pre, gcn_spikes, gcn_pre, A_dyn, graph_entropy, graph_smoothness

    def readout_trial_features(self, gcn_pre: torch.Tensor):
        class_feat, embedding, temporal_attn = self.temporal_readout(gcn_pre)
        return class_feat, embedding, temporal_attn

    def forward(
        self,
        x: torch.Tensor,
        A_hat: Optional[torch.Tensor] = None,
        return_cluster_head: bool = True,):
        node_spikes, _, gcn_spikes, gcn_pre, A_dyn, graph_entropy, graph_smoothness = self.encode_trial_graph(
            x,
            A_hat,
        )

        cluster_logits = None
        counts = None

        aux = {
        "node_spike_rate": node_spikes.mean(),
        "gcn_spike_rate": gcn_spikes.mean() if self.gcn_backend == "spiking" else torch.zeros((), device=x.device, dtype=x.dtype),
        "gcn_feature_mean": gcn_pre.mean(),
        "gcn_backend": self.gcn_backend,
        "dynamic_graph_entropy": graph_entropy if graph_entropy is not None else torch.tensor(0.0, device=x.device),
        "dynamic_graph_smoothness": graph_smoothness if graph_smoothness is not None else torch.tensor(0.0, device=x.device),}

        # 4. Temporal Attention Readout
        # 不再直接平均 temporal bins，而是学习每个 bin 的权重。
        # gcn_pre: [K, B, N, D]
        class_feat, embedding, temporal_attn = self.readout_trial_features(gcn_pre)

        # class_feat: [B, N, D] -> [B, N*D]
        classifier_input = class_feat.flatten(1)
        if self.roi_bandpower is not None:
            roi_feat = self.roi_bandpower(x)
            classifier_input = torch.cat([classifier_input, roi_feat], dim=-1)
            aux["roi_bandpower"] = roi_feat.detach()
        class_logits = self.classifier(classifier_input)

        # 保存 embedding 和 temporal attention，方便后续分析
        aux["embedding"] = embedding
        attn_entropy = -(temporal_attn * (temporal_attn + 1e-8).log()).sum(dim=-1).mean()
        attn_bins = temporal_attn.shape[-1]
        aux["temporal_attn_entropy"] = attn_entropy
        aux["temporal_attn_entropy_norm"] = attn_entropy / math.log(max(attn_bins, 2))
        aux["temporal_attn"] = temporal_attn.detach()

        # 保存动态图平均邻接矩阵，方便后面画图
        if A_dyn is not None:
            aux["dynamic_adj_mean"] = A_dyn.detach().mean(dim=(0, 1))  # [N, N]

        # 5. 可选 WTA cluster head
        if return_cluster_head:
            cluster_logits, counts, aux_head = self.cluster_head(gcn_spikes)
            aux.update(aux_head)

        return cluster_logits, counts, class_logits, aux


# ============================================================
# 9. Losses
# ============================================================

def augment_eeg_window(x: torch.Tensor, noise_std=0.03, channel_drop=0.1, time_mask_ratio=0.1):
    """
    无监督分支用的简单增强，输入输出维度都不变。

    x:   [B, N, L]
    out: [B, N, L]
    """
    if x.ndim != 3:
        raise ValueError(f"Expected [B, N, L], got {tuple(x.shape)}.")

    out = x.clone()

    # Gaussian noise
    out = out + noise_std * torch.randn_like(out)

    # Channel dropout
    if channel_drop > 0:
        B, N, L = out.shape
        mask = (torch.rand(B, N, 1, device=out.device) > channel_drop).float()
        out = out * mask

    # Time mask
    if time_mask_ratio > 0:
        B, N, L = out.shape
        mask_len = max(1, int(L * time_mask_ratio))
        for b in range(B):
            start = torch.randint(0, max(1, L - mask_len + 1), (1,), device=out.device).item()
            out[b, :, start:start + mask_len] = 0.0

    return out


def unsup_clustering_loss(
    logits1,
    logits2,
    aux1,
    aux2,
    model,
    temp=0.5,
    lambda_balance=1.0,
    lambda_proto=0.01,
    lambda_spike=0.01,
    target_rate=0.05,
):
    """
    无监督损失:
        1. 两个增强视图输出分布要一致
        2. batch 内 cluster 使用要尽量均衡
        3. prototype 之间不要太相似
        4. 脉冲发放率不要过高或过低

    这里的关键输入维度是：
        logits1, logits2: [B, K]

    也就是说，无监督目标并不直接作用在原始 EEG 或图节点上，
    而是作用在最终 cluster 分布上。
    """
    eps = 1e-8

    p1 = F.softmax(logits1 / temp, dim=-1)
    p2 = F.softmax(logits2 / temp, dim=-1)

    log_p1 = torch.log(p1 + eps)
    log_p2 = torch.log(p2 + eps)

    # Symmetric consistency.
    loss_cons = 0.5 * (
        F.kl_div(log_p1, p2.detach(), reduction="batchmean") +
        F.kl_div(log_p2, p1.detach(), reduction="batchmean")
    )

    # Balance loss: encourage batch-level cluster usage to be uniform.
    p_bar = 0.5 * (p1.mean(dim=0) + p2.mean(dim=0))
    K = p_bar.numel()
    loss_balance = torch.sum(p_bar * torch.log(p_bar * K + eps))

    loss_proto = model.cluster_head.prototype_separation_loss()

    rate = 0.5 * (aux1["cluster_spike_rate"] + aux2["cluster_spike_rate"])
    loss_spike = (rate - target_rate) ** 2

    loss = (
        loss_cons
        + lambda_balance * loss_balance
        + lambda_proto * loss_proto
        + lambda_spike * loss_spike
    )

    logs = {
        "loss_cons": loss_cons.item(),
        "loss_balance": loss_balance.item(),
        "loss_proto": loss_proto.item(),
        "loss_spike": loss_spike.item(),
        "spike_rate": rate.item(),
    }

    return loss, logs


def supervised_count_loss(
    logits,
    y,
    label_smoothing: float = 0.0,
):
    """
    监督损失:
        CE(logits, y)

    logits: [B, K]
    y:      [B]
    """
    ce = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
    logs = {
        "loss_ce": ce.item(),
    }
    return ce, logs


def supervised_classification_loss(
    class_logits,
    y,
    label_smoothing: float = 0.0,
):
    ce = F.cross_entropy(class_logits, y, label_smoothing=label_smoothing)
    logs = {
        "loss_ce": ce.item(),
    }
    return ce, logs


def supervised_batch_balance_loss(logits: torch.Tensor):
    """
    监督训练的小型防塌缩正则。

    数据本身是类别均衡的，但小 batch 训练时分类头可能会过早偏向少数类。
    这里约束 batch 平均预测分布不要离均匀分布太远。
    """
    eps = 1e-8
    probs = F.softmax(logits, dim=-1)
    p_bar = probs.mean(dim=0)
    num_classes = logits.shape[-1]
    return torch.sum(p_bar * torch.log(p_bar * num_classes + eps))


def select_supervised_logits(
    cluster_logits,
    counts,
    class_logits,
    supervised_head: str,
):
    if supervised_head == "continuous":
        return class_logits
    if supervised_head == "cluster_logits":
        return cluster_logits
    if supervised_head == "counts":
        return counts
    raise ValueError(f"Unknown supervised_head: {supervised_head}")


def unpack_batch(batch):
    if len(batch) == 3:
        x, y, trial_ids = batch
    else:
        x, y = batch
        trial_ids = None
    return x, y, trial_ids


def aggregate_trial_predictions(
    y_true: np.ndarray,
    logits: np.ndarray,
    trial_ids: np.ndarray,
    train_mode: str,
):
    trial_y = []
    trial_pred = []
    trial_logits = []

    for trial_id in np.unique(trial_ids):
        idx = trial_ids == trial_id
        labels = y_true[idx]
        if len(np.unique(labels)) != 1:
            raise ValueError(f"Trial id {trial_id} has inconsistent window labels.")

        mean_logits = logits[idx].mean(axis=0)
        trial_y.append(labels[0])
        trial_pred.append(mean_logits.argmax())
        trial_logits.append(mean_logits)

    trial_y = np.asarray(trial_y, dtype=np.int64)
    trial_pred = np.asarray(trial_pred, dtype=np.int64)
    trial_logits = np.asarray(trial_logits, dtype=np.float32)

    out = {
        "trial_y_true": trial_y,
        "trial_y_pred": trial_pred,
        "trial_logits": trial_logits,
        "trial_acc": (trial_pred == trial_y).mean(),
    }
    if train_mode == "unsup":
        out["trial_hungarian_acc"] = clustering_acc(trial_y, trial_pred)
    else:
        out["trial_hungarian_acc"] = out["trial_acc"]
    return out


# ============================================================
# 10. Metrics
# ============================================================

def clustering_acc(y_true, y_pred):
    """
    Hungarian matched clustering accuracy.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    D = int(max(y_true.max(), y_pred.max()) + 1)
    w = np.zeros((D, D), dtype=np.int64)

    for yp, yt in zip(y_pred, y_true):
        w[yp, yt] += 1

    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        return w[row_ind, col_ind].sum() / len(y_true)
    except Exception:
        # Fallback: raw accuracy without matching.
        return (y_true == y_pred).mean()


def optional_clustering_scores(y_true, y_pred):
    scores = {}
    try:
        from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
        scores["NMI"] = normalized_mutual_info_score(y_true, y_pred)
        scores["ARI"] = adjusted_rand_score(y_true, y_pred)
    except Exception:
        pass
    return scores


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    A_hat,
    device,
    train_mode: str,
    supervised_head: str = "continuous",
):
    model.eval()

    all_y = []
    all_pred = []
    all_logits = []
    all_counts = []
    all_embeddings = []
    all_cluster_probs = []
    all_dynamic_adj = []
    all_temporal_attn = []
    all_trial_ids = []

    for batch in loader:
        # x: [B, N, L]
        # y: [B]
        x, y, trial_ids = unpack_batch(batch)
        x = x.to(device)
        use_cluster_head = train_mode == "unsup" or supervised_head != "continuous"
        cluster_logits, counts, class_logits, aux = model(
            x,
            A_hat,
            return_cluster_head=use_cluster_head,
        )
        if train_mode == "unsup":
            pred_logits = cluster_logits
        else:
            pred_logits = select_supervised_logits(
                cluster_logits,
                counts,
                class_logits,
                supervised_head,
            )
        probs = F.softmax(pred_logits, dim=-1)
        saved_counts = counts if counts is not None else torch.zeros_like(pred_logits)

        all_y.append(y.numpy())
        all_pred.append(pred_logits.argmax(dim=-1).cpu().numpy())
        all_logits.append(pred_logits.cpu().numpy())
        all_counts.append(saved_counts.cpu().numpy())
        all_embeddings.append(aux["embedding"].detach().cpu().numpy())
        all_cluster_probs.append(probs.cpu().numpy())
        if "temporal_attn" in aux:
            all_temporal_attn.append(aux["temporal_attn"].detach().cpu().numpy())
        if "dynamic_adj_mean" in aux:
            all_dynamic_adj.append(aux["dynamic_adj_mean"].detach().cpu().numpy())
        if trial_ids is not None:
            all_trial_ids.append(trial_ids.numpy())

    result = {
        "y_true": np.concatenate(all_y),
        "y_pred": np.concatenate(all_pred),
        "logits": np.concatenate(all_logits),
        "counts": np.concatenate(all_counts),
        "embeddings": np.concatenate(all_embeddings),
        "cluster_probs": np.concatenate(all_cluster_probs),
    }
    if all_dynamic_adj:
        result["dynamic_adj_mean"] = np.stack(all_dynamic_adj, axis=0).mean(axis=0)
    if all_temporal_attn:
        result["temporal_attn"] = np.concatenate(all_temporal_attn, axis=0)
        result["temporal_attn_mean"] = result["temporal_attn"].mean(axis=0)
    if all_trial_ids:
        result["trial_ids"] = np.concatenate(all_trial_ids)
        result.update(
            aggregate_trial_predictions(
                result["y_true"],
                result["logits"],
                result["trial_ids"],
                train_mode,
            )
        )
    return result


def plot_confusion_matrix(y_true, y_pred, out_path: str):
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
    except Exception as e:
        print(f"[WARN] Skip confusion matrix plot: {e}")
        return

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, aspect="auto")
    plt.title("Cluster vs label confusion")
    plt.xlabel("Predicted cluster")
    plt.ylabel("True label")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_embedding(z: np.ndarray, y: np.ndarray, pred: np.ndarray, out_path: str, max_points: int = 2000):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] Skip embedding plot: {e}")
        return

    n = len(z)
    if n > max_points:
        idx = np.random.choice(n, max_points, replace=False)
        z = z[idx]
        y = y[idx]
        pred = pred[idx]

    # 这里默认用 PCA，而不是 UMAP。
    # 原因：某些环境中 umap 会间接导入 tensorflow；当 tensorflow 与 NumPy 2.x ABI 不兼容时，
    # 会在训练结束保存结果阶段报 _ARRAY_API / numpy.core 相关错误。
    # PCA 足够用于快速可视化，并且依赖更轻、更稳定。
    try:
        from sklearn.decomposition import PCA
        title = "PCA"
        emb = PCA(n_components=2).fit_transform(z)
    except Exception as e:
        print(f"[WARN] Skip embedding plot: {e}")
        return

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.scatter(emb[:, 0], emb[:, 1], c=y, s=8)
    plt.title(f"{title} by true label")
    plt.xticks([])
    plt.yticks([])

    plt.subplot(1, 2, 2)
    plt.scatter(emb[:, 0], emb[:, 1], c=pred, s=8)
    plt.title(f"{title} by predicted cluster")
    plt.xticks([])
    plt.yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_cluster_histogram(y_pred: np.ndarray, out_path: str):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] Skip cluster histogram plot: {e}")
        return

    counts = np.bincount(y_pred.astype(np.int64))
    plt.figure(figsize=(5, 4))
    plt.bar(np.arange(len(counts)), counts)
    plt.title("Predicted cluster counts")
    plt.xlabel("Cluster")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_assignment_distribution(cluster_probs: np.ndarray, out_path: str):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] Skip assignment distribution plot: {e}")
        return

    dist = cluster_probs.mean(axis=0)
    plt.figure(figsize=(5, 4))
    plt.bar(np.arange(len(dist)), dist)
    plt.title("Mean cluster probability")
    plt.xlabel("Cluster")
    plt.ylabel("Mean probability")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_prototype_similarity(model, out_path: str):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] Skip prototype similarity plot: {e}")
        return

    with torch.no_grad():
        p = F.normalize(model.cluster_head.prototypes.detach().cpu(), dim=-1).numpy()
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


def save_results(out_dir: str, result: Dict[str, np.ndarray], eval_logs: Dict[str, float], cfg: Dict, model):
    ensure_dir(out_dir)

    np.save(os.path.join(out_dir, "y_true.npy"), result["y_true"])
    np.save(os.path.join(out_dir, "y_pred.npy"), result["y_pred"])
    np.save(os.path.join(out_dir, "logits.npy"), result["logits"])
    np.save(os.path.join(out_dir, "counts.npy"), result["counts"])
    np.save(os.path.join(out_dir, "embeddings.npy"), result["embeddings"])
    np.save(os.path.join(out_dir, "cluster_probs.npy"), result["cluster_probs"])
    if "temporal_attn" in result:
        np.save(os.path.join(out_dir, "temporal_attn.npy"), result["temporal_attn"])
        np.save(os.path.join(out_dir, "temporal_attn_mean.npy"), result["temporal_attn_mean"])
    if "dynamic_adj_mean" in result:
        np.save(os.path.join(out_dir, "dynamic_adj_mean.npy"), result["dynamic_adj_mean"])
    if "trial_ids" in result:
        np.save(os.path.join(out_dir, "trial_ids.npy"), result["trial_ids"])
        np.save(os.path.join(out_dir, "trial_y_true.npy"), result["trial_y_true"])
        np.save(os.path.join(out_dir, "trial_y_pred.npy"), result["trial_y_pred"])
        np.save(os.path.join(out_dir, "trial_logits.npy"), result["trial_logits"])

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(eval_logs, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    plot_confusion_matrix(result["y_true"], result["y_pred"], os.path.join(out_dir, "confusion_matrix.png"))
    if "trial_y_true" in result:
        plot_confusion_matrix(
            result["trial_y_true"],
            result["trial_y_pred"],
            os.path.join(out_dir, "trial_confusion_matrix.png"),
        )
    plot_embedding(result["embeddings"], result["y_true"], result["y_pred"], os.path.join(out_dir, "embedding.png"))
    plot_cluster_histogram(result["y_pred"], os.path.join(out_dir, "cluster_histogram.png"))
    plot_assignment_distribution(result["cluster_probs"], os.path.join(out_dir, "cluster_probability_distribution.png"))
    plot_prototype_similarity(model, os.path.join(out_dir, "prototype_similarity.png"))


# ============================================================
# 11. Train / Eval
# ============================================================

def summarize_protocol_results(out_dir: str, fold_logs):
    ensure_dir(out_dir)
    summary = {
        "num_folds": len(fold_logs),
        "folds": fold_logs,
    }
    metric_names = sorted({
        key
        for fold in fold_logs
        for key, value in fold.items()
        if isinstance(value, (int, float, np.floating))
    })
    for key in metric_names:
        values = np.asarray([float(fold[key]) for fold in fold_logs if key in fold], dtype=np.float64)
        if values.size == 0:
            continue
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=0))

    with open(os.path.join(out_dir, "summary_mean_std.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def make_protocol_split(args, subject_ids, session_ids, test_subject: int):
    if args.split_mode == "loso":
        train_ids, test_ids = loso_subject_split(subject_ids, test_subject)
        split_desc = (
            f"LOSO: train subjects != {format_subject_id(test_subject)}, "
            f"test subject = {format_subject_id(test_subject)}"
        )
    elif args.split_mode == "cross_session":
        train_ids, test_ids = cross_session_split(subject_ids, session_ids, test_subject)
        split_desc = (
            f"Cross-session: train {format_subject_id(test_subject)}T, "
            f"test {format_subject_id(test_subject)}E"
        )
    else:
        raise ValueError(f"Unknown split_mode: {args.split_mode}")
    return train_ids, test_ids, split_desc


def build_eeg_dataset(args, X, y, trial_indices):
    return MITrialDataset(
        X,
        y,
        trial_indices=trial_indices,
        normalize_trial=args.normalize_window,
        return_trial_id=True,
    )


def build_model(args, num_channels: int):
    return SpikingWaveletGCNWTA(
        num_channels=num_channels,
        num_clusters=args.num_clusters,
        wavelet_levels=args.wavelet_levels,
        sim_steps=args.sim_steps,
        dim=args.dim,
        gcn_layers=args.gcn_layers,
        threshold=args.threshold,
        decay=args.decay,
        temporal_bins=args.temporal_bins,
        graph_temperature=args.graph_temperature,
        graph_topk=args.dynamic_graph_topk,
        static_graph_weight=args.static_graph_weight,
        attention_dropout=args.attention_dropout,
        node_feature_stem=args.node_feature_stem,
        gcn_backend=args.gcn_backend,
        use_roi_bandpower=args.use_roi_bandpower,
        sfreq=args.target_sfreq,
        bandpower_window_sec=args.bandpower_window_sec,
        bandpower_step_sec=args.bandpower_step_sec,
        bandpower_window_mode=args.bandpower_window_mode,
    )


def run_protocol_fold(
    args,
    X,
    y,
    train_ids,
    test_ids,
    split_desc: str,
    subject_label: str,
    num_channels: int,
    A_hat,
    device,
    out_dir: str,
):
    print(f"Split mode: {split_desc}")
    print(f"Train trials: {len(train_ids)}")
    print(f"Test trials:  {len(test_ids)}")

    train_set = build_eeg_dataset(args, X, y, train_ids)
    test_set = build_eeg_dataset(args, X, y, test_ids)

    if len(train_set) == 0 or len(test_set) == 0:
        raise ValueError(
            "Empty train/test split after protocol partitioning. "
            "Check the data loader and split_mode."
        )

    drop_last_train = len(train_set) >= args.batch_size
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=drop_last_train,
        num_workers=args.num_workers,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )

    print(f"Train trial samples: {len(train_set)}")
    print(f"Test trial samples:  {len(test_set)}")

    model = build_model(args, num_channels).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_logs = train_one_epoch(
            model,
            train_loader,
            optimizer,
            A_hat,
            device,
            args,
        )
        scheduler.step()

        eval_logs = evaluate(
            model,
            test_loader,
            A_hat,
            device,
            args.train_mode,
            supervised_head=args.supervised_head,
        )

        score = eval_logs["trial_acc"] if args.train_mode == "supervised" else eval_logs["trial_hungarian_acc"]
        if score > best_acc:
            best_acc = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        log_str = (
            f"[{subject_label}] Epoch [{epoch:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"test_loss={eval_logs['loss']:.4f} "
            f"raw_acc={eval_logs['raw_acc']:.4f} "
            f"hung_acc={eval_logs['hungarian_acc']:.4f} "
            f"trial_acc={eval_logs['trial_acc']:.4f} "
            f"trial_hung_acc={eval_logs['trial_hungarian_acc']:.4f} "
            f"best={best_acc:.4f}"
        )

        for k, v in train_logs.items():
            if k in ("loss_graph_smooth", "graph_smooth"):
                log_str += f" {k}={v:.6e}"
            else:
                log_str += f" {k}={v:.4f}"

        if "attn_entropy_norm" in eval_logs:
            log_str += f" test_attn_entropy={eval_logs['attn_entropy_norm']:.4f}"
        if "NMI" in eval_logs:
            log_str += f" NMI={eval_logs['NMI']:.4f}"
        if "ARI" in eval_logs:
            log_str += f" ARI={eval_logs['ARI']:.4f}"

        print(log_str)

    print(f"[{subject_label}] Training finished.")

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[{subject_label}] Restored best checkpoint with score={best_acc:.4f}")

    eval_logs = evaluate(
        model,
        test_loader,
        A_hat,
        device,
        args.train_mode,
        supervised_head=args.supervised_head,
    )
    result = collect_predictions(
        model,
        test_loader,
        A_hat,
        device,
        args.train_mode,
        supervised_head=args.supervised_head,
    )

    fold_cfg = vars(args).copy()
    fold_cfg["output_dir"] = out_dir
    fold_cfg["test_subject"] = subject_label
    fold_cfg["split_description"] = split_desc
    save_results(
        out_dir=out_dir,
        result=result,
        eval_logs=eval_logs,
        cfg=fold_cfg,
        model=model,
    )
    print(f"[{subject_label}] Saved clustering results to: {out_dir}")

    fold_log = {"subject": subject_label, "best_score": float(best_acc)}
    fold_log.update({k: float(v) for k, v in eval_logs.items() if isinstance(v, (int, float, np.floating))})
    return fold_log

def train_one_epoch(model, loader, optimizer, A_hat, device, args):
    model.train()

    if len(loader) == 0:
        raise ValueError(
            "Train loader produced zero batches. Check batch_size and train/test split."
        )

    total_loss = 0.0
    seen_samples = 0
    log_accum = {}

    for batch in loader:
        # x: [B, N, L]
        # y: [B]
        x, y, _ = unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        if args.train_mode == "unsup":
            # 无监督模式下，对同一批 whole-trial EEG 做两次随机增强：
            #   x  -> x1, x2
            #   [B, N, L] -> [B, N, L], [B, N, L]
            x1 = augment_eeg_window(x)
            x2 = augment_eeg_window(x)

            # 两个视图分别前向，得到两个 trial-level cluster 分布:
            #   [B, N, L] -> [B, K]
            logits1, counts1, _, aux1 = model(x1, A_hat, return_cluster_head=True)
            logits2, counts2, _, aux2 = model(x2, A_hat, return_cluster_head=True)

            loss, logs = unsup_clustering_loss(
                logits1,
                logits2,
                aux1,
                aux2,
                model,
                temp=args.cluster_temp,
                lambda_balance=args.lambda_balance,
                lambda_proto=args.lambda_proto,
                lambda_spike=args.lambda_spike,
                target_rate=args.target_spike_rate,
            )

        else:
            # 监督模式:
            # [B, N, L] -> class_logits [B, K]
            if args.sup_augment:
                x = augment_eeg_window(
                    x,
                    noise_std=args.aug_noise_std,
                    channel_drop=args.aug_channel_drop,
                    time_mask_ratio=args.aug_time_mask_ratio,
                )
            use_cluster_head = args.supervised_head != "continuous"
            cluster_logits, counts, class_logits, aux = model(
                x,
                A_hat,
                return_cluster_head=use_cluster_head,
            )
            pred_logits = select_supervised_logits(
                cluster_logits,
                counts,
                class_logits,
                args.supervised_head,
            )
            if args.supervised_head == "continuous":
                loss, logs = supervised_classification_loss(
                    pred_logits,
                    y,
                    label_smoothing=args.label_smoothing,
                )
            else:
                loss, logs = supervised_count_loss(
                    pred_logits,
                    y,
                    label_smoothing=args.label_smoothing,
                )

            if getattr(args, "lambda_sup_balance", 0.0) > 0:
                balance_loss = supervised_batch_balance_loss(pred_logits)
                loss = loss + args.lambda_sup_balance * balance_loss
                logs["loss_sup_balance"] = (args.lambda_sup_balance * balance_loss).item()
                logs["sup_balance"] = balance_loss.item()

        # Temporal attention entropy 正则：
        # 最小化 loss 时减去 entropy，等价于轻微鼓励 attention 不要过早塌到少数 bin。
        if getattr(args, "lambda_attn_entropy", 0.0) > 0:
            if args.train_mode == "unsup":
                attn_entropy = 0.5 * (
                    aux1.get("temporal_attn_entropy_norm", torch.tensor(0.0, device=device))
                    + aux2.get("temporal_attn_entropy_norm", torch.tensor(0.0, device=device))
                )
            else:
                attn_entropy = aux.get("temporal_attn_entropy_norm", torch.tensor(0.0, device=device))
            loss_attn_entropy = -args.lambda_attn_entropy * attn_entropy
            loss = loss + loss_attn_entropy
            logs["loss_attn_entropy"] = loss_attn_entropy.item()
            logs["attn_entropy_norm"] = attn_entropy.item()

        # 动态图平滑正则：
        # 约束相邻 temporal bins 的动态图 A_k 不要突然剧烈变化。
        # 这样保留“动态变化”，但减少 batch-to-batch / bin-to-bin 的噪声抖动。
        if getattr(args, "lambda_graph_smooth", 0.0) > 0:
            if args.train_mode == "unsup":
                graph_smooth = 0.5 * (
                    aux1.get("dynamic_graph_smoothness", torch.tensor(0.0, device=device))
                    + aux2.get("dynamic_graph_smoothness", torch.tensor(0.0, device=device))
                )
            else:
                graph_smooth = aux.get("dynamic_graph_smoothness", torch.tensor(0.0, device=device))
            loss = loss + args.lambda_graph_smooth * graph_smooth
            logs["loss_graph_smooth"] = (args.lambda_graph_smooth * graph_smooth).item()
            logs["graph_smooth"] = graph_smooth.item()

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        seen_samples += batch_size

        for k, v in logs.items():
            log_accum[k] = log_accum.get(k, 0.0) + v * batch_size

    if seen_samples == 0:
        raise RuntimeError("No training samples were seen in this epoch.")

    avg_loss = total_loss / seen_samples
    logs = {k: v / seen_samples for k, v in log_accum.items()}
    return avg_loss, logs


@torch.no_grad()
def evaluate(model, loader, A_hat, device, train_mode: str, supervised_head: str = "continuous"):
    model.eval()

    if len(loader) == 0:
        raise ValueError("Eval loader produced zero batches. Check the test split.")

    all_preds = []
    all_labels = []
    all_logits = []
    all_trial_ids = []

    total_loss = 0.0
    total_attn_entropy = 0.0
    has_attn_entropy = False
    seen_samples = 0

    for batch in loader:
        # x: [B, N, L]
        # y: [B]
        x, y, trial_ids = unpack_batch(batch)
        x = x.to(device)
        y = y.to(device)

        use_cluster_head = train_mode == "unsup" or supervised_head != "continuous"
        cluster_logits, counts, class_logits, aux = model(
            x,
            A_hat,
            return_cluster_head=use_cluster_head,
        )
        if train_mode == "unsup":
            pred_logits = cluster_logits
        else:
            pred_logits = select_supervised_logits(
                cluster_logits,
                counts,
                class_logits,
                supervised_head,
            )
        loss = F.cross_entropy(pred_logits, y)
        pred = pred_logits.argmax(dim=-1)

        all_preds.append(pred.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        all_logits.append(pred_logits.cpu().numpy())
        if trial_ids is not None:
            all_trial_ids.append(trial_ids.numpy())

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        if "temporal_attn_entropy_norm" in aux:
            total_attn_entropy += aux["temporal_attn_entropy_norm"].item() * batch_size
            has_attn_entropy = True
        seen_samples += batch_size

    if seen_samples == 0:
        raise RuntimeError("No evaluation samples were seen.")

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    logits = np.concatenate(all_logits)

    raw_acc = (y_pred == y_true).mean()
    scores = optional_clustering_scores(y_true, y_pred) if train_mode == "unsup" else {}

    out = {
        "loss": total_loss / seen_samples,
        "raw_acc": raw_acc,
        "acc": raw_acc,
    }
    if has_attn_entropy:
        out["attn_entropy_norm"] = total_attn_entropy / seen_samples
    if train_mode == "unsup":
        out["hungarian_acc"] = clustering_acc(y_true, y_pred)
        out.update(scores)
    else:
        out["hungarian_acc"] = raw_acc

    if all_trial_ids:
        trial_ids = np.concatenate(all_trial_ids)
        trial_logs = aggregate_trial_predictions(y_true, logits, trial_ids, train_mode)
        out["trial_acc"] = trial_logs["trial_acc"]
        out["trial_hungarian_acc"] = trial_logs["trial_hungarian_acc"]
    else:
        out["trial_acc"] = raw_acc
        out["trial_hungarian_acc"] = out["hungarian_acc"]
    return out


# ============================================================
# 12. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_mode", type=str, default="auto", choices=["auto", "npy", "bci2a"])
    parser.add_argument("--data_dir", type=str, default="")
    parser.add_argument("--file_format", type=str, default="auto", choices=["auto", "mat", "gdf"])
    parser.add_argument("--x_path", type=str, default="")
    parser.add_argument("--y_path", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="./outputs_spiking_wavelet_gcn_wta")
    parser.add_argument("--max_plot_points", type=int, default=2000)

    parser.add_argument("--num_clusters", type=int, default=4)
    parser.add_argument("--num_channels", type=int, default=22)

    # ----------------------------------------------------------
    # EEG preprocessing arguments
    # ----------------------------------------------------------
    # orig_sfreq:
    #   原始 trial 数据采样率。对于 .npy 这类已经切好的 trial 数据，
    #   脚本没法自动知道采样率，所以需要用户显式提供。
    #
    # target_sfreq:
    #   目标采样率。默认 250 Hz。
    #   如果 orig_sfreq 和 target_sfreq 一样，则重采样是 no-op。
    #
    # use_avg_ref:
    #   是否做 average reference。默认关闭。
    #
    # notch_freq:
    #   是否做工频陷波。默认关闭。
    #   例如中国常用 50 Hz，北美常用 60 Hz。
    #
    # bandpass_low / bandpass_high:
    #   带通范围，默认 8-30 Hz。
    #   如果想关闭带通，可以显式传 None 不太方便，所以这里保留默认开启逻辑。
    #
    # trial_wise_norm:
    #   是否做 trial-wise z-score。默认关闭，显式传参才开启。
    #
    # normalize_window:
    #   为兼容旧参数名保留；当前 whole-trial 版本里，它表示
    #   是否在 Dataset 取出单个 trial 后，再对该 trial 做一次按通道 z-score。
    parser.add_argument("--orig_sfreq", type=float, default=None)
    parser.add_argument("--target_sfreq", type=float, default=250.0)
    parser.add_argument("--use_avg_ref", action="store_true")
    parser.add_argument("--notch_freq", type=float, default=None)
    parser.add_argument("--bandpass_low", type=float, default=0.5)
    parser.add_argument("--bandpass_high", type=float, default=30.0)
    parser.add_argument("--trial_wise_norm", action="store_true")
    parser.add_argument("--normalize_window", action="store_true")
    parser.add_argument("--tmin", type=float, default=1.0, help="Epoch start time after MI cue/event, in seconds, for GDF loading.")
    parser.add_argument("--tmax", type=float, default=4.0, help="Epoch end time after MI cue/event, in seconds, for GDF loading.")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--wavelet_levels", type=int, default=4)
    parser.add_argument("--sim_steps", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--gcn_layers", type=int, default=3)
    parser.add_argument("--temporal_bins", type=int, default=8)
    parser.add_argument("--node_feature_stem", type=str, default="filterbank_bandpower", choices=["filterbank_bandpower", "filterbank_binconv", "wavelet"], help="Node feature encoder before dynamic Spiking GCN.")
    parser.add_argument("--gcn_backend", type=str, default="spiking", choices=["spiking", "ann"], help="GCN encoder backend. 'ann' keeps dynamic graphs but uses continuous GCN blocks instead of LIF spiking blocks.")
    parser.add_argument("--bandpower_window_mode", type=str, default="sliding", choices=["sliding", "chunk"], help="For filter-bank stems: sliding uses fixed-length overlapping windows; chunk evenly splits the trial into temporal_bins.")
    parser.add_argument("--bandpower_window_sec", type=float, default=1.0, help="Sliding bandpower window length in seconds.")
    parser.add_argument("--bandpower_step_sec", type=float, default=0.5, help="Sliding bandpower step in seconds. 0.5 with 1.0s window gives half-overlap.")
    parser.add_argument("--graph_temperature", type=float, default=0.2)
    parser.add_argument("--dynamic_graph_topk", type=int, default=0, help="0 means dense dynamic graph; otherwise keep top-k neighbors per node.")
    parser.add_argument("--static_graph_weight", type=float, default=0.15, help="Weight of physical KNN graph prior mixed into dynamic graph.")
    parser.add_argument("--attention_dropout", type=float, default=0.0, help="Dropout probability applied to temporal attention weights during training.")
    parser.add_argument("--lambda_graph_smooth", type=float, default=0.001, help="Temporal smoothness regularization weight for dynamic adjacency matrices. Set 0 to disable.")
    parser.add_argument("--lambda_attn_entropy", type=float, default=0.0, help="Reward high normalized temporal-attention entropy. Small values such as 0.005-0.02 can reduce attention collapse.")
    parser.add_argument("--lambda_sup_balance", type=float, default=0.0, help="Supervised batch-level class-balance regularization weight. Set 0 to disable.")
    roi_group = parser.add_mutually_exclusive_group()
    roi_group.add_argument("--use_roi_bandpower", dest="use_roi_bandpower", action="store_true", help="Append C3/C4/CP3/CP4/Cz/CPz mu/beta log-bandpower and lateralization features to the continuous classifier.")
    roi_group.add_argument("--no_roi_bandpower", "--no-use_roi_bandpower", dest="use_roi_bandpower", action="store_false", help="Disable the auxiliary ROI bandpower classifier features.")
    parser.set_defaults(use_roi_bandpower=False)

    parser.add_argument("--knn_k", type=int, default=4)

    # supervised: 有标签训练
    # unsup:      训练阶段不用标签做 loss，但当前评估仍然需要标签
    parser.add_argument("--train_mode", type=str, default="supervised", choices=["supervised", "unsup"])
    parser.add_argument(
        "--supervised_head",
        type=str,
        default="continuous",
        choices=["continuous", "cluster_logits", "counts"],
    )
    parser.add_argument("--cluster_temp", type=float, default=0.5)
    parser.add_argument("--lambda_balance", type=float, default=1.0)
    parser.add_argument("--lambda_proto", type=float, default=0.01)
    parser.add_argument("--lambda_spike", type=float, default=0.01)
    parser.add_argument("--target_spike_rate", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.0)

    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--decay", type=float, default=0.5)

    parser.add_argument("--sup_augment", action="store_true")
    parser.add_argument("--aug_noise_std", type=float, default=0.05)
    parser.add_argument("--aug_channel_drop", type=float, default=0.1)
    parser.add_argument("--aug_time_mask_ratio", type=float, default=0.1)

    parser.add_argument("--split_mode", type=str, default="cross_session", choices=["loso", "cross_session"])
    parser.add_argument("--test_subject", type=str, default="A01", help="Subject used for testing, e.g. A01. In cross_session mode this runs A01T -> A01E.")
    parser.add_argument("--run_all_subjects", action="store_true", help="Run the selected split protocol for all available subjects and summarize mean/std.")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)

    args = parser.parse_args()

    if args.data_mode == "auto":
        if args.x_path or args.y_path:
            args.data_mode = "npy"
        else:
            detected_dir, detected_format = detect_bci2a_dataset(
                data_dir=args.data_dir,
                preferred_format=args.file_format,
                search_defaults=not bool(args.data_dir),
            )
            if detected_dir:
                args.data_mode = "bci2a"
                args.data_dir = detected_dir
                if args.file_format == "auto":
                    args.file_format = detected_format
                print(
                    "Auto-detected BCI Competition IV 2a dataset: "
                    f"data_dir={args.data_dir}, file_format={args.file_format}"
                )
            else:
                raise FileNotFoundError(
                    "Could not auto-detect an input dataset. Provide both --x_path and "
                    "--y_path for .npy input, or use --data_mode bci2a --data_dir <dir>."
                )
    elif args.data_mode == "bci2a":
        detected_dir, detected_format = detect_bci2a_dataset(
            data_dir=args.data_dir,
            preferred_format=args.file_format,
            search_defaults=not bool(args.data_dir),
        )
        if not args.data_dir and detected_dir:
            args.data_dir = detected_dir
            print(f"Auto-detected BCI Competition IV 2a directory: {args.data_dir}")
        if args.file_format == "auto" and detected_format:
            args.file_format = detected_format

    if args.data_mode == "bci2a" and args.file_format == "auto":
        raise FileNotFoundError(
            "Could not infer whether the BCI Competition IV 2a dataset is stored as .gdf "
            "or .mat files. Set --file_format explicitly."
        )

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---------------------------
    # Load data
    # ---------------------------
    # 这里的目标是得到“trial 级 EEG”:
    #
    #   X: [num_trials, N, L_raw]
    #   y: [num_trials]
    #
    # 但要注意:
    #   - GDF 路径: 先在连续 raw 上做预处理，再切 trial
    #   - MAT/NPY 路径: 已经没有连续 raw，只能在 trial 级做预处理
    #
    # 最后都会汇合成:
    #   X: [num_trials, N, L_proc]
    #   y: [num_trials]
    orig_sfreq = args.orig_sfreq
    preprocessing_note = ""

    if args.data_mode == "bci2a":
        if not args.data_dir:
            raise FileNotFoundError("Provide --data_dir for BCI Competition IV 2a loading.")
        print(f"Loading BCI Competition IV 2a from {args.data_dir} ({args.file_format})")
        if args.file_format == "mat":
            X, y, subject_ids, session_ids = load_bci2a_mat(
                args.data_dir,
                num_channels=args.num_channels,
                tmin=args.tmin,
                tmax=args.tmax,
            )
            if orig_sfreq is None:
                raise ValueError(
                    "For BCI2a .mat loading, please provide --orig_sfreq because the "
                    "sampling rate cannot be inferred robustly from arbitrary .mat exports."
                )
            # .mat 已经是 trial 级数据，因此只能在 trial 级做预处理。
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
            # GDF 路径里，连续 raw 阶段已经完成:
            #   average reference / notch / band-pass / resample
            #
            # 所以这里最多只再做 trial-wise normalization。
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
                "trial_wise_normalization was applied after epoching"
            )
    else:
        if not args.x_path or not args.y_path:
            raise FileNotFoundError(
                "Provide both --x_path and --y_path, or use --data_mode bci2a."
            )
        if not os.path.exists(args.x_path):
            raise FileNotFoundError(f"X file not found: {args.x_path}")
        if not os.path.exists(args.y_path):
            raise FileNotFoundError(f"Y file not found: {args.y_path}")
        print(f"Loading X from {args.x_path}")
        print(f"Loading y from {args.y_path}")
        X = np.load(args.x_path)
        y = np.load(args.y_path)
        subject_ids = None
        session_ids = None
        if orig_sfreq is None:
            raise ValueError(
                "For npy input, please provide --orig_sfreq so resample/filter settings "
                "know the original sampling rate."
            )
        # NPY 路径已经是 trial 级数据，因此只能在 trial 级做预处理。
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

    print_preprocessing_summary(
        orig_sfreq=float(orig_sfreq),
        processed_sfreq=float(processed_sfreq),
        use_avg_ref=args.use_avg_ref,
        notch_freq=args.notch_freq,
        bandpass_low=args.bandpass_low,
        bandpass_high=args.bandpass_high,
        trial_norm=args.trial_wise_norm,
        pipeline_note=preprocessing_note,
    )
    args.orig_sfreq = float(orig_sfreq)
    args.target_sfreq = float(processed_sfreq)

    y, label_mapping = remap_labels(y)
    num_classes = len(label_mapping)
    print(f"X shape: {X.shape}")
    print(f"Classes mapping: {label_mapping}")

    # 这里打印出来的 X 是“已经完成当前路径预处理后的 trial 级数据”:
    #   X: [num_trials, N, L_total]
    #
    # 后面真正送进模型的是整段 trial:
    #   x_batch: [B, N, L_total]
    #
    # 所以这两层粒度不要混:
    #   trial 级:  [num_trials, N, L_total]
    #   model 输入: [B, N, L_total]

    if args.num_clusters < num_classes:
        raise ValueError(
            f"num_clusters={args.num_clusters} is smaller than the number of classes "
            f"({num_classes}). Increase --num_clusters."
        )
    if args.train_mode == "supervised" and args.num_clusters != num_classes:
        raise ValueError(
            f"In supervised mode, num_clusters must equal the number of classes. "
            f"Got num_clusters={args.num_clusters}, num_classes={num_classes}."
        )

    num_trials, num_channels, total_len = X.shape
    args.num_channels = num_channels

    # 约定输入数据排布必须是 [trial, channel, time]。
    # 如果你的数据是 [trial, time, channel]，这里虽然能解包成 3 维，
    # 但后续图卷积和窗口切分语义都会错。

    # ---------------------------
    # Build KNN physical graph
    # ---------------------------
    if num_channels == 22:
        _, coords = bci2a_22_channel_coords()
    else:
        print("Warning: num_channels is not 22. Using circular dummy coordinates.")
        coords = circle_coords(num_channels)

    A_hat = build_knn_graph(coords, k=args.knn_k).to(device)
    print(f"A_hat shape: {A_hat.shape}")

    # ---------------------------
    # Subject/session-aware split and protocol run
    # ---------------------------
    if args.data_mode != "bci2a":
        raise ValueError(
            "--split_mode loso/cross_session requires BCI2a subject/session metadata. "
            "Use --data_mode bci2a with .mat or labeled .gdf input."
        )
    if subject_ids is None or session_ids is None:
        raise RuntimeError("BCI2a loader did not return subject/session metadata.")

    available_subjects = sorted(np.unique(subject_ids).tolist())
    if args.run_all_subjects:
        subject_sequence = [int(v) for v in available_subjects]
    else:
        subject_sequence = [parse_subject_arg(args.test_subject, np.unique(subject_ids))]

    fold_logs = []
    for subject_id in subject_sequence:
        subject_label = format_subject_id(subject_id)
        train_ids, test_ids, split_desc = make_protocol_split(args, subject_ids, session_ids, subject_id)

        if args.run_all_subjects:
            fold_out_dir = os.path.join(args.output_dir, subject_label)
        else:
            fold_out_dir = args.output_dir

        fold_log = run_protocol_fold(
            args=args,
            X=X,
            y=y,
            train_ids=train_ids,
            test_ids=test_ids,
            split_desc=split_desc,
            subject_label=subject_label,
            num_channels=num_channels,
            A_hat=A_hat,
            device=device,
            out_dir=fold_out_dir,
        )
        fold_logs.append(fold_log)

    if args.run_all_subjects:
        summary = summarize_protocol_results(args.output_dir, fold_logs)
        metric_name = "trial_acc" if args.train_mode == "supervised" else "trial_hungarian_acc"
        if f"{metric_name}_mean" in summary:
            print(
                f"All-subject summary: {metric_name}="
                f"{summary[f'{metric_name}_mean']:.4f} +/- {summary[f'{metric_name}_std']:.4f}"
            )
        print(f"Saved protocol summary to: {args.output_dir}")


if __name__ == "__main__":
    main()
