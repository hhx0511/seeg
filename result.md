# BCI IV 2a 特征与 Spiking GCN 实验结果总结

本文档汇总目前围绕 BCI Competition IV 2a 四分类运动想象任务做过的特征、可视化、传统 baseline 和 Spiking GCN 实验。

任务设置：

- 数据：BCI IV 2a，9 个 subject，4 类运动想象。
- 输入：EEG trial，原始形状约为 `[B, 22, 384]`。
- 评估方式：cross-session，即用一个 session 训练，另一个 session 测试。
- 四分类随机水平：约 `0.25`。
- 主要指标：trial-level accuracy；聚类实验同时看 Hungarian accuracy、NMI、ARI。

## 1. 已尝试方法总览

| 方法 | 特征/模型 | 任务类型 | All-subject 结果 | 主要结论 |
|---|---|---:|---:|---|
| 小波图可视化 | Haar SWT 小波系数/能量图 | 可视化 | 无 acc | 普通平均小波图中 4 类差异不明显，不能直接证明可分 |
| 原始小波 Spiking GCN | Haar SWT + Spiking GCN | 监督分类 | `0.4398 +/- 0.0979` | 高于随机，但整体不强 |
| ROI bandpower + Logistic Regression | C3/C4/CP3/CP4/Cz/CPz 的 `8-13`、`13-20`、`20-30 Hz` log bandpower + lateralization | 监督分类 | `0.4688 +/- 0.1184` | ROI bandpower 有监督分类信息 |
| ROI bandpower + SVM | 同上 | 监督分类 | `0.5066 +/- 0.1323` | 目前最强 baseline |
| ROI bandpower + KMeans | 同上 | 无监督聚类 | acc `0.4028 +/- 0.0857` | 自然聚类结构较弱 |
| A01 22-node GCN + chunk bandpower | 22 电极，bandpower，分段 bins | 监督分类 | A01 `0.4410` | A01 单 subject 不高 |
| A01 22-node GCN + sliding bandpower | 22 电极，1s window / 0.5s step | 监督分类 | A01 `0.4722` | sliding window 比 chunk 略好 |
| A01 22-node GCN + filterbank Bin Conv | 22 电极，每个电极的 `[频带 F, 时间窗 K]` bandpower 小图做 Conv2D | 监督分类 | A01 `0.5938` | A01 上明显优于简单 bandpower Linear |
| 22-node Spiking GCN + sliding bandpower | 所有 22 电极保留为图节点，每个节点提 `8-13`、`13-20`、`20-30 Hz` log bandpower | 监督分类 | `0.4117 +/- 0.0853` | 没有超过小波 GCN 和 SVM baseline |
| 22-node Spiking GCN + sliding bandpower + ROI auxiliary | 22-node 图特征 + ROI bandpower/lateralization 辅助分类特征 | 监督分类 | `0.4167 +/- 0.0822` | ROI 辅助只带来很小平均提升 |
| 22-node Spiking GCN + filterbank Bin Conv | 每个电极的 `[频带 F, 时间窗 K]` log bandpower 小图先做共享 Conv2D，再输入 Spiking GCN | 监督分类 | `0.5154 +/- 0.1180` | 当前最好的 all-subject 监督 Spiking GCN，略高于 ROI SVM baseline |
| 22-node Spiking GCN + filterbank Bin Conv | 同上，但使用无监督聚类训练目标 | 无监督聚类 | Hungarian acc `0.3542 +/- 0.0194`，NMI `0.0445 +/- 0.0230`，ARI `0.0237 +/- 0.0140` | 高于随机但聚类结构很弱，且训练中多次出现塌缩 |
| 22-node ANN GCN + filterbank Bin Conv | 保留 Bin Conv 和动态图构图，把 LIF Spiking GCN 换成连续 ANN GCN | 监督分类 | `0.5444 +/- 0.1146` | 当前最强监督图模型，说明 spike/LIF 会带来一定信息损失 |
| 22-node ANN GCN + filterbank Bin Conv | 同上，但使用无监督聚类训练目标 | 无监督聚类 | Hungarian acc `0.2951 +/- 0.0424`，NMI `0.0257 +/- 0.0259`，ARI `0.0153 +/- 0.0168` | 比 Spiking GCN 聚类更差，多个 subject 退化到随机水平 |

注意：表中的 Spiking GCN 结果要区分监督分类和无监督聚类。监督分类运行时使用的是：

```bash
--train_mode supervised
--supervised_head continuous
```

无监督聚类运行时使用的是：

```bash
--train_mode unsup
```

## 2. 小波可视化结果与解释

已保存并查看的小波诊断图包括：

- `wavelet_roi_diagnostics/all_subjects_C3_C4_left_right.png`
- `wavelet_roi_diagnostics/all_subjects_C3_C4_lateralization_left_right.png`

这两张图主要用于看 C3/C4 在左右手相关类别上的能量变化，以及 C3 和 C4 的相对差异。观察结果是：普通小波平均图中，4 类之间没有非常清晰、肉眼一眼可分的图案。

但这不等于 EEG 完全没有特征。更准确的判断是：

- 运动想象的差异主要是 C3/C4、CP3/CP4 附近 mu/beta 节律的相对变化。
- 这种变化比较弱，而且更多体现在左右脑相对差异，也就是 lateralization，而不是某一个通道的小波图绝对能量。
- 直接把所有 trial 平均成小波图，容易把 trial-level 差异、subject 差异和 session 差异抹掉。

Haar SWT 的频带解释也要小心。采样率 `250 Hz`、`level=4` 时，近似频带为：

| 小波层 | 近似频率范围 |
|---|---:|
| D1 | `62.5-125 Hz` |
| D2 | `31.25-62.5 Hz` |
| D3 | `15.6-31.25 Hz` |
| D4 | `7.8-15.6 Hz` |
| A4 | `0-7.8 Hz` |

因此，`D3 + D4` 只能粗略覆盖 `8-30 Hz`，并不能干净地区分 `8-13 Hz` mu、`13-20 Hz` low beta、`20-30 Hz` high beta。前面图里的纵轴如果写成 `D3+D4 小波能量`，它是小波能量，不是严格意义上的 bandpower。

如果要验证真正的 bandpower 特性，更合适的可视化是分别画：

- C3/C4 的 `8-13 Hz` log bandpower。
- C3/C4 的 `13-20 Hz` log bandpower。
- C3/C4 的 `20-30 Hz` log bandpower。
- C4-C3、CP4-CP3 的 lateralization 特征。

## 3. ROI bandpower baseline 结果

这个 baseline 提取：

- 通道：C3、C4、CP3、CP4、Cz、CPz。
- 频带：`8-13 Hz`、`13-20 Hz`、`20-30 Hz`。
- 时间窗：`1-2s`、`1.5-2.5s`、`2-3s`、`2.5-3.5s`、`3-4s`，即 1 秒窗、50% overlap。
- lateralization：`C4-C3`、`CP4-CP3` 的差值和归一化差值。

All-subject summary：

| 模型 | 指标 | 结果 |
|---|---|---:|
| Logistic Regression | acc | `0.4688 +/- 0.1184` |
| SVM | acc | `0.5066 +/- 0.1323` |
| KMeans | Hungarian acc | `0.4028 +/- 0.0857` |
| KMeans | NMI | `0.1286 +/- 0.1107` |
| KMeans | ARI | `0.0982 +/- 0.0896` |

逐 subject 结果：

| Subject | LogReg acc | SVM acc | KMeans acc | KMeans NMI | KMeans ARI |
|---|---:|---:|---:|---:|---:|
| A01 | `0.5521` | `0.5938` | `0.4792` | `0.3231` | `0.2380` |
| A02 | `0.3542` | `0.3924` | `0.3125` | `0.0179` | `0.0081` |
| A03 | `0.5208` | `0.5903` | `0.4236` | `0.1332` | `0.1110` |
| A04 | `0.4167` | `0.4653` | `0.4549` | `0.1309` | `0.0970` |
| A05 | `0.2917` | `0.2743` | `0.2812` | `0.0103` | `-0.0017` |
| A06 | `0.4028` | `0.4618` | `0.3368` | `0.0379` | `0.0252` |
| A07 | `0.4306` | `0.4479` | `0.3542` | `0.0499` | `0.0321` |
| A08 | `0.6076` | `0.6632` | `0.5382` | `0.2230` | `0.2078` |
| A09 | `0.6424` | `0.6701` | `0.4444` | `0.2312` | `0.1667` |

解释：

- ROI bandpower + lateralization 在监督分类下是有用的，SVM 平均达到 `0.5066`。
- KMeans 虽然高于随机，但 NMI/ARI 很低，说明这些特征并没有形成很强的自然簇。
- 所以目前更合理的说法不是“bandpower 没有特征”，而是“bandpower 有弱监督分类信号，但无监督聚类结构不强”。

## 4. Spiking GCN 结果

### 4.1 原始小波 Spiking GCN

All-subject summary：

| 指标 | 结果 |
|---|---:|
| trial_acc | `0.4398 +/- 0.0979` |

逐 subject：

| Subject | trial_acc |
|---|---:|
| A01 | `0.5313` |
| A02 | `0.3576` |
| A03 | `0.5382` |
| A04 | `0.3715` |
| A05 | `0.3125` |
| A06 | `0.3611` |
| A07 | `0.3681` |
| A08 | `0.5382` |
| A09 | `0.5799` |

这个结果说明小波特征并不是完全无效，但整体还不够强，且 subject 差异很大。

### 4.2 A01 filterbank bandpower GCN 对比

| 方法 | A01 trial_acc | 变化 |
|---|---:|---:|
| chunk bandpower GCN | `0.4410` | baseline |
| sliding bandpower GCN | `0.4722` | `+0.0312` |
| filterbank Bin Conv GCN | `0.5938` | `+0.1216` vs sliding bandpower |

解释：A01 上 1s window / 0.5s step 的 sliding bandpower 比粗分段 chunk bandpower 更好，说明时间窗划分对 MI EEG 特征提取有影响。进一步把每个电极的 `[频带 F, 时间窗 K]` bandpower 小图送入 Bin Conv 后，A01 提升到 `0.5938`。这说明简单把每个 bin 的 bandpower 直接 Linear 投影可能不够，Bin Conv 学到的局部“频带-时间”模式对 A01 是有帮助的。

### 4.3 All-subject sliding bandpower Spiking GCN

当前 pipeline：

```text
EEG trial [B, 22, T]
-> filter bank / bandpass
-> sliding temporal windows
-> per-channel log bandpower
-> [K, B, 22, F]
-> Linear projection
-> Spiking GCN
-> Temporal Attention / continuous supervised head
-> [B, 4]
```

这里 22 个电极仍然保留为图节点，所以不是只剩 6 个 ROI 节点。ROI bandpower 是作为辅助特征加入分类头，而不是把图神经网络的节点数改成 6。

更具体地说，`22-node Spiking GCN + sliding bandpower + ROI auxiliary` 这句话可以拆成两条分支：

```text
分支 1：图神经网络主分支
EEG [B, 22, T]
-> 每个通道提 sliding bandpower
-> 得到 [K, B, 22, F]
-> 22 个电极作为 22 个图节点
-> Spiking GCN
-> 得到 trial-level 图表示

分支 2：ROI 辅助特征分支
EEG [B, 22, T]
-> 只取 C3/C4/CP3/CP4/Cz/CPz 这些运动想象相关 ROI
-> 提取 8-13、13-20、20-30 Hz log bandpower
-> 额外计算 C4-C3、CP4-CP3 的 lateralization
-> 得到一组手工设计的辅助特征

最终分类
Spiking GCN 图表示 + ROI auxiliary 特征
-> 拼接/融合
-> continuous supervised classifier
-> 4 类预测
```

所以这个实验的目的不是测试“只用 6 个 ROI 电极能不能做 GCN”，而是测试：“在保留 22-node GCN 的基础上，如果把已经证明有用的 ROI bandpower/lateralization 特征额外告诉分类器，性能会不会明显提升？”

动态图构图策略也已修改：不再用稀疏 spike 直接构图，而是每层使用 LIF 前的连续特征 `pre_spike` 构图。这样比用 spike 构图稳定，因为 spike 太稀疏时相似度会很不可靠。

All-subject 结果：

| 方法 | trial_acc |
|---|---:|
| 22-node sliding bandpower GCN，无 ROI auxiliary | `0.4117 +/- 0.0853` |
| 22-node sliding bandpower GCN，加 ROI auxiliary | `0.4167 +/- 0.0822` |

逐 subject 对比：

| Subject | No ROI | ROI auxiliary | ROI - No ROI |
|---|---:|---:|---:|
| A01 | `0.4618` | `0.4618` | `+0.0000` |
| A02 | `0.3264` | `0.3507` | `+0.0243` |
| A03 | `0.4826` | `0.4479` | `-0.0347` |
| A04 | `0.3681` | `0.3785` | `+0.0104` |
| A05 | `0.3125` | `0.3542` | `+0.0417` |
| A06 | `0.3368` | `0.3333` | `-0.0035` |
| A07 | `0.3507` | `0.3333` | `-0.0174` |
| A08 | `0.5243` | `0.5208` | `-0.0035` |
| A09 | `0.5417` | `0.5694` | `+0.0278` |
| Mean | `0.4117` | `0.4167` | `+0.0050` |

解释：

- ROI auxiliary 对 A02、A05、A09 有帮助，但对 A03、A07 有负作用。
- 平均只提升约 `+0.0050`，说明简单拼接 ROI 特征不能根本解决问题。
- 这两个 sliding bandpower Spiking GCN 版本仍低于传统 SVM baseline `0.5066`。

这组结果的含义是：ROI bandpower/lateralization 本身确实有信息，因为传统 SVM baseline 可以到 `0.5066`；但是把这组 ROI 特征简单拼到 Spiking GCN 的最终分类头上，只把平均准确率从 `0.4117` 提到 `0.4167`。这说明当前 GCN 主干并没有因为 ROI auxiliary 而学到更稳定的空间模式。换句话说，问题可能不在于“分类器完全不知道 C3/C4 很重要”，而在于当前 22-node Spiking GCN 对跨 session 的弱侧化差异利用得还不够好。

也可以这样向导师解释：这是一种“辅助信息增强”实验。我们没有破坏原来的 22 电极图结构，只是在最后分类时额外加入了 C3/C4、CP3/CP4 等已知重要脑区的 bandpower 和左右差异。如果这个方法明显提升，说明模型主要缺少 ROI 先验；但现在只提升 `0.5%` 左右，说明简单加 ROI 先验不够，后续更应该考虑 CSP/FBCSP 这类显式空间滤波，或者重新设计图构建/空间特征学习方式。

### 4.4 All-subject filterbank Bin Conv Spiking GCN

这一步是在保留 22 个电极图节点的前提下，把每个电极自己的时频 bandpower 结构先交给一个共享的 Bin Conv 提取局部模式，然后再送入 Spiking GCN。

pipeline 可以理解为：

```text
EEG trial [B, 22, T]
-> filter bank: 8-13, 13-20, 20-30 Hz
-> 1s sliding window, 0.5s step
-> 每个电极得到 [F, K] log bandpower 小图
-> shared Conv2D across electrodes
-> node features [K, B, 22, D]
-> Spiking GCN
-> temporal attention / clustering head
```

这样设计的原因是：简单 sliding bandpower GCN 只把每个时间窗的频带能量 Linear 投影，局部的“频带-时间”组合模式表达能力较弱；Bin Conv 则先在每个电极内部学习 mu/beta 随时间变化的局部图案，然后由 GCN 学习 22 个电极之间的空间关系。它仍然保留 22-node 图结构，不是把模型改成 6 个 ROI 节点。

#### 4.4.1 监督分类结果

运行设置：

```bash
python train_dynamic_spiking_brain_graph_smooth.py \
  --data_mode bci2a \
  --data_dir ./BCICIV_2a_mat \
  --file_format mat \
  --orig_sfreq 250 \
  --use_avg_ref \
  --bandpass_low 8 \
  --bandpass_high 30 \
  --trial_wise_norm \
  --tmin 1.0 \
  --tmax 4.0 \
  --node_feature_stem filterbank_binconv \
  --bandpower_window_mode sliding \
  --bandpower_window_sec 1.0 \
  --bandpower_step_sec 0.5 \
  --no_roi_bandpower \
  --split_mode cross_session \
  --run_all_subjects \
  --train_mode supervised \
  --supervised_head continuous \
  --num_clusters 4 \
  --epochs 100 \
  --batch_size 16 \
  --lr 0.001 \
  --weight_decay 0.0001 \
  --dim 128 \
  --gcn_layers 3 \
  --temporal_bins 6 \
  --dynamic_graph_topk 6 \
  --static_graph_weight 0.3 \
  --lambda_graph_smooth 0.001 \
  --threshold 0.5 \
  --decay 0.5 \
  --label_smoothing 0.1 \
  --sup_augment \
  --aug_noise_std 0.02 \
  --aug_channel_drop 0.03 \
  --aug_time_mask_ratio 0.03 \
  --output_dir ./outputs_filterbank_binconv_all_subjects_sup
```

All-subject summary：

| 指标 | 结果 |
|---|---:|
| trial_acc | `0.5154 +/- 0.1180` |

逐 subject：

| Subject | trial_acc |
|---|---:|
| A01 | `0.5938` |
| A02 | `0.3750` |
| A03 | `0.6181` |
| A04 | `0.4375` |
| A05 | `0.3750` |
| A06 | `0.4375` |
| A07 | `0.4479` |
| A08 | `0.6667` |
| A09 | `0.6875` |

解释：

- 这是目前最好的 all-subject 监督 Spiking GCN 结果。
- 它明显高于原始小波 Spiking GCN 的 `0.4398 +/- 0.0979`。
- 它也高于 sliding bandpower GCN 的 `0.4117 +/- 0.0853` 和加 ROI auxiliary 的 `0.4167 +/- 0.0822`。
- 它略高于传统 ROI bandpower SVM baseline `0.5066 +/- 0.1323`，说明 filterbank Bin Conv 确实能从 bandpower 的频带-时间结构中提取到更有用的监督分类信息。

但要注意：这个结果是监督分类，不是最终目标的无监督聚类。它能证明特征和模型有分类信息，但不能直接证明 4 类会自然形成清楚的簇。

#### 4.4.2 无监督聚类结果

运行设置和上面基本一致，但训练模式改为：

```bash
--train_mode unsup
--cluster_temp 0.5
--lambda_balance 1.0
--lambda_proto 0.01
--lambda_spike 0.01
--target_spike_rate 0.05
--output_dir ./outputs_filterbank_binconv_all_subjects_unsup
```

All-subject summary：

| 指标 | 结果 |
|---|---:|
| raw trial_acc | `0.2809 +/- 0.0514` |
| Hungarian trial_acc | `0.3542 +/- 0.0194` |
| NMI | `0.0445 +/- 0.0230` |
| ARI | `0.0237 +/- 0.0140` |

逐 subject：

| Subject | raw acc | Hungarian acc | NMI | ARI |
|---|---:|---:|---:|---:|
| A01 | `0.2743` | `0.3611` | `0.0864` | `0.0424` |
| A02 | `0.2569` | `0.3333` | `0.0189` | `0.0066` |
| A03 | `0.2917` | `0.3785` | `0.0647` | `0.0418` |
| A04 | `0.3819` | `0.3819` | `0.0511` | `0.0354` |
| A05 | `0.2465` | `0.3368` | `0.0182` | `0.0067` |
| A06 | `0.2083` | `0.3576` | `0.0338` | `0.0149` |
| A07 | `0.2917` | `0.3229` | `0.0200` | `0.0090` |
| A08 | `0.3438` | `0.3472` | `0.0405` | `0.0321` |
| A09 | `0.2326` | `0.3681` | `0.0665` | `0.0248` |

解释：

- Hungarian acc 平均 `0.3542`，高于随机 `0.25`，说明不是完全没有信号。
- 但 NMI `0.0445`、ARI `0.0237` 都很低，说明形成的簇和真实 4 类标签之间的一致性很弱。
- 多个 subject 训练中出现过塌缩现象：例如 spike rate 变成接近 `0`，或者后期输出退化到 `0.25`、`NMI=0`、`ARI=0`。最终保存的是 best checkpoint，所以表格里的结果没有完全塌掉，但训练过程本身不稳定。
- 监督分类 `0.5154` 明显高于无监督聚类 `0.3542`，说明当前特征具有可分类信息，但这些信息没有自然形成非常清楚、稳定的 4 个簇。

这一组结果对最终课题很关键：Filterbank Bin Conv 是目前最有希望的 Spiking GCN 特征 stem，因为它在监督分类上已经超过了旧 GCN 和 ROI SVM baseline；但是当前无监督聚类目标还不够好，瓶颈更可能在聚类训练目标和防塌缩机制，而不是 bandpower 特征完全无效。

### 4.5 ANN GCN ablation

为了判断瓶颈是否来自 LIF/spike 机制，我们做了 ANN GCN ablation：保留 `filterbank_binconv`、动态图构图、temporal attention、分类头和聚类头，只把中间的 Spiking GCN 换成连续 ANN GCN。

对比结构：

```text
Spiking GCN:
Filterbank Bin Conv
-> Dynamic graph from continuous pre-spike features
-> LIF Spiking GCN
-> Temporal Attention / WTA head

ANN GCN:
Filterbank Bin Conv
-> Dynamic graph from continuous features
-> ANN GCN + GELU + LayerNorm
-> Temporal Attention / WTA head
```

监督分类 all-subject 结果：

| 方法 | trial_acc |
|---|---:|
| Spiking GCN + BinConv | `0.5154 +/- 0.1180` |
| ANN GCN + BinConv | `0.5444 +/- 0.1146` |

ANN GCN 逐 subject 分类结果：

| Subject | trial_acc |
|---|---:|
| A01 | `0.6042` |
| A02 | `0.4132` |
| A03 | `0.6111` |
| A04 | `0.4757` |
| A05 | `0.3993` |
| A06 | `0.4618` |
| A07 | `0.5069` |
| A08 | `0.6840` |
| A09 | `0.7431` |

解释：

- ANN GCN 分类比 Spiking GCN 高约 `+0.0290`。
- 这说明在监督分类下，LIF/spike 机制可能确实损失了一部分连续 bandpower 特征信息。
- ANN GCN 也高于 ROI SVM baseline `0.5066 +/- 0.1323`，是目前最强的监督图模型。

无监督聚类 all-subject 结果：

| 方法 | Hungarian acc | NMI | ARI |
|---|---:|---:|---:|
| Spiking GCN + BinConv | `0.3542 +/- 0.0194` | `0.0445 +/- 0.0230` | `0.0237 +/- 0.0140` |
| ANN GCN + BinConv | `0.2951 +/- 0.0424` | `0.0257 +/- 0.0259` | `0.0153 +/- 0.0168` |

ANN GCN 逐 subject 聚类结果：

| Subject | raw acc | Hungarian acc | NMI | ARI |
|---|---:|---:|---:|---:|
| A01 | `0.3056` | `0.3542` | `0.0744` | `0.0475` |
| A02 | `0.2500` | `0.2500` | `0.0000` | `0.0000` |
| A03 | `0.2500` | `0.2500` | `0.0000` | `0.0000` |
| A04 | `0.2049` | `0.3403` | `0.0348` | `0.0301` |
| A05 | `0.2500` | `0.2500` | `0.0000` | `0.0000` |
| A06 | `0.3056` | `0.3333` | `0.0404` | `0.0291` |
| A07 | `0.2500` | `0.2500` | `0.0000` | `0.0000` |
| A08 | `0.2604` | `0.3264` | `0.0291` | `0.0244` |
| A09 | `0.2535` | `0.3021` | `0.0526` | `0.0068` |

解释：

- ANN GCN 聚类明显低于 Spiking GCN，从 `0.3542` 降到 `0.2951`。
- A02、A03、A05、A07 的 Hungarian acc 都是 `0.2500`，NMI/ARI 都是 `0`，说明这些 subject 基本退化到随机聚类。
- 这说明 ANN 的连续表征虽然更适合监督分类，但在当前无监督目标下更容易塌缩。
- 因此，无监督聚类差并不能简单归因于 SNN 或 spike 机制；更核心的问题是当前聚类目标和防塌缩约束不够稳定。

这个 ablation 的结论是：

```text
监督分类：ANN GCN > Spiking GCN
说明 spike/LIF 对分类有一定信息损失。

无监督聚类：ANN GCN < Spiking GCN
说明最终聚类瓶颈不是 Spiking GCN 本身，而是无监督目标不稳定。
```

## 5. 当前主要判断

第一，小波平均图看不出明显差异，并不能证明 EEG 没有可用特征。它只能说明普通小波图，特别是 Haar SWT 的粗频带能量图，不适合作为证明四类可分性的主要证据。

第二，ROI bandpower + lateralization 是很清楚的有效特征证据。SVM 达到 `0.5066 +/- 0.1323`，说明 C3/C4、CP3/CP4 的 mu/beta 能量和左右差异确实包含分类信息。进一步地，filterbank Bin Conv Spiking GCN 达到 `0.5154 +/- 0.1180`，ANN GCN 达到 `0.5444 +/- 0.1146`，说明把每个电极的频带-时间 bandpower 小图交给 Conv2D 后，监督分类信息可以被更好地提取出来。

第三，无监督聚类仍然困难。ROI bandpower KMeans accuracy 为 `0.4028`，但 NMI/ARI 较低；filterbank Bin Conv Spiking GCN 的无监督 Hungarian acc 为 `0.3542 +/- 0.0194`，ANN GCN 只有 `0.2951 +/- 0.0424`。说明这些 EEG 特征不是天然分成 4 个很干净的簇。

第四，ANN GCN ablation 显示，监督分类从 Spiking GCN 的 `0.5154` 提升到 ANN GCN 的 `0.5444`，说明 spike/LIF 机制可能带来一定信息损失。但无监督聚类从 Spiking GCN 的 `0.3542` 降到 ANN GCN 的 `0.2951`，说明最终聚类瓶颈不是 Spiking GCN 本身，而是当前无监督聚类目标还没有稳定地把弱侧化 MI 特征组织成 4 个簇。

第五，subject 差异非常明显。A08、A09 相对容易，A02、A05、A06、A07 较难。这说明后续汇报时不能只看平均值，也要强调个体差异。

## 6. 给导师汇报时可以这样说

目前我们验证了三类特征路线：小波时频图、ROI bandpower/lateralization，以及 22-node Spiking GCN。小波平均图中 4 类差异不明显，而且 Haar SWT 的 D3/D4 只能粗略覆盖 mu/beta，不能精确分成 `8-13`、`13-20`、`20-30 Hz`。为了验证是否真的没有可用信息，我们进一步提取了 C3/C4/CP3/CP4/Cz/CPz 的 log bandpower 和 lateralization，并用传统模型做 baseline。结果 SVM 达到 `0.5066 +/- 0.1323`，说明 bandpower/lateralization 是有监督分类信息的。

但是，KMeans 的 NMI/ARI 较低，说明这些特征的自然聚类结构不强，所以无监督聚类比较困难。当前 Spiking GCN 使用 22 个电极作为图节点，并改为每层用 `pre_spike` 连续特征构图，避免 spike 过稀疏导致动态图不稳定。进一步把每个电极的 `[频带 F, 时间窗 K]` bandpower 小图送入 filterbank Bin Conv 后，all-subject 监督分类提升到 `0.5154 +/- 0.1180`，略高于 SVM baseline。将 Spiking GCN 替换为 ANN GCN 后，监督分类进一步提升到 `0.5444 +/- 0.1146`，说明 spike/LIF 会带来一定信息损失。但无监督聚类中，Spiking GCN 的 Hungarian acc 为 `0.3542 +/- 0.0194`，ANN GCN 反而下降到 `0.2951 +/- 0.0424`，且多个 subject 退化到随机水平。因此目前主要瓶颈不是完全没有 EEG 特征，也不是单纯由 SNN 引起，而是当前无监督聚类目标和防塌缩机制还没有稳定捕捉跨 session 的弱侧化特征。

## 7. 建议下一步

优先建议先把无监督聚类目标做稳，同时保留更强的传统 MI EEG baseline 作为对照：

- 保留 filterbank Bin Conv 作为主特征 stem，因为它在 Spiking GCN 和 ANN GCN 中都明显优于旧的 sliding bandpower Linear。
- 如果目标是监督分类，ANN GCN 是目前最强图模型；如果目标是聚类，不能简单用 ANN 替换 Spiking GCN，因为 ANN 聚类更容易塌缩。
- 针对无监督训练增加防塌缩机制，例如更稳定的 cluster balance、entropy regularization、stop-gradient prototype、early stopping，或者先用 KMeans 初始化 prototype。
- 做 Riemannian covariance baseline。协方差矩阵能更好表达通道间空间关系，可以作为图方法之前的重要对照，而且可以用于无监督/弱监督分析。
- CSP/FBCSP 可以作为强监督分类上限参考，但它不是最终聚类方法，因为 CSP/FBCSP 本质上依赖标签学习空间滤波器。
- 如果 Riemannian/KMeans/当前 unsup GCN 都不高，而监督 Bin Conv 和 SVM 能到 `0.50+`，就说明主要矛盾是“弱监督可分，但自然聚类不明显”。

当前最推荐的实验顺序：

1. 保留 `filterbank_binconv` 作为主 node feature stem。
2. 使用 ANN GCN 作为监督分类上限 baseline，使用 Spiking GCN 作为当前聚类图模型 baseline。
3. 优先改无监督聚类目标，解决 cluster 塌缩。
4. 加 Riemannian covariance 或基于 covariance 的 KMeans/谱聚类作为无监督 baseline。
5. CSP/FBCSP 只作为监督分类上限，不作为最终聚类路线。
