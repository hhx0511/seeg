import torch
import torch.nn as nn
import numpy as np
import pywt
import mne
from tqdm import tqdm
from scipy.signal import hilbert
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from spikingjelly.activation_based import neuron, layer, functional

# ====================== 1. 时频-空间联合脉冲编码模块 ======================
class TimeFreqSpatialPulseEncoder(nn.Module):
    def __init__(self, in_channels=22, sampling_rate=250, wavelet='db4', levels=4, k=1.8):
        super().__init__()
        self.in_channels = in_channels
        self.sampling_rate = sampling_rate
        self.wavelet = wavelet
        self.levels = levels
        self.k = k
        self.n_bands = levels + 1  # 近似系数+细节系数
        
        # 10-20系统22通道归一化坐标
        self.eeg_coords = torch.tensor([
            [-0.5, 0.5], [0.5, 0.5], [-0.3, 0.7], [0.3, 0.7], [-0.7, 0.3], [0.7, 0.3],
            [-0.5, 0.3], [0.5, 0.3], [0, 0.5], [-0.3, 0.3], [0.3, 0.3], [-0.5, 0],
            [0.5, 0], [0, 0], [-0.3, 0], [0.3, 0], [-0.5, -0.3], [0.5, -0.3],
            [0, -0.3], [-0.3, -0.3], [0.3, -0.3], [0, -0.5]
        ], dtype=torch.float32)
        
        # 位置嵌入
        self.pos_embedding = self._generate_pos_embedding(self.eeg_coords, d_model=32)
        self.pe_proj = nn.Linear(32, 1)
        
        # 脑区分组（前额叶/中央区/顶叶/颞叶/枕叶）
        self.brain_regions = torch.zeros((22, 5), dtype=torch.float32)
        self.brain_regions[0:4, 0] = 1    # 前额叶
        self.brain_regions[4:10, 1] = 1   # 中央区
        self.brain_regions[10:14, 2] = 1  # 顶叶
        self.brain_regions[14:18, 3] = 1  # 颞叶
        self.brain_regions[18:22, 4] = 1  # 枕叶
        self.region_proj = nn.Linear(5, 1)
        
        # PLV滑动窗口参数
        self.plv_window = int(0.2 * sampling_rate)  # 200ms窗口
        self.plv_step = int(0.05 * sampling_rate)   # 50ms步长

    def _generate_pos_embedding(self, coords, d_model=32):
        pe = torch.zeros(coords.shape[0], d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(coords[:, 0:1] * div_term)
        pe[:, 1::2] = torch.cos(coords[:, 0:1] * div_term)
        pe[:, d_model//2::2] = torch.sin(coords[:, 1:2] * div_term)
        pe[:, d_model//2+1::2] = torch.cos(coords[:, 1:2] * div_term)
        return nn.Parameter(pe, requires_grad=False)

    def wavelet_decompose(self, eeg_data):
        N, C, T = eeg_data.shape
        coeffs_list = []
        
        for n in range(N):
            sample_coeffs = []
            for c in range(C):
                signal = eeg_data[n, c].cpu().numpy()
                coeffs = pywt.wavedec(signal, self.wavelet, level=self.levels)
                # 上采样到原始时间长度
                coeffs_upsampled = []
                for i, c in enumerate(reversed(coeffs[:-1])):
                    coeffs_upsampled.append(pywt.upcoef('d', c, self.wavelet, level=i+1, take=T))
                coeffs_upsampled.append(pywt.upcoef('a', coeffs[-1], self.wavelet, level=self.levels, take=T))
                sample_coeffs.append(np.stack(coeffs_upsampled, axis=0))
            coeffs_list.append(np.stack(sample_coeffs, axis=0))
        
        return torch.tensor(np.stack(coeffs_list, axis=0), dtype=torch.float32)

    def calc_dynamic_plv(self, eeg_data):
        N, C, T = eeg_data.shape
        analytic = hilbert(eeg_data.cpu().numpy(), axis=2)
        phase = np.angle(analytic)
        plv_matrix = np.zeros((N, C, C, T))
        
        for t in range(self.plv_window, T, self.plv_step):
            window_phase = phase[:, :, t-self.plv_window:t]
            delta_phase = window_phase[:, :, np.newaxis, :] - window_phase[:, np.newaxis, :, :]
            plv = np.abs(np.sum(np.exp(1j * delta_phase), axis=-1)) / self.plv_window
            plv_matrix[:, :, :, t-self.plv_step:t] = plv[:, :, :, np.newaxis]
        
        return torch.tensor(plv_matrix, dtype=torch.float32)

    def forward(self, eeg_data):
        N, C, T = eeg_data.shape
        device = eeg_data.device
        
        # 1. 小波时频分解
        wav_coeffs = self.wavelet_decompose(eeg_data).to(device)
        
        # 2. 动态PLV计算
        plv_matrix = self.calc_dynamic_plv(eeg_data).to(device)
        
        # 3. 拓扑门控
        pe_weights = torch.sigmoid(self.pe_proj(self.pos_embedding.to(device)))
        wav_topo = wav_coeffs * pe_weights.unsqueeze(0).unsqueeze(-1)
        
        # 4. 功能连接门控（图卷积聚合）
        wav_conn = torch.einsum('nclt,ncct->nclt', wav_topo, plv_matrix.unsqueeze(2))
        
        # 5. 脑区门控
        region_avg = torch.einsum('nclt,cr->nrl', wav_conn, self.brain_regions.to(device)) / C
        region_weights = torch.sigmoid(self.region_proj(region_avg.unsqueeze(-1)))
        brain_weights = torch.einsum('nrt,cr->nct', region_weights.squeeze(-1), self.brain_regions.to(device))
        wav_fused = wav_conn * brain_weights.unsqueeze(2)
        
        # 6. 自适应脉冲编码
        mu = torch.mean(wav_fused, dim=(0, 3), keepdim=True)
        std = torch.std(wav_fused, dim=(0, 3), keepdim=True)
        s_conn_global = torch.mean(plv_matrix, dim=(1, 2, 3), keepdim=True)
        thresholds = mu + self.k * std * (1 - s_conn_global.unsqueeze(2))
        
        spike_seq = (wav_fused > thresholds).float()
        
        # 展平频带维度：[N, C, L, T] → [N, C*L, T]
        spike_seq = spike_seq.reshape(N, C*self.n_bands, T)
        
        return spike_seq, plv_matrix

# ====================== 2. 多尺度时空脉冲图卷积模块 ======================
class SpikingGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, tau=20.0, v_threshold=1.0):
        super().__init__()
        self.linear = layer.Linear(in_channels, out_channels, bias=False, step_mode='m')
        self.lif = neuron.LIFNode(tau=tau, v_threshold=v_threshold, step_mode='m')
        
    def forward(self, x_spike, adj_matrix):
        N, C, T = x_spike.shape
        functional.reset_net(self)
        
        out_spike_list = []
        for t in range(T):
            x_t = x_spike[:, :, t]
            adj_t = adj_matrix[:, :, :, t]
            x_agg = torch.bmm(adj_t, x_t.unsqueeze(-1)).squeeze(-1)
            out = self.linear(x_agg)
            out_spike = self.lif(out)
            out_spike_list.append(out_spike.unsqueeze(-1))
        
        return torch.cat(out_spike_list, dim=-1)

class MultiScaleSpatiotemporalGCN(nn.Module):
    def __init__(self, in_channels=110, out_channels_list=[16,32,16], 
                 kernel_size_list=[10,25,50], tau=20.0, v_threshold=1.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels_list = out_channels_list
        self.kernel_size_list = kernel_size_list
        self.num_scales = len(kernel_size_list)
        
        # 多尺度时间卷积
        self.temporal_convs = nn.ModuleList()
        # 多尺度脉冲图卷积
        self.graph_convs = nn.ModuleList()
        # 多尺度LIF神经元
        self.lif_layers = nn.ModuleList()
        
        for out_c, kernel_size in zip(out_channels_list, kernel_size_list):
            self.temporal_convs.append(
                layer.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_c,
                    kernel_size=kernel_size,
                    padding=kernel_size//2,
                    bias=False,
                    step_mode='m'
                )
            )
            self.graph_convs.append(
                SpikingGraphConv(
                    in_channels=out_c,
                    out_channels=out_c,
                    tau=tau,
                    v_threshold=v_threshold
                )
            )
            self.lif_layers.append(
                neuron.LIFNode(tau=tau, v_threshold=v_threshold, step_mode='m')
            )
        
        self.avg_pool = layer.AdaptiveAvgPool1d(1, step_mode='m')

    def build_dynamic_graph(self, spike_seq, plv_matrix, scale_window):
        N, C, T = spike_seq.shape
        adj_matrices = []
        
        for t in range(0, T, scale_window):
            end = min(t+scale_window, T)
            window_plv = torch.mean(plv_matrix[:, :, :, t:end], dim=-1)
            # 保留前30%最强连接
            threshold = torch.quantile(window_plv, 0.7, dim=(1,2), keepdim=True)
            adj = (window_plv > threshold).float()
            # 添加自环并归一化
            adj = adj + torch.eye(C, device=adj.device).unsqueeze(0)
            deg = torch.sum(adj, dim=-1, keepdim=True)
            adj_norm = adj / torch.sqrt(deg * deg.transpose(1,2) + 1e-8)
            adj_matrices.append(adj_norm.unsqueeze(-1).repeat(1,1,1,end-t))
        
        return torch.cat(adj_matrices, dim=-1)

    def forward(self, x_spike, plv_matrix):
        functional.reset_net(self)
        scale_features = []
        
        for i in range(self.num_scales):
            # 时间卷积提取时序特征
            temp_feat = self.temporal_convs[i](x_spike)
            temp_spike = self.lif_layers[i](temp_feat)
            
            # 构建对应尺度的动态图
            scale_window = self.kernel_size_list[i]
            adj_matrix = self.build_dynamic_graph(temp_spike, plv_matrix, scale_window)
            
            # 图卷积提取空间拓扑特征
            graph_spike = self.graph_convs[i](temp_spike, adj_matrix)
            scale_features.append(graph_spike)
        
        # 多尺度特征融合
        fused_feat = torch.cat(scale_features, dim=1)
        pooled_feat = self.avg_pool(fused_feat).squeeze(-1)
        normalized_feat = torch.nn.functional.normalize(pooled_feat, p=2, dim=1)
        
        return normalized_feat, fused_feat

# ====================== 3. 无监督脉冲聚类层 ======================
class UnsupervisedSpikingClusteringLayer(nn.Module):
    def __init__(self, in_features=64, n_clusters=4, tau=20.0, v_threshold=1.0):
        super().__init__()
        self.n_clusters = n_clusters
        self.fc = layer.Linear(in_features, n_clusters, bias=False, step_mode='m')
        self.lif = neuron.LIFNode(tau=tau, v_threshold=v_threshold, step_mode='m')
        
        # STDP超参数
        self.tau_plus = 20.0
        self.tau_minus = 20.0
        self.A_plus = 0.01
        self.A_minus = 0.0105
        self.alpha = 0.6  # 时空平衡系数
        
        # IP规则超参数
        self.target_firing_rate = 1.0 / n_clusters
        self.eta_theta = 0.001
        self.tau_theta = 100.0

    def forward(self, x_spike):
        N, D, T = x_spike.shape
        functional.reset_net(self)
        
        out_spike_list = []
        v_mem_list = []
        for t in range(T):
            x_t = x_spike[:, :, t]
            out = self.fc(x_t)
            out_spike = self.lif(out)
            out_spike_list.append(out_spike.unsqueeze(-1))
            v_mem_list.append(self.lif.v.unsqueeze(-1))
        
        out_spike = torch.cat(out_spike_list, dim=-1)
        v_mem = torch.cat(v_mem_list, dim=-1)
        
        return out_spike, v_mem

    def stdp_weight_update(self, pre_spike, post_spike, winner_mask, plv_matrix):
        N, in_features, T = pre_spike.shape
        delta_w = torch.zeros_like(self.fc.weight)
        
        for n in range(N):
            winner_idx = torch.where(winner_mask[n] == 1)[0][0]
            pre_times = torch.where(pre_spike[n] == 1)[1]
            post_times = torch.where(post_spike[n, winner_idx] == 1)[0]
            
            # 时序STDP更新
            for t_pre in pre_times:
                for t_post in post_times:
                    delta_t = t_post - t_pre
                    if delta_t > 0:
                        delta_w[winner_idx, :] += self.A_plus * torch.exp(-delta_t / self.tau_plus)
                    elif delta_t < 0:
                        delta_w[winner_idx, :] -= self.A_minus * torch.exp(delta_t / self.tau_minus)
            
            # 空间约束更新
            plv_mean = torch.mean(plv_matrix[n], dim=1)[:in_features]
            delta_w[winner_idx, :] += (1 - self.alpha) * 0.005 * plv_mean * torch.sign(delta_w[winner_idx, :])
        
        # 权重更新与归一化
        self.fc.weight.data += delta_w
        self.fc.weight.data = torch.clamp(self.fc.weight.data, -1.0, 1.0)

    def ip_threshold_update(self, post_spike):
        N, n_clusters, T = post_spike.shape
        firing_rate = torch.sum(post_spike, dim=(0, 2)) / (N * T)
        
        # 阈值自适应更新
        self.lif.v_threshold.data = self.tau_theta * self.lif.v_threshold.data + \
                                    self.eta_theta * (firing_rate - self.target_firing_rate)
        self.lif.v_threshold.data = torch.clamp(self.lif.v_threshold.data, 0.5, 2.0)

# ====================== 4. 数据加载与预处理 ======================
def load_bci_competition_iv_2a(data_path, subject_id=1):
    """加载BCI Competition IV 2a数据集单个被试数据"""
    raw = mne.io.read_raw_gdf(f"{data_path}/A0{subject_id}T.gdf", preload=True)
    events, event_id = mne.events_from_annotations(raw)
    
    # 选择EEG通道（前22个）
    picks = mne.pick_types(raw.info, eeg=True, stim=False, eog=False)[:22]
    
    # 事件定义：769=左手,770=右手,771=脚,772=舌头
    event_id = {'769': 769, '770': 770, '771': 771, '772': 772}
    
    # 提取试验数据：事件后0.5-2.5秒（共2000ms，500个时间步）
    epochs = mne.Epochs(raw, events, event_id, tmin=0.5, tmax=2.5, 
                        picks=picks, baseline=None, preload=True)
    
    # 预处理：8-30Hz带通滤波（运动想象μ/β节律）
    epochs.filter(8, 30, fir_design='firwin')
    
    # 转换为numpy数组
    X = epochs.get_data()  # [N, C, T]
    y = epochs.events[:, -1] - 769  # 标签转换为0-3
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

# ====================== 5. 训练与验证函数 ======================
def cluster_accuracy(y_true, y_pred):
    """使用匈牙利算法对齐聚类标签与真实标签，计算准确率"""
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    assert y_true.size == y_pred.size
    
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    label_map = {row: col for row, col in zip(row_ind, col_ind)}
    y_pred_mapped = np.array([label_map[p] for p in y_pred])
    
    return np.sum(y_pred_mapped == y_true) / y_true.size

def train_model(model, encoder, gcn, cluster_layer, X_train, y_train, epochs=50, device='cuda'):
    """无监督训练完整流程"""
    X_train = X_train.to(device)
    best_acc = 0.0
    best_ari = 0.0
    best_nmi = 0.0
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        # 1. 时频-空间联合脉冲编码
        spike_seq, plv_matrix = encoder(X_train)
        
        # 2. 多尺度时空图卷积特征提取
        _, fused_feat = gcn(spike_seq, plv_matrix)
        
        # 3. 无监督聚类前向传播
        post_spike, _ = cluster_layer(fused_feat)
        
        # 4. WTA赢家神经元筛选
        total_spike = torch.sum(post_spike, dim=-1)
        winner_idx = torch.argmax(total_spike, dim=-1)
        winner_mask = torch.nn.functional.one_hot(winner_idx, num_classes=cluster_layer.n_clusters)
        
        # 5. STDP权重更新
        cluster_layer.stdp_weight_update(fused_feat, post_spike, winner_mask, plv_matrix)
        
        # 6. IP阈值自适应更新
        cluster_layer.ip_threshold_update(post_spike)
        
        # 7. 验证
        y_pred = winner_idx.cpu().numpy()
        y_true = y_train.numpy()
        
        acc = cluster_accuracy(y_true, y_pred)
        ari = adjusted_rand_score(y_true, y_pred)
        nmi = normalized_mutual_info_score(y_true, y_pred)
        firing_rate = torch.sum(post_spike) / (X_train.shape[0] * cluster_layer.n_clusters * fused_feat.shape[2])
        
        print(f"平均发放率: {firing_rate:.4f}")
        print(f"聚类准确率: {acc:.4f}, ARI: {ari:.4f}, NMI: {nmi:.4f}")
        
        # 保存最佳模型
        if acc > best_acc:
            best_acc = acc
            best_ari = ari
            best_nmi = nmi
            torch.save({
                'encoder': encoder.state_dict(),
                'gcn': gcn.state_dict(),
                'cluster_layer': cluster_layer.state_dict()
            }, 'best_stsc_gcn_model.pth')
    
    print("\n训练完成！最佳结果：")
    print(f"准确率: {best_acc:.4f}, ARI: {best_ari:.4f}, NMI: {best_nmi:.4f}")
    
    return best_acc, best_ari, best_nmi

# ====================== 6. 主函数 ======================
def main():
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据集路径（请修改为你的实际路径）
    DATA_PATH = "./BCI_Competition_IV_2a"
    SUBJECT_ID = 1
    
    # 加载数据
    print("加载BCI Competition IV 2a数据集...")
    X, y = load_bci_competition_iv_2a(DATA_PATH, SUBJECT_ID)
    print(f"数据形状: X={X.shape}, y={y.shape}")
    print(f"类别分布: {np.bincount(y.numpy())}")
    
    # 模型初始化
    print("\n初始化模型...")
    encoder = TimeFreqSpatialPulseEncoder(in_channels=22, sampling_rate=250).to(device)
    gcn = MultiScaleSpatiotemporalGCN(
        in_channels=22*5,  # 22通道×5个频带
        out_channels_list=[16, 32, 16],
        kernel_size_list=[10, 25, 50]  # 对应40ms/100ms/200ms感受野（250Hz）
    ).to(device)
    cluster_layer = UnsupervisedSpikingClusteringLayer(
        in_features=64,  # 16+32+16=64
        n_clusters=4
    ).to(device)
    
    # 开始训练
    print("\n开始无监督训练...")
    best_acc, best_ari, best_nmi = train_model(
        model=None,
        encoder=encoder,
        gcn=gcn,
        cluster_layer=cluster_layer,
        X_train=X,
        y_train=y,
        epochs=50,
        device=device
    )

if __name__ == "__main__":
    main()