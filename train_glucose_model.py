import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import yaml
from tqdm import tqdm
import os
from datetime import datetime
import json
import pandas as pd
import math


class GlucoseDataset(Dataset):
    """血糖预测数据集"""

    def __init__(self, X, y, feature_names=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.feature_names = feature_names

        # 自动找到bg-0:00列的索引（当前血糖）
        self.current_bg_idx = None
        if feature_names is not None:
            for i, name in enumerate(feature_names):
                if 'bg-0:00' in name or 'bg-0' in name:
                    self.current_bg_idx = i
                    print(f"✓ 找到当前血糖列: {name} (索引 {i})")
                    break

            if self.current_bg_idx is None:
                # 尝试找任何bg-开头的最近时间点
                bg_cols = [(i, name) for i, name in enumerate(feature_names)
                          if name.startswith('bg-')]
                if bg_cols:
                    self.current_bg_idx = bg_cols[-1][0]  # 最后一个（最近）
                    print(f"⚠️ 使用近似当前血糖: {bg_cols[-1][1]} (索引 {bg_cols[-1][0]})")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    def get_current_bg(self, idx):
        """获取当前血糖值"""
        if self.current_bg_idx is not None:
            return self.X[idx, self.current_bg_idx]
        return None


def build_sequence_feature_names(sequence_meta):
    """根据序列元信息生成特征名顺序"""
    bases = sequence_meta.get('bases') or []
    time_tokens = sequence_meta.get('time_tokens') or []
    return [f"{base}-{time_token}" for time_token in time_tokens for base in bases]


class CompleteLoss(nn.Module):
    """完整的组合损失函数"""

    def __init__(self,
                 alpha=0.1,      # 趋势损失权重
                 beta=2.0,       # 危险区域权重
                 gamma=0.05,     # 方向惩罚权重
                 low_threshold=3.9,
                 high_threshold=10.0,
                 trend_mode='full'):  # 'full', 'sign', 'magnitude', 'combined'
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.trend_mode = trend_mode

    def forward(self, pred, target, features=None, current_bg_idx=None):
        """
        Args:
            pred: 预测值 (batch,)
            target: 真实值 (batch,)
            features: 特征矩阵 (batch, n_features) - 可选
            current_bg_idx: 当前血糖的特征索引 - 可选
        """
        # 主损失：MSE
        mse_loss = F.mse_loss(pred, target)

        # 趋势损失
        if features is not None and current_bg_idx is not None:
            trend_loss = self._trend_loss_full(pred, target, features, current_bg_idx)
        else:
            trend_loss = self._trend_loss_batch(pred, target)

        # 危险区域惩罚
        risk_loss = self._risk_loss(pred, target)

        # 方向惩罚（预测不应该超出真实值太多）
        direction_loss = self._direction_loss(pred, target)

        # 总损失
        total_loss = (mse_loss +
                     self.alpha * trend_loss +
                     self.beta * risk_loss +
                     self.gamma * direction_loss)

        return total_loss, {
            'mse': mse_loss.item(),
            'trend': trend_loss.item(),
            'risk': risk_loss.item(),
            'direction': direction_loss.item()
        }

    def _trend_loss_full(self, pred, target, features, current_bg_idx):
        """
        完整趋势损失（使用当前血糖）

        检查预测趋势和真实趋势的一致性
        """
        current_bg = features[:, current_bg_idx]

        # 真实趋势（未来相对当前的变化）
        real_trend = target - current_bg

        # 预测趋势（预测相对当前的变化）
        pred_trend = pred - current_bg

        if self.trend_mode == 'sign':
            # 只看符号一致性
            sign_match = (real_trend * pred_trend > 0).float()
            loss = 1.0 - sign_match.mean()

        elif self.trend_mode == 'magnitude':
            # 只看幅度一致性
            loss = F.mse_loss(pred_trend, real_trend)

        elif self.trend_mode == 'combined':
            # 符号 + 幅度
            sign_match = (real_trend * pred_trend > 0).float()
            magnitude_loss = F.mse_loss(pred_trend, real_trend)
            loss = (1.0 - sign_match.mean()) + magnitude_loss

        else:  # 'full'
            # 完整版本：符号一致性 + 幅度相似度 + 相对误差

            # 符号一致性
            sign_match = (real_trend * pred_trend > 0).float()
            sign_loss = 1.0 - sign_match.mean()

            # 幅度一致性（MSE）
            magnitude_loss = F.mse_loss(pred_trend, real_trend)

            # 相对误差（避免幅度差异过大）
            relative_error = torch.abs((pred_trend - real_trend) / (torch.abs(real_trend) + 1e-6))
            relative_loss = relative_error.mean()

            loss = sign_loss + magnitude_loss + 0.1 * relative_loss

        return loss

    def _trend_loss_batch(self, pred, target):
        """
        简化趋势损失（batch内相对）

        适用于没有当前血糖信息的情况
        """
        if len(pred) < 2:
            return torch.tensor(0.0, device=pred.device)

        # Batch内相邻样本的趋势
        pred_diff = pred[1:] - pred[:-1]
        target_diff = target[1:] - target[:-1]

        # 符号一致性
        sign_match = (pred_diff * target_diff > 0).float()
        sign_loss = 1.0 - sign_match.mean()

        # 幅度一致性
        magnitude_loss = F.mse_loss(pred_diff, target_diff)

        return sign_loss + magnitude_loss

    def _risk_loss(self, pred, target):
        """危险区域惩罚"""
        total_risk = torch.tensor(0.0, device=pred.device)

        # 低血糖惩罚（<3.9）
        low_mask = target < self.low_threshold
        if low_mask.any():
            low_error = torch.abs(pred[low_mask] - target[low_mask])
            total_risk += low_error.mean()

        # 高血糖惩罚（>10.0）
        high_mask = target > self.high_threshold
        if high_mask.any():
            high_error = torch.abs(pred[high_mask] - target[high_mask])
            total_risk += high_error.mean()

        return total_risk

    def _direction_loss(self, pred, target):
        """
        方向惩罚：预测不应该朝错误方向偏离太多

        例如：真实值下降，预测值不应该大幅上升
        """
        # 预测误差
        error = pred - target

        # 大幅高估或低估的惩罚
        overestimate_mask = error > 2.0
        underestimate_mask = error < -2.0

        direction_penalty = torch.tensor(0.0, device=pred.device)

        if overestimate_mask.any():
            direction_penalty += (error[overestimate_mask] - 2.0).pow(2).mean()

        if underestimate_mask.any():
            direction_penalty += (error[underestimate_mask] + 2.0).pow(2).mean()

        return direction_penalty


class MambaBlock(nn.Module):
    """简化的Mamba块"""

    def __init__(self, d_model, d_state=16, expand=2):
        super().__init__()
        d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=3, padding=1, groups=d_inner)
        self.out_proj = nn.Linear(d_inner, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        x = self.norm(x)

        x_and_res = self.in_proj(x)
        x, res = x_and_res.chunk(2, dim=-1)

        x = self.conv1d(x.transpose(1, 2)).transpose(1, 2)
        x = F.silu(x)
        x = x * torch.sigmoid(res)
        x = self.out_proj(x)

        return x + residual


class FeatureEmbedding(nn.Module):
    """特征嵌入层"""

    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.projection(x)


class PositionalEncoding(nn.Module):
    """可扩展的位置编码"""

    def __init__(self, d_model, max_len=128):
        super().__init__()
        self.d_model = d_model
        self.register_buffer('pe', self._build_pe(max_len))

    def _build_pe(self, length):
        pe = torch.zeros(length, self.d_model)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x):
        seq_len = x.size(1)
        if seq_len <= self.pe.size(1):
            pe = self.pe[:, :seq_len].to(dtype=x.dtype, device=x.device)
        else:
            pe = self._build_pe(seq_len).to(dtype=x.dtype, device=x.device)
        return x + pe


class BidirectionalMambaEncoder(nn.Module):
    """双向Mamba编码器"""

    def __init__(self, d_model=256, n_layers=4, d_state=16, expand=2, dropout=0.1, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        self.forward_layers = nn.ModuleList([
            MambaBlock(d_model, d_state, expand) for _ in range(n_layers)
        ])
        if bidirectional:
            self.backward_layers = nn.ModuleList([
                MambaBlock(d_model, d_state, expand) for _ in range(n_layers)
            ])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        forward_out = x
        for layer in self.forward_layers:
            forward_out = layer(forward_out)
            forward_out = self.dropout(forward_out)

        if self.bidirectional:
            backward_out = torch.flip(x, dims=[1])
            for layer in self.backward_layers:
                backward_out = layer(backward_out)
                backward_out = self.dropout(backward_out)
            backward_out = torch.flip(backward_out, dims=[1])
            output = forward_out + backward_out
        else:
            output = forward_out

        return self.norm(output)


class CrossChannelAttention(nn.Module):
    """跨通道注意力"""

    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attention(x, x, x)
        x = residual + attn_out

        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)

        return x


class GlucosePredictionHead(nn.Module):
    """血糖预测头"""

    def __init__(self, d_model, hidden_dims=None, dropout=0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [
                max(d_model // 2, 1),
                max(d_model // 4, 1),
                max(d_model // 8, 1)
            ]

        layers = []
        in_dim = d_model
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 1))
        self.predictor = nn.Sequential(*layers)

    def forward(self, x):
        x = x[:, -1, :]
        output = self.predictor(x)
        return output.squeeze(-1)


class MambaGlucosePredictor(nn.Module):
    """血糖预测模型"""

    def __init__(self,
                 input_dim,
                 d_model=256,
                 n_layers=4,
                 d_state=16,
                 expand=2,
                 dropout=0.1,
                 use_cross_attention=True,
                 n_heads=4,
                 hidden_dims=None,
                 seq_len=None,
                 max_seq_len=128,
                 bidirectional=True):
        super().__init__()
        self.seq_len = seq_len
        self.step_dim = input_dim
        if seq_len is not None and input_dim % seq_len == 0:
            self.step_dim = input_dim // seq_len
        else:
            self.seq_len = None

        self.feature_embedding = FeatureEmbedding(
            input_dim=self.step_dim,
            d_model=d_model,
            dropout=dropout
        )
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_seq_len)
        self.encoder = BidirectionalMambaEncoder(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            expand=expand,
            dropout=dropout,
            bidirectional=bidirectional
        )
        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attention = CrossChannelAttention(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout
            )
        self.prediction_head = GlucosePredictionHead(
            d_model=d_model,
            hidden_dims=hidden_dims,
            dropout=dropout
        )

    def forward(self, x):
        if x.dim() == 2 and self.seq_len is not None:
            x = x.view(x.size(0), self.seq_len, self.step_dim)

        x = self.feature_embedding(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)

        if self.use_cross_attention and x.size(1) > 1:
            x = self.cross_attention(x)

        return self.prediction_head(x)


class Trainer:
    """训练器"""

    def __init__(self, model, train_loader, val_loader, test_loader,
                 criterion, optimizer, scheduler, device, output_dir,
                 current_bg_idx=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.current_bg_idx = current_bg_idx

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_rmse': [],
            'val_mae': [],
            'learning_rate': []
        }

        self.best_rmse = float('inf')

    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        pbar = tqdm(self.train_loader, desc='训练')
        for features, targets in pbar:
            features, targets = features.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(features)

            # 使用完整损失（包含趋势损失）
            loss, loss_dict = self.criterion(
                outputs, targets,
                features=features,
                current_bg_idx=self.current_bg_idx
            )

            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'trend': f'{loss_dict["trend"]:.4f}',
                'risk': f'{loss_dict["risk"]:.4f}'
            })

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self, loader):
        """验证"""
        self.model.eval()
        total_loss = 0
        predictions = []
        targets_list = []

        for features, targets in loader:
            features, targets = features.to(self.device), targets.to(self.device)

            outputs = self.model(features)

            loss, _ = self.criterion(
                outputs, targets,
                features=features,
                current_bg_idx=self.current_bg_idx
            )

            total_loss += loss.item()
            predictions.extend(outputs.cpu().numpy())
            targets_list.extend(targets.cpu().numpy())

        predictions = np.array(predictions)
        targets_list = np.array(targets_list)

        rmse = np.sqrt(np.mean((predictions - targets_list) ** 2))
        mae = np.mean(np.abs(predictions - targets_list))

        return total_loss / len(loader), rmse, mae

    def train(self, epochs):
        """完整训练流程"""
        print(f"\n{'='*60}")
        print(f"开始训练")
        print(f"{'='*60}")

        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")

            # 训练
            train_loss = self.train_epoch()

            # 验证
            val_loss, val_rmse, val_mae = self.validate(self.val_loader)

            # 学习率调度
            if self.scheduler is not None:
                self.scheduler.step()

            # 记录
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_rmse)
            self.history['val_mae'].append(val_mae)
            self.history['learning_rate'].append(current_lr)

            # 打印
            print(f"训练损失: {train_loss:.4f}")
            print(f"验证损失: {val_loss:.4f}")
            print(f"验证RMSE: {val_rmse:.4f}")
            print(f"验证MAE: {val_mae:.4f}")
            print(f"学习率: {current_lr:.6f}")

            # 保存最佳模型
            if val_rmse < self.best_rmse:
                self.best_rmse = val_rmse
                self.save_checkpoint('best_model.pth', epoch, val_rmse)
                print(f"✓ 保存最佳模型 (RMSE: {val_rmse:.4f})")

            # 定期保存
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth', epoch, val_rmse)

        # 测试
        print(f"\n{'='*60}")
        print(f"测试集评估")
        print(f"{'='*60}")

        test_loss, test_rmse, test_mae = self.validate(self.test_loader)
        print(f"测试RMSE: {test_rmse:.4f}")
        print(f"测试MAE: {test_mae:.4f}")

        # 保存历史
        self.save_history()

    def save_checkpoint(self, filename, epoch, rmse):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'rmse': rmse,
            'history': self.history
        }

        torch.save(checkpoint, self.output_dir / filename)

    def save_history(self):
        """保存训练历史"""
        df = pd.DataFrame(self.history)
        df.to_csv(self.output_dir / 'training_history.csv', index=False)

        with open(self.output_dir / 'training_summary.json', 'w') as f:
            json.dump({
                'best_rmse': float(self.best_rmse),
                'final_train_loss': float(self.history['train_loss'][-1]),
                'final_val_loss': float(self.history['val_loss'][-1]),
                'final_val_rmse': float(self.history['val_rmse'][-1])
            }, f, indent=2)


def main():
    # 配置
    config = {
        'data_dir': './data',
        'output_dir': f'./outputs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'batch_size': 128,
        'epochs': 100,
        'learning_rate': 1e-4,
        'd_model': 512,
        'n_layers': 6,
        'd_state': 16,
        'expand': 2,
        'dropout': 0.2,
        'use_cross_attention': True,
        'n_heads': 8,
        'seq_len': None,
        'max_seq_len': 128,
        'use_sequence': False,
        'loss_alpha': 0.1,
        'loss_beta': 0.5,
        'loss_gamma': 0.05,
        'trend_mode': 'full'
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    use_sequence = bool(config.get('use_sequence')) or os.getenv('USE_SEQUENCE') == '1'
    sequence_meta = None
    if use_sequence:
        meta_path = Path(config['data_dir']) / 'sequence_meta.json'
        if not meta_path.exists():
            print("?? 未找到 sequence_meta.json，无法使用序列特征")
            return
        with open(meta_path, 'r', encoding='utf-8') as f:
            sequence_meta = json.load(f)
        if not config.get('seq_len'):
            config['seq_len'] = sequence_meta.get('seq_len')
        print(f"? 使用序列特征: seq_len={sequence_meta.get('seq_len')}, "
              f"step_dim={sequence_meta.get('step_dim')}")

    # 加载数据
    print("\n加载数据...")
    seq_suffix = '_seq' if use_sequence else ''
    X_train = np.load(f"{config['data_dir']}/X_train{seq_suffix}.npy")
    y_train = np.load(f"{config['data_dir']}/y_train.npy")
    X_val = np.load(f"{config['data_dir']}/X_val{seq_suffix}.npy")
    y_val = np.load(f"{config['data_dir']}/y_val.npy")
    X_test = np.load(f"{config['data_dir']}/X_test{seq_suffix}.npy")
    y_test = np.load(f"{config['data_dir']}/y_test.npy")

    print(f"  训练: {X_train.shape}")
    print(f"  验证: {X_val.shape}")
    print(f"  测试: {X_test.shape}")

    # 加载特征名（如果有）
    feature_names = None
    if use_sequence and sequence_meta:
        feature_names = build_sequence_feature_names(sequence_meta)
        print(f"? 使用序列特征名: {len(feature_names)} 个")
    else:
        try:
            import pickle
            with open(f"{config['data_dir']}/preprocessor_state.pkl", "rb") as f:
                state = pickle.load(f)
                feature_names = state.get('feature_names')
                print(f"? 加载特征名: {len(feature_names)} 个")
        except:
            print("?? 未找到特征名")

    train_dataset = GlucoseDataset(X_train, y_train, feature_names)
    val_dataset = GlucoseDataset(X_val, y_val, feature_names)
    test_dataset = GlucoseDataset(X_test, y_test, feature_names)

    current_bg_idx = train_dataset.current_bg_idx

    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'])
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'])

    # 模型
    print("\n创建模型...")
    model = MambaGlucosePredictor(
        input_dim=X_train.shape[1],
        d_model=config['d_model'],
        n_layers=config['n_layers'],
        d_state=config.get('d_state', 16),
        expand=config.get('expand', 2),
        dropout=config['dropout'],
        use_cross_attention=config.get('use_cross_attention', True),
        n_heads=config.get('n_heads', 4),
        hidden_dims=config.get('hidden_dims'),
        bidirectional=config.get('bidirectional', True),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {n_params:,}")

    # 损失函数
    criterion = CompleteLoss(
        alpha=config['loss_alpha'],
        beta=config['loss_beta'],
        gamma=config['loss_gamma'],
        trend_mode=config['trend_mode']
    )

    print(f"\n损失配置:")
    print(f"  趋势模式: {config['trend_mode']}")
    print(f"  趋势权重: {config['loss_alpha']}")
    print(f"  危险区域权重: {config['loss_beta']}")
    print(f"  方向惩罚权重: {config['loss_gamma']}")

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['epochs']
    )

    trainer = Trainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, scheduler, device,
        config['output_dir'], current_bg_idx
    )

    os.makedirs(config['output_dir'], exist_ok=True)
    with open(f"{config['output_dir']}/config.json", 'w') as f:
        json.dump(config, f, indent=2)

    trainer.train(config['epochs'])

    print(f"\n✅ 训练完成")
    print(f"输出目录: {config['output_dir']}")


if __name__ == '__main__':
    main()
