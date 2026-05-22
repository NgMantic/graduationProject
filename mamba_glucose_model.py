import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple

# 需要安装: pip install mamba-ssm
try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    print("警告: mamba-ssm未安装，将使用简化的LSTM替代")
    print("安装命令: pip install mamba-ssm")
    MAMBA_AVAILABLE = False


class MambaBlock(nn.Module):
    """Mamba Block with residual connection and normalization"""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()

        if MAMBA_AVAILABLE:
            self.mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            # 如果mamba-ssm不可用，使用LSTM作为替代
            self.mamba = nn.LSTM(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=1,
                batch_first=True,
                bidirectional=False
            )

        self.norm = nn.LayerNorm(d_model)
        self.is_mamba = MAMBA_AVAILABLE

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        residual = x
        x = self.norm(x)

        if self.is_mamba:
            x = self.mamba(x)
        else:
            x, _ = self.mamba(x)

        return x + residual


class BidirectionalMambaEncoder(nn.Module):
    """
    双向Mamba编码器
    同时使用前向和后向Mamba来捕获双向的时间依赖
    """

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 6,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = True
    ):
        super().__init__()
        self.bidirectional = bidirectional

        # 前向Mamba层
        self.forward_layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand)
            for _ in range(n_layers)
        ])

        # 后向Mamba层（仅双向模式）
        if bidirectional:
            self.backward_layers = nn.ModuleList([
                MambaBlock(d_model, d_state, d_conv, expand)
                for _ in range(n_layers)
            ])

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)

        # 前向编码
        forward_out = x
        for layer in self.forward_layers:
            forward_out = layer(forward_out)
            forward_out = self.dropout(forward_out)

        if self.bidirectional:
            # 后向编码（翻转序列）
            backward_out = torch.flip(x, dims=[1])  # 翻转序列维度
            for layer in self.backward_layers:
                backward_out = layer(backward_out)
                backward_out = self.dropout(backward_out)
            backward_out = torch.flip(backward_out, dims=[1])  # 翻转回来

            # 融合双向信息
            output = forward_out + backward_out
        else:
            output = forward_out

        output = self.norm(output)

        return output


class FeatureEmbedding(nn.Module):
    """
    特征嵌入层 - 简化版本
    直接处理所有特征，不区分类型
    """

    def __init__(
        self,
        input_dim: int,      # 输入特征维度
        d_model: int = 512   # 输出维度
    ):
        super().__init__()

        # 简单的线性投影（增加数值稳定性）
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model * 2),
            nn.LayerNorm(d_model * 2, eps=1e-6),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model, eps=1e-6),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        # x: (batch, n_features) 或 (batch, seq_len, n_features)

        # 如果是2D，扩展序列维度
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, n_features)

        # 投影到d_model维度
        x = self.projection(x)  # (batch, seq_len, d_model)

        return x


class CrossChannelAttention(nn.Module):
    """
    跨通道注意力机制
    捕获不同生理指标之间的交互关系
    """

    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()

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
        # x: (batch, seq_len, d_model)

        # Self-attention
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attention(x, x, x)
        x = residual + attn_out

        # Feed-forward
        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)

        return x


class GlucosePredictionHead(nn.Module):
    """血糖预测头"""

    def __init__(self, d_model: int = 512, hidden_dims: list = [256, 128, 64]):
        super().__init__()

        layers = []
        in_dim = d_model

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2)
            ])
            in_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(in_dim, 1))

        self.predictor = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        # 取最后一个时间步或平均池化

        # 方案1: 取最后一个时间步
        x = x[:, -1, :]

        # 方案2: 平均池化（可选）
        # x = x.mean(dim=1)

        # 预测
        output = self.predictor(x)

        return output.squeeze(-1)


class MambaGlucosePredictor(nn.Module):
    """
    完整的Mamba血糖预测模型

    架构:
    特征嵌入层（多模态）
    双向Mamba编码器
    跨通道注意力（可选）
    4. 预测头
    """

    def __init__(
        self,
        # 特征配置
        input_dim: int,               # 输入特征维度（自动从数据获取）
        # 模型配置（12G显存优化）
        d_model: int = 512,           # 主维度
        n_layers: int = 6,            # Mamba层数
        d_state: int = 16,            # SSM状态维度
        d_conv: int = 4,              # 卷积核大小
        expand: int = 2,              # 扩展因子
        # 注意力配置
        use_cross_attention: bool = True,
        n_heads: int = 8,
        # 预测头配置
        hidden_dims: list = None,
        # 正则化
        dropout: float = 0.1,
        # 双向控制
        bidirectional: bool = True,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        # 特征嵌入层（简化版本）
        self.feature_embedding = FeatureEmbedding(
            input_dim=input_dim,
            d_model=d_model
        )

        # 位置编码（可选）
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 100, d_model) * 0.02
        )

        # 双向Mamba编码器
        self.encoder = BidirectionalMambaEncoder(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            bidirectional=bidirectional
        )

        # 4. 跨通道注意力（可选）
        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attention = CrossChannelAttention(
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout
            )

        # 5. 预测头
        self.prediction_head = GlucosePredictionHead(
            d_model=d_model,
            hidden_dims=hidden_dims
        )

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x, return_attention: bool = False):
        """
        前向传播

        Args:
            x: 输入特征 tensor (batch, n_features)
            return_attention: 是否返回注意力权重

        Returns:
            predictions: (batch,) 血糖预测值
            attention_weights: (可选) 注意力权重
        """
        # x: (batch, n_features)

        # 特征嵌入
        x = self.feature_embedding(x)
        # x: (batch, 1, d_model)

        # 添加位置编码
        seq_len = x.size(1)
        x = x + self.positional_encoding[:, :seq_len, :]

        # 双向Mamba编码
        x = self.encoder(x)

        # 跨通道注意力（可选）
        attention_weights = None
        if self.use_cross_attention:
            x = self.cross_attention(x)

        # 预测
        predictions = self.prediction_head(x)

        if return_attention:
            return predictions, attention_weights
        return predictions

    def count_parameters(self):
        """计算模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============ 辅助函数 ============

def create_model_config(model_size: str = 'large'):
    """
    创建不同规模的模型配置

    Args:
        model_size: 'small', 'medium', 'large', 'xlarge'

    Returns:
        配置字典
    """

    configs = {
        'small': {
            'd_model': 256,
            'n_layers': 4,
            'd_state': 16,
            'n_heads': 4,
            'hidden_dims': [128, 64],
            'batch_size': 256,
            'expected_memory': '3-4GB'
        },
        'medium': {
            'd_model': 384,
            'n_layers': 6,
            'd_state': 16,
            'n_heads': 6,
            'hidden_dims': [192, 96, 48],
            'batch_size': 192,
            'expected_memory': '5-6GB'
        },
        'large': {
            'd_model': 512,
            'n_layers': 6,
            'd_state': 16,
            'n_heads': 8,
            'hidden_dims': [256, 128, 64],
            'batch_size': 128,
            'expected_memory': '7-8GB'
        },
        'xlarge': {
            'd_model': 768,
            'n_layers': 8,
            'd_state': 32,
            'n_heads': 12,
            'hidden_dims': [384, 192, 96],
            'batch_size': 64,
            'expected_memory': '10-12GB'
        }
    }

    return configs[model_size]


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试Mamba血糖预测模型")
    print("=" * 60)

    # 创建large配置（适合12G显存）
    config = create_model_config('large')
    print(f"\n使用配置: Large")
    print(f"预期显存: {config['expected_memory']}")

    # 模拟输入维度（预处理后的特征数）
    batch_size = config['batch_size']
    input_dim = 679  # 实际预处理后的特征数

    # 创建模型
    model = MambaGlucosePredictor(
        input_dim=input_dim,
        d_model=config['d_model'],
        n_layers=config['n_layers'],
        d_state=config['d_state'],
        n_heads=config['n_heads'],
        hidden_dims=config['hidden_dims'],
        use_cross_attention=True,
        dropout=0.1
    )

    # 统计参数
    n_params = model.count_parameters()
    print(f"\n模型参数量: {n_params:,} ({n_params/1e6:.2f}M)")

    # 测试前向传播
    dummy_input = torch.randn(batch_size, input_dim)

    print(f"\n测试输入: {dummy_input.shape}")

    # 前向传播
    with torch.no_grad():
        output = model(dummy_input)

    print(f"输出形状: {output.shape}")
    print(f"输出统计: min={output.min():.3f}, max={output.max():.3f}, mean={output.mean():.3f}")

    # 显存估计
    if torch.cuda.is_available():
        model = model.cuda()
        dummy_input = dummy_input.cuda()

        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            output = model(dummy_input)

        memory_used = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\n实际显存使用: {memory_used:.2f} GB")

    print("\n✅ 模型测试完成!")
