# -*- coding: utf-8 -*-
"""
公平对比：用序列输入(72×6)重新训练BiMamba+Attention模型
与LSTM/Transformer基线完全相同的数据、损失、优化器、轮数
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = Path(r'f:\桌面\tp\data')
OUT_DIR = Path(r'f:\桌面\tp\outputs\baseline_comparison\bimamba_seq')
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = {
    'batch_size': 128, 'epochs': 100, 'lr': 1e-4, 'weight_decay': 1e-2,
    'd_model': 256, 'n_layers': 4, 'd_state': 16, 'expand': 2,
    'dropout': 0.2, 'n_heads': 8, 'seq_len': 72, 'step_dim': 6,
}


class GlucoseDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X).view(-1, CONFIG['seq_len'], CONFIG['step_dim'])
        self.y = torch.FloatTensor(y.astype(np.float32))
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class SimpleLoss(nn.Module):
    def forward(self, pred, target):
        mse = F.mse_loss(pred, target)
        risk = torch.tensor(0.0, device=pred.device)
        low = target < 3.9
        high = target > 10.0
        if low.any(): risk = risk + torch.abs(pred[low] - target[low]).mean()
        if high.any(): risk = risk + torch.abs(pred[high] - target[high]).mean()
        return mse + 0.5 * risk


# ============ BiMamba+Attention (论文架构) ============
class MambaBlock(nn.Module):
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


class BidirectionalMambaEncoder(nn.Module):
    def __init__(self, d_model=256, n_layers=4, d_state=16, expand=2, dropout=0.1):
        super().__init__()
        self.forward_layers = nn.ModuleList([MambaBlock(d_model, d_state, expand) for _ in range(n_layers)])
        self.backward_layers = nn.ModuleList([MambaBlock(d_model, d_state, expand) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        fwd = x
        for layer in self.forward_layers:
            fwd = self.dropout(layer(fwd))
        bwd = torch.flip(x, dims=[1])
        for layer in self.backward_layers:
            bwd = self.dropout(layer(bwd))
        bwd = torch.flip(bwd, dims=[1])
        return self.norm(fwd + bwd)


class CrossChannelAttention(nn.Module):
    def __init__(self, d_model=256, n_heads=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout))

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attention(x, x, x)
        x = residual + attn_out
        residual = x
        x = self.norm2(x)
        return residual + self.ffn(x)


class BiMambaAttentionModel(nn.Module):
    """论文核心模型：BiMamba编码器 + 跨通道Self-Attention"""
    def __init__(self, input_dim=6, d_model=256, n_layers=4, d_state=16,
                 expand=2, n_heads=8, dropout=0.2, seq_len=72):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model),
            nn.GELU(), nn.Dropout(dropout))
        # 位置编码
        pe = torch.zeros(seq_len, d_model)
        pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
        # 核心
        self.encoder = BidirectionalMambaEncoder(d_model, n_layers, d_state, expand, dropout)
        self.cross_attention = CrossChannelAttention(d_model, n_heads, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.LayerNorm(d_model // 2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4), nn.LayerNorm(d_model // 4),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1))

    def forward(self, x):
        x = self.input_proj(x) + self.pe[:, :x.size(1)]
        x = self.encoder(x)
        x = self.cross_attention(x)
        x = self.norm(x[:, -1, :])
        return self.head(x).squeeze(-1)


# ============ 训练 ============
def main():
    print(f"设备: {DEVICE}")
    X_train = np.load(DATA_DIR / 'X_train_seq.npy')
    y_train = np.load(DATA_DIR / 'y_train.npy')
    X_val = np.load(DATA_DIR / 'X_val_seq.npy')
    y_val = np.load(DATA_DIR / 'y_val.npy')
    X_test = np.load(DATA_DIR / 'X_test_seq.npy')
    y_test = np.load(DATA_DIR / 'y_test.npy')
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    train_loader = DataLoader(GlucoseDataset(X_train, y_train), batch_size=CONFIG['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(GlucoseDataset(X_val, y_val), batch_size=CONFIG['batch_size'])
    test_loader = DataLoader(GlucoseDataset(X_test, y_test), batch_size=CONFIG['batch_size'])

    model = BiMambaAttentionModel(
        input_dim=CONFIG['step_dim'], d_model=CONFIG['d_model'],
        n_layers=CONFIG['n_layers'], d_state=CONFIG['d_state'],
        expand=CONFIG['expand'], n_heads=CONFIG['n_heads'],
        dropout=CONFIG['dropout'], seq_len=CONFIG['seq_len']
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BiMamba+Attention 参数量: {n_params:,}")

    criterion = SimpleLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])

    history = {'train_loss': [], 'val_loss': [], 'val_rmse': [], 'val_mae': [], 'lr': []}
    best_rmse = float('inf')
    best_state = None

    for epoch in range(CONFIG['epochs']):
        model.train()
        total_loss = 0
        for X_b, y_b in tqdm(train_loader, desc=f'BiMamba E{epoch+1}', leave=False):
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X_b)
            loss = criterion(pred, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        preds, tgts = [], []
        vl = 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                pred = model(X_b)
                vl += criterion(pred, y_b).item()
                preds.extend(pred.cpu().numpy())
                tgts.extend(y_b.cpu().numpy())
        preds, tgts = np.array(preds), np.array(tgts)
        val_rmse = np.sqrt(np.mean((preds - tgts)**2))
        val_mae = np.mean(np.abs(preds - tgts))
        scheduler.step()

        history['train_loss'].append(total_loss / len(train_loader))
        history['val_loss'].append(vl / len(val_loader))
        history['val_rmse'].append(float(val_rmse))
        history['val_mae'].append(float(val_mae))
        history['lr'].append(optimizer.param_groups[0]['lr'])

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"  E{epoch+1}: train={history['train_loss'][-1]:.4f} val_rmse={val_rmse:.4f} val_mae={val_mae:.4f}")

    # Test
    model.load_state_dict(best_state)
    model = model.to(DEVICE)
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            preds.extend(model(X_b).cpu().numpy())
            tgts.extend(y_b.cpu().numpy())
    preds, tgts = np.array(preds), np.array(tgts)
    test_rmse = np.sqrt(np.mean((preds - tgts)**2))
    test_mae = np.mean(np.abs(preds - tgts))
    test_mape = np.mean(np.abs((preds - tgts) / (tgts + 1e-8))) * 100

    result = {
        'name': 'BiMamba_Attention(Ours)',
        'params': n_params,
        'best_val_rmse': float(best_rmse),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'test_mape': float(test_mape),
    }
    print(f"\nBiMamba+Attention 最终结果:")
    print(f"  Best Val RMSE: {best_rmse:.4f}")
    print(f"  Test RMSE: {test_rmse:.4f}")
    print(f"  Test MAE: {test_mae:.4f}")
    print(f"  Test MAPE: {test_mape:.2f}%")

    pd.DataFrame(history).to_csv(OUT_DIR / 'training_history.csv', index=False)
    torch.save(best_state, OUT_DIR / 'best_model.pth')
    with open(OUT_DIR / 'result.json', 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 已保存: {OUT_DIR}")


if __name__ == '__main__':
    main()
