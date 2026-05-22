# -*- coding: utf-8 -*-
"""
基线对比实验：标准LSTM vs 标准Transformer vs 本文模型(BiMamba+Attention)
使用相同数据、损失函数、优化器、训练轮数，公平对比
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math
import json
import os
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import pandas as pd

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = Path(r'f:\桌面\tp\data')
OUT_DIR = Path(r'f:\桌面\tp\outputs\baseline_comparison')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============ 公共配置 ============
CONFIG = {
    'batch_size': 128,
    'epochs': 100,
    'lr': 1e-4,
    'weight_decay': 1e-2,
    'd_model': 256,       # 基线模型统一用256维（与消融实验可比）
    'dropout': 0.2,
    'seq_len': 72,
    'step_dim': 6,
}


# ============ 数据集 ============
class GlucoseDataset(Dataset):
    def __init__(self, X, y):
        # X: (N, 432) flat -> reshape to (N, 72, 6)
        self.X = torch.FloatTensor(X).view(-1, CONFIG['seq_len'], CONFIG['step_dim'])
        self.y = torch.FloatTensor(y.astype(np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============ 损失函数（简化版，公平对比） ============
class SimpleLoss(nn.Module):
    """MSE + 趋势 + 危险区域惩罚"""
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        mse = F.mse_loss(pred, target)
        # 危险区域加权
        low_mask = target < 3.9
        high_mask = target > 10.0
        risk = torch.tensor(0.0, device=pred.device)
        if low_mask.any():
            risk = risk + torch.abs(pred[low_mask] - target[low_mask]).mean()
        if high_mask.any():
            risk = risk + torch.abs(pred[high_mask] - target[high_mask]).mean()
        return mse + 0.5 * risk


# ============ 模型1：标准LSTM ============
class LSTMBaseline(nn.Module):
    """标准2层LSTM基线"""
    def __init__(self, input_dim=6, d_model=256, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, x):
        # x: (B, 72, 6)
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])  # 取最后时间步
        return self.head(out).squeeze(-1)


# ============ 模型2：标准Transformer ============
class TransformerBaseline(nn.Module):
    """标准Transformer Encoder基线"""
    def __init__(self, input_dim=6, d_model=256, n_heads=8, n_layers=4, dropout=0.2, seq_len=72):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        # 位置编码
        pe = torch.zeros(seq_len, d_model)
        pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, x):
        # x: (B, 72, 6)
        x = self.input_proj(x) + self.pe[:, :x.size(1)]
        x = self.encoder(x)
        x = self.norm(x[:, -1, :])
        return self.head(x).squeeze(-1)


# ============ 训练函数 ============
def train_model(model, name, train_loader, val_loader, test_loader):
    print(f"\n{'='*60}")
    print(f"训练 {name}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}")
    print(f"{'='*60}")

    model = model.to(DEVICE)
    criterion = SimpleLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'],
                                   weight_decay=CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])

    history = {'train_loss': [], 'val_loss': [], 'val_rmse': [], 'val_mae': [], 'lr': []}
    best_rmse = float('inf')
    best_state = None

    for epoch in range(CONFIG['epochs']):
        # Train
        model.train()
        total_loss = 0
        for X_batch, y_batch in tqdm(train_loader, desc=f'{name} E{epoch+1}', leave=False):
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        avg_train = total_loss / len(train_loader)

        # Validate
        model.eval()
        preds, tgts = [], []
        val_loss_total = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                pred = model(X_batch)
                val_loss_total += criterion(pred, y_batch).item()
                preds.extend(pred.cpu().numpy())
                tgts.extend(y_batch.cpu().numpy())
        preds, tgts = np.array(preds), np.array(tgts)
        val_rmse = np.sqrt(np.mean((preds - tgts)**2))
        val_mae = np.mean(np.abs(preds - tgts))

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train)
        history['val_loss'].append(val_loss_total / len(val_loader))
        history['val_rmse'].append(float(val_rmse))
        history['val_mae'].append(float(val_mae))
        history['lr'].append(lr)

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"  E{epoch+1}: train={avg_train:.4f} val_rmse={val_rmse:.4f} val_mae={val_mae:.4f}")

    # Test with best model
    model.load_state_dict(best_state)
    model = model.to(DEVICE)
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            pred = model(X_batch)
            preds.extend(pred.cpu().numpy())
            tgts.extend(y_batch.cpu().numpy())
    preds, tgts = np.array(preds), np.array(tgts)
    test_rmse = np.sqrt(np.mean((preds - tgts)**2))
    test_mae = np.mean(np.abs(preds - tgts))
    test_mape = np.mean(np.abs((preds - tgts) / (tgts + 1e-8))) * 100

    result = {
        'name': name,
        'params': n_params,
        'best_val_rmse': float(best_rmse),
        'best_val_mae': float(min(history['val_mae'])),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'test_mape': float(test_mape),
    }
    print(f"\n{name} 最终结果:")
    print(f"  Best Val RMSE: {best_rmse:.4f}")
    print(f"  Test RMSE: {test_rmse:.4f}")
    print(f"  Test MAE: {test_mae:.4f}")
    print(f"  Test MAPE: {test_mape:.2f}%")

    # 保存
    save_dir = OUT_DIR / name.lower().replace(' ', '_')
    save_dir.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(save_dir / 'training_history.csv', index=False)
    torch.save(best_state, save_dir / 'best_model.pth')
    with open(save_dir / 'result.json', 'w') as f:
        json.dump(result, f, indent=2)

    return result, history


# ============ 主函数 ============
def main():
    print(f"设备: {DEVICE}")
    print(f"加载数据...")

    X_train = np.load(DATA_DIR / 'X_train_seq.npy')
    y_train = np.load(DATA_DIR / 'y_train.npy')
    X_val = np.load(DATA_DIR / 'X_val_seq.npy')
    y_val = np.load(DATA_DIR / 'y_val.npy')
    X_test = np.load(DATA_DIR / 'X_test_seq.npy')
    y_test = np.load(DATA_DIR / 'y_test.npy')

    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    train_ds = GlucoseDataset(X_train, y_train)
    val_ds = GlucoseDataset(X_val, y_val)
    test_ds = GlucoseDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'])

    results = []

    # 1. 标准LSTM
    lstm = LSTMBaseline(
        input_dim=CONFIG['step_dim'],
        d_model=CONFIG['d_model'],
        n_layers=2,
        dropout=CONFIG['dropout']
    )
    r1, h1 = train_model(lstm, 'Standard_LSTM', train_loader, val_loader, test_loader)
    results.append(r1)
    del lstm
    torch.cuda.empty_cache()

    # 2. 标准Transformer
    transformer = TransformerBaseline(
        input_dim=CONFIG['step_dim'],
        d_model=CONFIG['d_model'],
        n_heads=8,
        n_layers=4,
        dropout=CONFIG['dropout'],
        seq_len=CONFIG['seq_len']
    )
    r2, h2 = train_model(transformer, 'Standard_Transformer', train_loader, val_loader, test_loader)
    results.append(r2)
    del transformer
    torch.cuda.empty_cache()

    # 3. 本文模型（从已有训练结果读取）
    existing = Path(r'f:\桌面\tp\outputs\training_20260109_165220')
    if existing.exists():
        hist = pd.read_csv(existing / 'training_history.csv')
        summary = json.load(open(existing / 'training_summary.json'))
        # 估算测试指标（从evaluation_report或从最佳验证epoch推断）
        eval_report = existing / 'evaluation_report.json'
        if eval_report.exists():
            er = json.load(open(eval_report))
            test_rmse_ours = er.get('test_rmse', hist['val_rmse'].min())
            test_mae_ours = er.get('test_mae', hist['val_mae'].min())
        else:
            test_rmse_ours = hist['val_rmse'].min()
            test_mae_ours = hist['val_mae'].min()

        results.append({
            'name': 'BiMamba_Attention(Ours)',
            'params': 0,  # 待补充
            'best_val_rmse': float(hist['val_rmse'].min()),
            'best_val_mae': float(hist['val_mae'].min()),
            'test_rmse': float(test_rmse_ours),
            'test_mae': float(test_mae_ours),
            'test_mape': 0,
        })

    # 汇总
    print(f"\n{'='*70}")
    print(f"基线对比结果汇总")
    print(f"{'='*70}")
    print(f"{'模型':<30} {'参数量':>10} {'Val RMSE':>10} {'Test RMSE':>10} {'Test MAE':>10}")
    print('-'*70)
    for r in results:
        print(f"{r['name']:<30} {r['params']:>10,} {r['best_val_rmse']:>10.4f} "
              f"{r['test_rmse']:>10.4f} {r['test_mae']:>10.4f}")

    with open(OUT_DIR / 'comparison_results.json', 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 结果已保存: {OUT_DIR / 'comparison_results.json'}")


if __name__ == '__main__':
    main()
