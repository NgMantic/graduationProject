# -*- coding: utf-8 -*-
"""
OhioT1DM 快速训练 + 评估 + Clarke Error Grid
==============================================
对训练集下采样至~120K（与BrisT1D规模一致），batch=128, 20 epochs
预计 20 × ~4min ≈ 80 分钟完成
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime
import json
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_glucose_model import (
    MambaGlucosePredictor, GlucoseDataset, CompleteLoss, Trainer
)
from clarke_error_grid import clarke_error_grid, plot_clarke_error_grid, compute_clinical_metrics

OHIO_DATA = Path('./data/ohiot1dm')
BRIST1D_MODEL = Path('./outputs/training_20260109_165220/best_model.pth')
OUTPUT = Path('./outputs/ohio_cross_validation')

MODEL_CFG = dict(d_model=512, n_layers=6, d_state=16, expand=2, dropout=0.2,
                 use_cross_attention=True, n_heads=8, bidirectional=True, seq_len=72)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}\n')

    # ── 加载数据 ──
    X_train = np.load(OHIO_DATA / 'X_train.npy')
    y_train = np.load(OHIO_DATA / 'y_train.npy')
    X_val = np.load(OHIO_DATA / 'X_val.npy')
    y_val = np.load(OHIO_DATA / 'y_val.npy')
    X_test = np.load(OHIO_DATA / 'X_test.npy')
    y_test = np.load(OHIO_DATA / 'y_test.npy')

    # 下采样训练集（每5个取1个，保留时序多样性）
    step = max(1, len(X_train) // 120000)
    X_train = X_train[::step]
    y_train = y_train[::step]
    # 验证集也下采样
    vstep = max(1, len(X_val) // 20000)
    X_val = X_val[::vstep]
    y_val = y_val[::vstep]

    print(f'训练: {X_train.shape}  验证: {X_val.shape}  测试: {X_test.shape}')
    print(f'y范围: [{y_train.min():.2f}, {y_train.max():.2f}] mmol/L\n')

    input_dim = X_train.shape[1]
    train_ds = GlucoseDataset(X_train, y_train)
    val_ds = GlucoseDataset(X_val, y_val)
    test_ds = GlucoseDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=256)
    test_loader = DataLoader(test_ds, batch_size=256)

    # ── 创建模型 ──
    model = MambaGlucosePredictor(input_dim=input_dim, **MODEL_CFG).to(device)
    print(f'模型参数: {sum(p.numel() for p in model.parameters()):,}\n')

    criterion = CompleteLoss(alpha=0.1, beta=0.5, gamma=0.05, trend_mode='full')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = OUTPUT / f'ohio_train_{ts}'

    trainer = Trainer(model, train_loader, val_loader, test_loader,
                      criterion, optimizer, scheduler, device,
                      str(out_dir), current_bg_idx=train_ds.current_bg_idx)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'config.json', 'w') as f:
        json.dump({**MODEL_CFG, 'epochs': 20, 'batch_size': 128,
                   'dataset': 'OhioT1DM', 'train_subsample_step': step}, f, indent=2)

    # ── 训练 ──
    trainer.train(20)
    print(f'\n最佳RMSE: {trainer.best_rmse:.4f}')

    # ── Clarke Error Grid on Ohio test set ──
    print('\n' + '='*60)
    print('OhioT1DM Clarke Error Grid Analysis')
    print('='*60)

    model.load_state_dict(
        torch.load(out_dir / 'best_model.pth', map_location=device, weights_only=False)['model_state_dict']
    )
    model.eval()

    X_t = torch.FloatTensor(X_test).to(device)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), 256):
            preds.append(model(X_t[i:i+256]).cpu().numpy())
    predictions = np.concatenate(preds)

    rmse = np.sqrt(np.mean((predictions - y_test)**2))
    mae = np.mean(np.abs(predictions - y_test))
    print(f'测试 RMSE: {rmse:.4f}  MAE: {mae:.4f}')

    zones, zc = clarke_error_grid(y_test, predictions)
    n = len(zones)
    ab = (zc['A'] + zc['B']) / n * 100

    print(f'\nClarke Zones:')
    for z in 'ABCDE':
        print(f'  {z}: {zc[z]:>6d} ({zc[z]/n*100:.1f}%)')
    print(f'  A+B: {ab:.1f}%')

    eval_dir = out_dir / 'evaluation'
    eval_dir.mkdir(exist_ok=True)
    plot_clarke_error_grid(y_test, predictions, zones, zc,
                           eval_dir / 'clarke_grid_ohio.png')

    metrics = compute_clinical_metrics(y_test, predictions)
    result = {
        'dataset': 'OhioT1DM (native training)',
        'test_rmse': float(rmse), 'test_mae': float(mae),
        'clarke_zones': {z: {'count': zc[z], 'percent': zc[z]/n*100} for z in 'ABCDE'},
        'ab_percent': float(ab),
        'clinical_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                            for k, v in metrics.items()},
    }
    with open(eval_dir / 'ohio_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # ── 综合对比 ──
    print('\n' + '='*60)
    print('跨数据集综合对比')
    print('='*60)

    brist_path = Path('./outputs/clarke_analysis/clarke_results.json')
    transfer_path = OUTPUT / 'transfer_test/transfer_results.json'

    rows = [('BiMamba on BrisT1D', None, None),
            ('BiMamba on OhioT1DM (原生训练)', float(rmse), float(ab)),
            ('BrisT1D→OhioT1DM (迁移)', None, None)]

    if brist_path.exists():
        b = json.load(open(brist_path, encoding='utf-8'))
        rows[0] = ('BiMamba on BrisT1D', b['test_rmse'], b['ab_percent'])
    if transfer_path.exists():
        t = json.load(open(transfer_path, encoding='utf-8'))
        rows[2] = ('BrisT1D→OhioT1DM (迁移)', t['test_rmse'], t['ab_percent'])

    print(f'\n  {"实验":35s} {"RMSE":>10s} {"A+B%":>8s}')
    print(f'  {"-"*55}')
    for name, r, a in rows:
        rs = f'{r:.4f}' if r else '—'
        az = f'{a:.1f}' if a else '—'
        print(f'  {name:35s} {rs:>10s} {az:>8s}')

    # 保存综合报告
    report = {'brist1d': None, 'ohio_native': result, 'ohio_transfer': None}
    if brist_path.exists():
        report['brist1d'] = json.load(open(brist_path, encoding='utf-8'))
    if transfer_path.exists():
        report['ohio_transfer'] = json.load(open(transfer_path, encoding='utf-8'))
    with open(OUTPUT / 'comparison_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f'\n✅ 全部完成! 输出: {out_dir}')


if __name__ == '__main__':
    main()
