# -*- coding: utf-8 -*-
"""
Clarke Error Grid Analysis (Clarke W L et al., Diabetes Care, 1987)
==================================================================
对BrisT1D测试集进行Clarke误差网格分析，生成：
  1. Clarke Error Grid散点图
  2. 各区域(A/B/C/D/E)的样本数和百分比
  3. 额外临床指标：在±15%/±20%内的准确率、低/高血糖灵敏度

用法：直接运行即可，会自动加载最佳模型和测试集数据。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import matplotlib.patches as mpatches
from pathlib import Path
import json
import os
import sys

# ── 将 train_glucose_model.py 中的模型定义导入 ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_glucose_model import MambaGlucosePredictor, GlucoseDataset, CompleteLoss

# ============================================================
# 配置
# ============================================================
DATA_DIR = Path('./data')
BEST_MODEL_DIR = Path('./outputs/training_20260109_165220')
BEST_MODEL_PATH = BEST_MODEL_DIR / 'best_model.pth'
OUTPUT_DIR = Path('./outputs/clarke_analysis')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 模型配置（与训练时一致：seq_len=72, step_dim=6, input_dim=432）
MODEL_CONFIG = {
    'd_model': 512,
    'n_layers': 6,
    'd_state': 16,
    'expand': 2,
    'dropout': 0.2,
    'use_cross_attention': True,
    'n_heads': 8,
    'bidirectional': True,
    'seq_len': 72,
}


# ============================================================
# Clarke Error Grid 核心实现
# ============================================================
def clarke_error_grid(ref_values, pred_values):
    """
    Clarke Error Grid Analysis.
    
    根据 Clarke WL et al. (1987) 的定义，将每个(参考值, 预测值)对
    分类到 A/B/C/D/E 五个区域。
    
    注意：BrisT1D数据单位为 mmol/L，Clarke原始论文使用 mg/dL。
    换算关系：1 mmol/L = 18.0182 mg/dL
    
    Args:
        ref_values: 参考(真实)血糖值, mmol/L
        pred_values: 预测血糖值, mmol/L
    
    Returns:
        zones: 每个样本的区域标签 ('A','B','C','D','E')
        zone_counts: 各区域计数字典
    """
    # 转换为 mg/dL
    ref = np.array(ref_values) * 18.0182
    pred = np.array(pred_values) * 18.0182
    
    n = len(ref)
    zones = np.empty(n, dtype='<U1')
    
    for i in range(n):
        r, p = ref[i], pred[i]
        
        # Zone A: 临床准确区
        # 在参考值>=70时，预测值在参考值±20%内
        # 在参考值<70时，预测值也<70
        if (r >= 70 and abs(p - r) <= 0.2 * r) or (r < 70 and p < 70):
            zones[i] = 'A'
        
        # Zone E: 危险错误区
        # 参考值>=180 且 预测值<=70 (真实高血糖误判为低血糖)
        # 参考值<=70 且 预测值>=180 (真实低血糖误判为高血糖)
        elif (r >= 180 and p <= 70) or (r <= 70 and p >= 180):
            zones[i] = 'E'
        
        # Zone C: 不必要治疗区
        # 参考值在70-180之间（正常）但预测值>180（会导致不必要的胰岛素注射）
        # 参考值在70-180之间（正常）但预测值<70（会导致不必要的碳水补充）
        elif (70 <= r <= 180 and p > r + 110) or (70 <= r <= 180 and p < r - 110):
            zones[i] = 'C'
        
        # Zone D: 危险失败区
        # 参考值<70（低血糖）但预测值在70-180之间（未检测到）
        # 参考值>180（高血糖）但预测值在70-180之间（未检测到）
        elif (r < 70 and 70 <= p <= 180) or (r > 180 and 70 <= p <= 180):
            zones[i] = 'D'
        
        # Zone B: 良性偏差区（其余情况）
        else:
            zones[i] = 'B'
    
    zone_counts = {z: int(np.sum(zones == z)) for z in ['A', 'B', 'C', 'D', 'E']}
    return zones, zone_counts


def plot_clarke_error_grid(ref_mmol, pred_mmol, zones, zone_counts, save_path):
    """
    绘制Clarke Error Grid图。
    
    Args:
        ref_mmol: 参考值 (mmol/L)
        pred_mmol: 预测值 (mmol/L)
        zones: 区域标签
        zone_counts: 区域计数
        save_path: 保存路径
    """
    # 转换为 mg/dL 用于绘图（Clarke原始论文坐标系）
    ref = ref_mmol * 18.0182
    pred = pred_mmol * 18.0182
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 8), dpi=150)
    
    # 定义颜色
    colors = {'A': '#2ecc71', 'B': '#3498db', 'C': '#f39c12', 'D': '#e74c3c', 'E': '#8e44ad'}
    labels_cn = {'A': 'A (临床准确)', 'B': 'B (良性偏差)', 'C': 'C (不必要治疗)',
                 'D': 'D (危险失败)', 'E': 'E (危险错误)'}
    
    # 绘制散点
    for zone in ['A', 'B', 'C', 'D', 'E']:
        mask = zones == zone
        if mask.any():
            n_total = len(zones)
            pct = zone_counts[zone] / n_total * 100
            ax.scatter(ref[mask], pred[mask], c=colors[zone], s=3, alpha=0.4,
                      label=f'{labels_cn[zone]}: {zone_counts[zone]} ({pct:.1f}%)')
    
    # 绘制区域边界线
    ax.plot([0, 400], [0, 400], 'k-', linewidth=1)  # 对角线
    
    # Zone A 边界 (±20%)
    ax.plot([70, 400], [56, 320], 'k--', linewidth=0.8, alpha=0.5)  # 下界
    ax.plot([70, 400], [84, 480], 'k--', linewidth=0.8, alpha=0.5)  # 上界 (clipped)
    ax.plot([0, 70], [0, 70], 'k--', linewidth=0.8, alpha=0.5)  # <70区域
    
    # 参考线
    ax.axhline(y=70, color='gray', linewidth=0.5, alpha=0.3)
    ax.axhline(y=180, color='gray', linewidth=0.5, alpha=0.3)
    ax.axvline(x=70, color='gray', linewidth=0.5, alpha=0.3)
    ax.axvline(x=180, color='gray', linewidth=0.5, alpha=0.3)
    
    # 区域标签
    ax.text(30, 15, 'A', fontsize=20, fontweight='bold', alpha=0.3)
    ax.text(200, 200, 'A', fontsize=20, fontweight='bold', alpha=0.3)
    ax.text(350, 200, 'B', fontsize=20, fontweight='bold', alpha=0.3)
    ax.text(200, 350, 'B', fontsize=20, fontweight='bold', alpha=0.3)
    ax.text(30, 200, 'D', fontsize=20, fontweight='bold', alpha=0.3)
    ax.text(200, 30, 'D', fontsize=20, fontweight='bold', alpha=0.3)
    
    ax.set_xlim(0, max(ref.max(), pred.max()) * 1.05)
    ax.set_ylim(0, max(ref.max(), pred.max()) * 1.05)
    ax.set_xlabel('Reference Blood Glucose (mg/dL)', fontsize=12)
    ax.set_ylabel('Predicted Blood Glucose (mg/dL)', fontsize=12)
    ax.set_title('Clarke Error Grid Analysis\n(BrisT1D Test Set, 60-min Prediction)', fontsize=14)
    ax.legend(loc='upper left', fontsize=9, markerscale=3)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Clarke Error Grid图已保存: {save_path}")


def compute_clinical_metrics(ref, pred):
    """
    计算临床相关指标。
    
    Args:
        ref: 参考值 (mmol/L)
        pred: 预测值 (mmol/L)
    
    Returns:
        dict of clinical metrics
    """
    n = len(ref)
    abs_error = np.abs(pred - ref)
    
    # RMSE & MAE
    rmse = np.sqrt(np.mean((pred - ref) ** 2))
    mae = np.mean(abs_error)
    
    # MARD (Mean Absolute Relative Difference)
    valid = ref > 0.5  # 避免除以极小值
    mard = np.mean(abs_error[valid] / ref[valid]) * 100
    
    # ±15% 和 ±20% 准确率
    within_15 = np.mean(abs_error[valid] <= 0.15 * ref[valid]) * 100
    within_20 = np.mean(abs_error[valid] <= 0.20 * ref[valid]) * 100
    
    # 低血糖检测灵敏度 (<3.9 mmol/L)
    hypo_mask = ref < 3.9
    hypo_sensitivity = 0.0
    if hypo_mask.any():
        # 预测值也<4.5时认为检测到（宽松阈值）
        hypo_detected = pred[hypo_mask] < 4.5
        hypo_sensitivity = np.mean(hypo_detected) * 100
    
    # 高血糖检测灵敏度 (>10.0 mmol/L)
    hyper_mask = ref > 10.0
    hyper_sensitivity = 0.0
    if hyper_mask.any():
        hyper_detected = pred[hyper_mask] > 8.5
        hyper_sensitivity = np.mean(hyper_detected) * 100
    
    # 趋势准确率（相邻样本变化方向一致性）
    ref_diff = np.diff(ref)
    pred_diff = np.diff(pred)
    trend_acc = np.mean(np.sign(ref_diff) == np.sign(pred_diff)) * 100
    
    return {
        'RMSE (mmol/L)': rmse,
        'MAE (mmol/L)': mae,
        'MARD (%)': mard,
        '±15%准确率 (%)': within_15,
        '±20%准确率 (%)': within_20,
        '低血糖灵敏度 (%)': hypo_sensitivity,
        '低血糖样本数': int(hypo_mask.sum()),
        '高血糖灵敏度 (%)': hyper_sensitivity,
        '高血糖样本数': int(hyper_mask.sum()),
        '趋势方向准确率 (%)': trend_acc,
    }


# ============================================================
# 主流程
# ============================================================
def main():
    print('=' * 60)
    print('Clarke Error Grid Analysis')
    print('基于论文引用 [9]: Clarke WL et al., Diabetes Care, 1987')
    print('=' * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n设备: {device}")
    
    # ── 1. 加载数据 ──
    print("\n[1/4] 加载测试数据（序列特征 72×6=432维）...")
    X_test = np.load(DATA_DIR / 'X_test_seq.npy')
    y_test = np.load(DATA_DIR / 'y_test.npy')
    print(f"  X_test: {X_test.shape}")
    print(f"  y_test: {y_test.shape}, 范围: [{y_test.min():.2f}, {y_test.max():.2f}] mmol/L")
    
    # ── 2. 加载模型 ──
    print("\n[2/4] 加载最佳模型...")
    model = MambaGlucosePredictor(
        input_dim=X_test.shape[1],
        **MODEL_CONFIG
    ).to(device)
    
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数: {n_params:,}")
    print(f"  训练时最佳RMSE: {checkpoint.get('rmse', 'N/A')}")
    
    # ── 3. 推理 ──
    print("\n[3/4] 在测试集上推理...")
    X_tensor = torch.FloatTensor(X_test).to(device)
    
    all_preds = []
    batch_size = 256
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i+batch_size]
            preds = model(batch)
            all_preds.append(preds.cpu().numpy())
    
    predictions = np.concatenate(all_preds)
    
    test_rmse = np.sqrt(np.mean((predictions - y_test) ** 2))
    test_mae = np.mean(np.abs(predictions - y_test))
    print(f"  测试 RMSE: {test_rmse:.4f} mmol/L")
    print(f"  测试 MAE:  {test_mae:.4f} mmol/L")
    
    # ── 4. Clarke Error Grid 分析 ──
    print("\n[4/4] Clarke Error Grid 分析...")
    zones, zone_counts = clarke_error_grid(y_test, predictions)
    
    n_total = len(zones)
    print("\n  ┌─────────┬────────┬────────┐")
    print("  │  区域    │  样本数 │  百分比 │")
    print("  ├─────────┼────────┼────────┤")
    for zone in ['A', 'B', 'C', 'D', 'E']:
        cnt = zone_counts[zone]
        pct = cnt / n_total * 100
        desc = {'A': '临床准确', 'B': '良性偏差', 'C': '不必要治疗',
                'D': '危险失败', 'E': '危险错误'}[zone]
        print(f"  │ {zone} {desc} │ {cnt:>6d} │ {pct:>5.1f}%  │")
    print("  └─────────┴────────┴────────┘")
    
    ab_pct = (zone_counts['A'] + zone_counts['B']) / n_total * 100
    print(f"\n  A+B区域占比: {ab_pct:.1f}% (临床可接受标准: >95%)")
    
    # 临床指标
    print("\n  ── 临床评估指标 ──")
    metrics = compute_clinical_metrics(y_test, predictions)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")
    
    # 绘图
    plot_clarke_error_grid(
        y_test, predictions, zones, zone_counts,
        OUTPUT_DIR / 'clarke_error_grid_brist1d.png'
    )
    
    # 绘制预测vs真实散点图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    
    # 左图：散点图
    ax = axes[0]
    ax.scatter(y_test, predictions, s=1, alpha=0.2, c='steelblue')
    ax.plot([0, 25], [0, 25], 'r--', linewidth=1, label='理想预测线')
    ax.set_xlabel('真实血糖 (mmol/L)', fontsize=11)
    ax.set_ylabel('预测血糖 (mmol/L)', fontsize=11)
    ax.set_title(f'预测 vs 真实 (RMSE={test_rmse:.4f})', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # 右图：误差分布
    ax = axes[1]
    errors = predictions - y_test
    ax.hist(errors, bins=100, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvline(x=0, color='red', linewidth=1, linestyle='--')
    ax.axvline(x=np.mean(errors), color='orange', linewidth=1, linestyle='--',
              label=f'均值偏差: {np.mean(errors):.3f}')
    ax.set_xlabel('预测误差 (mmol/L)', fontsize=11)
    ax.set_ylabel('样本数', fontsize=11)
    ax.set_title('预测误差分布', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'prediction_analysis_brist1d.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  预测分析图已保存: {OUTPUT_DIR / 'prediction_analysis_brist1d.png'}")
    
    # 保存结果到JSON
    result = {
        'dataset': 'BrisT1D',
        'model': 'BiMamba-CrossAttention (d=512, L=6, H=8)',
        'test_samples': int(n_total),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'clarke_zones': {z: {'count': zone_counts[z], 'percent': zone_counts[z]/n_total*100}
                        for z in ['A', 'B', 'C', 'D', 'E']},
        'ab_percent': float(ab_pct),
        'clinical_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                            for k, v in metrics.items()},
    }
    
    with open(OUTPUT_DIR / 'clarke_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  结果已保存: {OUTPUT_DIR / 'clarke_results.json'}")
    
    print(f"\n✅ Clarke Error Grid 分析完成!")
    print(f"   输出目录: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
