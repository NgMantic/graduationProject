import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys

# 设置绘图风格
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def safe_savefig(save_path, dpi=150):
    """Save figures with a fallback for low-memory environments."""
    try:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    except MemoryError:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')


def plot_training_results(training_dir, output_dir='./plots'):
    """
    绘制训练结果

    Args:
        training_dir: 训练输出目录
        output_dir: 图表保存目录
    """
    training_dir = Path(training_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据
    history_path = training_dir / 'training_history.csv'
    if not history_path.exists():
        print(f"❌ 未找到训练历史文件: {history_path}")
        return

    history = pd.read_csv(history_path)
    epochs = range(1, len(history) + 1)

    print(f"✓ 加载训练数据: {training_dir.name}")
    print(f"  Epochs: {len(history)}")
    print(f"  列: {list(history.columns)}")

    # ========== 综合图表（推荐） ==========
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Loss曲线（大图）
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(epochs, history['train_loss'], label='Train Loss',
            linewidth=2.5, marker='o', markersize=4, alpha=0.8)
    ax.plot(epochs, history['val_loss'], label='Val Loss',
            linewidth=2.5, marker='s', markersize=4, alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # 标注最佳epoch
    best_val_idx = history['val_loss'].idxmin()
    best_val_loss = history['val_loss'].iloc[best_val_idx]
    ax.plot(best_val_idx + 1, best_val_loss, 'r*', markersize=15,
            label=f'Best: {best_val_loss:.4f} (Epoch {best_val_idx + 1})')
    ax.legend(fontsize=11)

    # 训练损失详细图
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(epochs, history['train_loss'], linewidth=2, color='blue')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Train Loss', fontweight='bold')
    ax.set_title('Training Loss (Detail)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # RMSE
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(epochs, history['val_rmse'], linewidth=2.5,
            marker='o', markersize=4, color='orange')

    # 标注最佳值
    best_rmse = history['val_rmse'].min()
    best_rmse_idx = history['val_rmse'].idxmin()
    ax.axhline(y=best_rmse, color='red', linestyle='--', alpha=0.5)
    ax.text(len(epochs) * 0.65, best_rmse * 1.05,
            f'Best: {best_rmse:.4f}\nEpoch: {best_rmse_idx + 1}',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10)

    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('RMSE', fontweight='bold')
    ax.set_title('Validation RMSE', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # MAE
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(epochs, history['val_mae'], linewidth=2.5,
            marker='o', markersize=4, color='green')

    # 标注最佳值
    best_mae = history['val_mae'].min()
    best_mae_idx = history['val_mae'].idxmin()
    ax.axhline(y=best_mae, color='red', linestyle='--', alpha=0.5)
    ax.text(len(epochs) * 0.65, best_mae * 1.05,
            f'Best: {best_mae:.4f}\nEpoch: {best_mae_idx + 1}',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontsize=10)

    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('MAE', fontweight='bold')
    ax.set_title('Validation MAE', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # 学习率
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(epochs, history['learning_rate'], linewidth=2.5,
            marker='o', markersize=4, color='red')
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('Learning Rate', fontweight='bold')
    ax.set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # 总标题
    fig.suptitle(f'Training Analysis - {training_dir.name}',
                 fontsize=16, fontweight='bold')

    # 保存
    save_path = output_dir / 'comprehensive.png'
    safe_savefig(save_path, dpi=150)
    print(f"✓ 综合图表: {save_path}")
    plt.close()

    # ========== 分离的图表 ==========

    # Loss对比
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(epochs, history['train_loss'], label='Train Loss',
            linewidth=2.5, marker='o', markersize=4)
    ax.plot(epochs, history['val_loss'], label='Val Loss',
            linewidth=2.5, marker='s', markersize=4)

    # 标注最佳
    best_idx = history['val_loss'].idxmin()
    best_val = history['val_loss'].iloc[best_idx]
    ax.plot(best_idx + 1, best_val, 'r*', markersize=20)
    ax.annotate(
        f'Best: {best_val:.4f}\nEpoch: {best_idx + 1}',
        xy=(best_idx + 1, best_val),
        xycoords='data',
        xytext=(0.68, 0.85),
        textcoords='axes fraction',
        fontsize=11,
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', color='red', lw=2)
    )

    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    save_path = output_dir / 'loss_curves.png'
    safe_savefig(save_path, dpi=150)
    print(f"✓ 损失曲线: {save_path}")
    plt.close()

    # 评估指标
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # RMSE
    ax = axes[0]
    ax.plot(epochs, history['val_rmse'], linewidth=2.5,
            marker='o', markersize=4, color='orange')
    best_rmse = history['val_rmse'].min()
    best_rmse_idx = history['val_rmse'].idxmin()
    ax.axhline(y=best_rmse, color='red', linestyle='--', alpha=0.5)
    ax.plot(best_rmse_idx + 1, best_rmse, 'r*', markersize=20)
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('RMSE', fontweight='bold')
    ax.set_title(f'Validation RMSE (Best: {best_rmse:.4f} @ Epoch {best_rmse_idx + 1})',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # MAE
    ax = axes[1]
    ax.plot(epochs, history['val_mae'], linewidth=2.5,
            marker='o', markersize=4, color='green')
    best_mae = history['val_mae'].min()
    best_mae_idx = history['val_mae'].idxmin()
    ax.axhline(y=best_mae, color='red', linestyle='--', alpha=0.5)
    ax.plot(best_mae_idx + 1, best_mae, 'r*', markersize=20)
    ax.set_xlabel('Epoch', fontweight='bold')
    ax.set_ylabel('MAE', fontweight='bold')
    ax.set_title(f'Validation MAE (Best: {best_mae:.4f} @ Epoch {best_mae_idx + 1})',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = output_dir / 'metrics.png'
    safe_savefig(save_path, dpi=150)
    print(f"✓ 评估指标: {save_path}")
    plt.close()

    # 学习率
    fig, ax = plt.subplots(figsize=(10, 6))
    lr_series = history['learning_rate']
    ax.plot(epochs, lr_series, linewidth=2.5,
            marker='o', markersize=4, color='red')
    ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax.set_ylabel('Learning Rate', fontsize=12, fontweight='bold')
    ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    if (lr_series > 0).all():
        ax.set_yscale('log')
    else:
        print("??  学习率包含非正值，改用线性坐标绘图")
    ax.grid(True, alpha=0.3)

    # 标注初始和最终值（使用轴坐标避免超大边界）
    initial_lr = float(lr_series.iloc[0])
    final_lr = float(lr_series.iloc[-1])
    ax.text(0.02, 0.95, f'Initial: {initial_lr:.6f}',
            transform=ax.transAxes, va='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    ax.text(0.02, 0.85, f'Final: {final_lr:.6f}',
            transform=ax.transAxes, va='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

    save_path = output_dir / 'learning_rate.png'
    safe_savefig(save_path, dpi=150)
    print(f"✓ 学习率: {save_path}")
    plt.close()

    # ========== 打印摘要 ==========
    print("\n" + "=" * 60)
    print("训练摘要")
    print("=" * 60)
    print(f"\n📊 {training_dir.name}")
    print(f"  总Epochs: {len(history)}")
    print(f"\n损失:")
    print(f"  最佳验证损失: {history['val_loss'].min():.4f} (Epoch {history['val_loss'].idxmin() + 1})")
    print(f"  最终验证损失: {history['val_loss'].iloc[-1]:.4f}")
    print(f"  初始验证损失: {history['val_loss'].iloc[0]:.4f}")
    improvement = history['val_loss'].iloc[0] - history['val_loss'].min()
    improvement_pct = (improvement / history['val_loss'].iloc[0]) * 100
    print(f"  改进: {improvement:.4f} ({improvement_pct:.1f}%)")
    print(f"\nRMSE:")
    print(f"  最佳: {history['val_rmse'].min():.4f} (Epoch {history['val_rmse'].idxmin() + 1})")
    print(f"  最终: {history['val_rmse'].iloc[-1]:.4f}")
    print(f"\nMAE:")
    print(f"  最佳: {history['val_mae'].min():.4f} (Epoch {history['val_mae'].idxmin() + 1})")
    print(f"  最终: {history['val_mae'].iloc[-1]:.4f}")
    print(f"\n学习率:")
    print(f"  初始: {history['learning_rate'].iloc[0]:.6f}")
    print(f"  最终: {history['learning_rate'].iloc[-1]:.6f}")
    print("=" * 60)

    print(f"\n✅ 所有图表已保存到: {output_dir}")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        # 命令行指定目录
        training_dir = sys.argv[1]
    else:
        # 自动查找最新训练
        outputs_dir = Path('./outputs')
        if outputs_dir.exists():
            training_dirs = sorted([d for d in outputs_dir.iterdir()
                                    if d.is_dir() and d.name.startswith('training_')],
                                   key=lambda x: x.name, reverse=True)
            if training_dirs:
                training_dir = training_dirs[0]
                print(f"✓ 自动选择最新训练: {training_dir}")
            else:
                print("❌ 未找到训练结果目录")
                print("\n使用方法:")
                print("  python plot_simple.py [训练目录]")
                print("\n示例:")
                print("  python plot_simple.py outputs/training_20251210_204719")
                sys.exit(1)
        else:
            print("❌ 未找到outputs目录")
            sys.exit(1)

    plot_training_results(training_dir)
