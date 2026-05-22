# -*- coding: utf-8 -*-
"""
消融实验运行器
运行3组消融实验，隔离各组件贡献：
  1. d=512, 无CrossAttention → 隔离注意力机制贡献
  2. d=256, 有CrossAttention → 隔离模型容量贡献
  3. d=512, 有CrossAttention, 单向Mamba → 隔离双向编码贡献

已有实验（不需重跑）：
  - 基线: d=256, 无CrossAttention (training_20260109_153820)
  - 完整: d=512, 有CrossAttention, 双向 (training_20260109_165220)
"""
import subprocess
import sys
import os
import json
import time
from datetime import datetime

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_glucose_model.py')

# 3组消融实验配置
ABLATION_CONFIGS = [
    {
        'name': 'ablation1_no_attention',
        'desc': 'd=512, 双向Mamba, 无CrossAttention → 隔离注意力机制贡献',
        'overrides': {
            'd_model': 512,
            'n_layers': 6,
            'd_state': 16,
            'expand': 2,
            'dropout': 0.2,
            'use_cross_attention': False,
            'n_heads': 8,
            'bidirectional': True,
            'batch_size': 128,
            'epochs': 100,
            'learning_rate': 1e-4,
            'loss_alpha': 0.1,
            'loss_beta': 0.5,
            'loss_gamma': 0.05,
            'trend_mode': 'full',
        }
    },
    {
        'name': 'ablation2_small_with_attn',
        'desc': 'd=256, 双向Mamba, 有CrossAttention → 隔离模型容量贡献',
        'overrides': {
            'd_model': 256,
            'n_layers': 6,
            'd_state': 16,
            'expand': 2,
            'dropout': 0.2,
            'use_cross_attention': True,
            'n_heads': 8,
            'bidirectional': True,
            'batch_size': 256,
            'epochs': 100,
            'learning_rate': 1e-4,
            'loss_alpha': 0.1,
            'loss_beta': 0.5,
            'loss_gamma': 0.05,
            'trend_mode': 'full',
        }
    },
    {
        'name': 'ablation3_unidirectional',
        'desc': 'd=512, 单向Mamba, 有CrossAttention → 隔离双向编码贡献',
        'overrides': {
            'd_model': 512,
            'n_layers': 6,
            'd_state': 16,
            'expand': 2,
            'dropout': 0.2,
            'use_cross_attention': True,
            'n_heads': 8,
            'bidirectional': False,
            'batch_size': 128,
            'epochs': 100,
            'learning_rate': 1e-4,
            'loss_alpha': 0.1,
            'loss_beta': 0.5,
            'loss_gamma': 0.05,
            'trend_mode': 'full',
        }
    },
]


def patch_and_run(config_overrides, run_name):
    """修改 train_glucose_model.py 的 config 字典并运行"""
    # 读取训练脚本
    with open(SCRIPT, 'r', encoding='utf-8') as f:
        code = f.read()

    # 构建 output_dir
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f'./outputs/{run_name}_{ts}'
    config_overrides['output_dir'] = output_dir
    config_overrides['data_dir'] = './data'

    # 生成一个临时脚本，覆盖 config
    tmp_script = os.path.join(os.path.dirname(SCRIPT), f'_tmp_{run_name}.py')

    # 构建覆盖代码
    override_lines = []
    for k, v in config_overrides.items():
        if isinstance(v, str):
            override_lines.append(f"    config['{k}'] = '{v}'")
        elif isinstance(v, bool):
            override_lines.append(f"    config['{k}'] = {v}")
        else:
            override_lines.append(f"    config['{k}'] = {v}")
    override_block = '\n'.join(override_lines)

    # 在 main() 函数中注入覆盖代码（在 config = {...} 之后）
    marker = "    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')"
    if marker not in code:
        print(f"  [ERROR] 找不到注入标记")
        return None

    patched = code.replace(marker, f"    # === 消融实验覆盖 ===\n{override_block}\n    # === 覆盖结束 ===\n{marker}")

    with open(tmp_script, 'w', encoding='utf-8') as f:
        f.write(patched)

    print(f"  临时脚本: {tmp_script}")
    print(f"  输出目录: {output_dir}")

    # 运行
    result = subprocess.run(
        [sys.executable, tmp_script],
        cwd=os.path.dirname(SCRIPT),
    )

    # 清理临时脚本
    try:
        os.remove(tmp_script)
    except:
        pass

    return output_dir if result.returncode == 0 else None


def main():
    print('=' * 70)
    print('消融实验运行器 — 3组实验')
    print('=' * 70)
    print()

    results = {}

    for i, abl in enumerate(ABLATION_CONFIGS, 1):
        print(f'\n{"="*70}')
        print(f'[{i}/3] {abl["name"]}')
        print(f'  {abl["desc"]}')
        print(f'{"="*70}')

        start = time.time()
        output_dir = patch_and_run(abl['overrides'], abl['name'])
        elapsed = time.time() - start

        if output_dir:
            # 读取结果
            summary_path = os.path.join(output_dir, 'training_summary.json')
            if os.path.exists(summary_path):
                with open(summary_path, 'r') as f:
                    summary = json.load(f)
                results[abl['name']] = {
                    'output_dir': output_dir,
                    'best_rmse': summary.get('best_rmse'),
                    'elapsed_min': elapsed / 60,
                    **abl['overrides']
                }
                print(f'\n  [OK] Best RMSE: {summary["best_rmse"]:.4f}  ({elapsed/60:.1f} min)')
            else:
                print(f'\n  [WARN] 训练完成但未找到 summary')
                results[abl['name']] = {'output_dir': output_dir, 'elapsed_min': elapsed / 60}
        else:
            print(f'\n  [FAIL] 实验失败')
            results[abl['name']] = {'error': True}

    # 汇总
    print(f'\n\n{"="*70}')
    print('消融实验结果汇总')
    print(f'{"="*70}')

    # 加上已有实验
    print(f'\n{"实验名":35s} {"d_model":>8s} {"Attn":>6s} {"BiDir":>6s} {"Best RMSE":>10s}')
    print('-' * 70)

    # 已有基线
    print(f'{"基线 (已有)":35s} {"256":>8s} {"No":>6s} {"Yes":>6s} {"2.1556":>10s}')
    # 已有完整模型
    print(f'{"完整模型 (已有)":35s} {"512":>8s} {"Yes":>6s} {"Yes":>6s} {"1.0594":>10s}')

    for name, r in results.items():
        if 'error' in r:
            print(f'{name:35s} {"FAILED":>10s}')
        elif 'best_rmse' in r:
            d = r.get('d_model', '?')
            attn = 'Yes' if r.get('use_cross_attention') else 'No'
            bi = 'Yes' if r.get('bidirectional') else 'No'
            print(f'{name:35s} {str(d):>8s} {attn:>6s} {bi:>6s} {r["best_rmse"]:>10.4f}')

    # 保存汇总
    summary_file = os.path.join(os.path.dirname(SCRIPT), 'outputs', 'ablation_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\n结果已保存: {summary_file}')


if __name__ == '__main__':
    main()
