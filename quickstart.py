import os
import sys
import argparse
import subprocess
from pathlib import Path
import torch
import json
import yaml
import shutil
from datetime import datetime


def check_environment():
    """检查环境配置"""
    print("=" * 60)
    print("环境检查")
    print("=" * 60)

    # Python版本
    python_version = sys.version.split()[0]
    print(f"✓ Python版本: {python_version}")

    # PyTorch
    try:
        import torch
        print(f"✓ PyTorch版本: {torch.__version__}")
        print(f"✓ CUDA可用: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            print(f"✓ 显存: {total_memory:.2f} GB")

            if total_memory < 8:
                print("⚠️  警告: 显存小于8GB，建议使用small或medium模型")
        else:
            print("⚠️  警告: CUDA不可用，将使用CPU训练（非常慢）")
    except ImportError:
        print("✗ PyTorch未安装")
        return False

    # Mamba SSM
    try:
        import mamba_ssm
        print(f"✓ mamba-ssm已安装")
    except ImportError:
        print("⚠️  mamba-ssm未安装，将使用简化Mamba替代")

    # 其他依赖
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'tqdm': 'tqdm',
        'yaml': 'pyyaml'
    }

    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name}已安装")
        except ImportError:
            print(f"✗ {package_name}未安装")
            return False

    print("=" * 60)
    return True


def check_data():
    """检查数据文件"""
    print("\n" + "=" * 60)
    print("数据文件检查")
    print("=" * 60)

    required_files = {
        'train.csv': ('训练数据', True),
        'activities.txt': ('活动类型列表', True),
        'test.csv': ('测试数据', False)
    }

    data_dir = Path('./data')
    data_dir.mkdir(exist_ok=True)

    all_required_exist = True
    for filename, (description, required) in required_files.items():
        filepath = data_dir / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / 1024 ** 2
            print(f"✓ {filename} - {description} ({size_mb:.2f} MB)")
        else:
            if required:
                print(f"✗ {filename} - {description} (未找到)")
                all_required_exist = False
            else:
                print(f"○ {filename} - {description} (未找到，可选)")

    print("=" * 60)

    if not all_required_exist:
        print("\n请将以下文件放入 ./data 目录:")
        print("  - train.csv")
        print("  - activities.txt")
        return False

    return True


def generate_config(args, output_path='./config.yaml'):
    """生成配置文件"""

    # 根据显存自动选择参数
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3

        if total_memory < 6:
            default_config = {
                'model_size': 'small',
                'd_model': 64,
                'n_layers': 2,
                'batch_size': 128
            }
        elif total_memory < 10:
            default_config = {
                'model_size': 'medium',
                'd_model': 128,
                'n_layers': 4,
                'batch_size': 256
            }
        elif total_memory < 12:
            default_config = {
                'model_size': 'large',
                'd_model': 256,
                'n_layers': 6,
                'batch_size': 512
            }
        else:
            default_config = {
                'model_size': 'xlarge',
                'd_model': 512,
                'n_layers': 8,
                'batch_size': 1024
            }
    else:
        # CPU默认配置
        default_config = {
            'model_size': 'small',
            'd_model': 64,
            'n_layers': 2,
            'batch_size': 64
        }

    # 应用用户参数
    if args.model_size:
        size_configs = {
            'small': {'d_model': 64, 'n_layers': 2},
            'medium': {'d_model': 128, 'n_layers': 4},
            'large': {'d_model': 256, 'n_layers': 6},
            'xlarge': {'d_model': 512, 'n_layers': 8}
        }
        default_config['model_size'] = args.model_size
        default_config.update(size_configs[args.model_size])

    if args.batch_size:
        default_config['batch_size'] = args.batch_size

    # 完整配置
    config = {
        'data': {
            'data_dir': './data',
            'output_dir': f'./outputs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        },
        'model': {
            'name': 'MambaGlucose',
            'model_size': default_config['model_size'],
            'd_model': default_config['d_model'],
            'n_layers': default_config['n_layers'],
            'd_state': 16,
            'expand': 2,
            'dropout': 0.1
        },
        'training': {
            'epochs': args.epochs,
            'batch_size': default_config['batch_size'],
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'gradient_clip': 1.0,
            'scheduler': 'cosine',
            'warmup_epochs': 5
        },
        'loss': {
            'alpha': 0.1,  # 趋势损失权重
            'beta': 2.0,  # 危险区域权重
            'gamma': 0.05,  # 方向惩罚权重
            'trend_mode': 'full'
        },
        'validation': {
            'val_split': 0.1,
            'test_split': 0.2,
            'random_seed': 42
        }
    }

    # 保存配置
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"\n✓ 配置文件已生成: {output_path}")
    print(f"  模型规模: {config['model']['model_size']}")
    print(f"  d_model: {config['model']['d_model']}")
    print(f"  n_layers: {config['model']['n_layers']}")
    print(f"  batch_size: {config['training']['batch_size']}")
    print(f"  epochs: {config['training']['epochs']}")

    return config


def run_preprocessing(preprocess_script='preprocess_brist1d.py'):
    """运行数据预处理"""
    print("\n" + "=" * 60)
    print("步骤 1/3: 数据预处理")
    print("=" * 60)

    # 检查是否已有预处理数据
    required_files = [
        './data/X_train.npy',
        './data/y_train.npy',
        './data/X_val.npy',
        './data/y_val.npy',
        './data/X_test.npy',
        './data/y_test.npy'
    ]

    all_exist = all(Path(f).exists() for f in required_files)

    if all_exist:
        print("✓ 检测到已预处理的数据:")
        for f in required_files:
            print(f"  - {f}")

        response = input("\n是否重新预处理? (y/n): ")
        if response.lower() != 'y':
            print("跳过预处理")
            return True

    # 运行预处理
    print(f"\n运行预处理: {preprocess_script}")
    try:
        result = subprocess.run(
            ['python', preprocess_script],
            check=True,
            capture_output=True,
            text=True
        )

        print(result.stdout)
        print("✓ 预处理完成")

        # 验证输出
        if not all(Path(f).exists() for f in required_files):
            print("⚠️  警告: 部分预处理文件缺失")
            return False

        return True

    except subprocess.CalledProcessError as e:
        print(f"✗ 预处理失败")
        print(f"错误信息:\n{e.stderr}")
        return False
    except Exception as e:
        print(f"✗ 预处理出错: {e}")
        return False


def run_sequence_build(build_script='build_sequence_data.py', data_dir='./data'):
    """构建序列特征数据"""
    print("\n" + "=" * 60)
    print("序列特征构建")
    print("=" * 60)

    script_path = Path(build_script)
    if not script_path.exists():
        print(f"✗ 未找到脚本: {build_script}")
        return False

    required_files = [
        Path(data_dir) / 'X_train_seq.npy',
        Path(data_dir) / 'X_val_seq.npy',
        Path(data_dir) / 'X_test_seq.npy'
    ]

    if all(p.exists() for p in required_files):
        print("✓ 检测到已构建的序列数据:")
        for p in required_files:
            print(f"  - {p}")

        response = input("\n是否重新构建? (y/n): ")
        if response.lower() != 'y':
            print("跳过序列构建")
            return True

    print(f"\n运行序列构建: {build_script}")
    try:
        result = subprocess.run(
            ['python', build_script, '--data-dir', data_dir],
            check=True,
            capture_output=True,
            text=True
        )

        if result.stdout:
            print(result.stdout)

        meta_path = Path(data_dir) / 'sequence_meta.json'
        if meta_path.exists():
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                print(f"✓ 序列信息: seq_len={meta.get('seq_len')}, "
                      f"step_dim={meta.get('step_dim')}, "
                      f"input_dim={meta.get('input_dim')}")
            except Exception:
                print("⚠️  读取序列元信息失败")

        return True

    except subprocess.CalledProcessError as e:
        print("✗ 序列构建失败")
        print(f"错误信息:\n{e.stderr}")
        return False
    except Exception as e:
        print(f"✗ 序列构建出错: {e}")
        return False


def run_training(config, train_script='train_glucose_model.py', use_sequence=False):
    """运行模型训练"""
    print("\n" + "=" * 60)
    print("步骤 2/3: 模型训练")
    print("=" * 60)


    print(f"\n训练配置:")
    print(f"  模型: {config['model']['model_size']}")
    print(f"  轮数: {config['training']['epochs']}")
    print(f"  批次: {config['training']['batch_size']}")
    print(f"  学习率: {config['training']['learning_rate']}")
    if use_sequence:
        print("  使用序列特征: 是")

    # 运行训练
    print(f"\n运行训练: {train_script}")

    try:
        env = os.environ.copy()
        if use_sequence:
            env['USE_SEQUENCE'] = '1'
        result = subprocess.run(
            ['python', train_script],
            check=True,
            capture_output=False,
            text=True,
            env=env
        )

        print("\n✓ 训练完成")
        return True

    except subprocess.CalledProcessError as e:
        print(f"\n✗ 训练失败")
        print(f"返回码: {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        return False
    except Exception as e:
        print(f"\n✗ 训练出错: {e}")
        return False


def run_evaluation():
    """运行模型评估"""
    print("\n" + "=" * 60)
    print("步骤 3/3: 模型评估")
    print("=" * 60)

    # 查找最新的训练输出目录
    output_dirs = list(Path('./outputs').glob('training_*'))
    if not output_dirs:
        print("✗ 未找到训练输出目录")
        return False

    latest_dir = max(output_dirs, key=lambda x: x.stat().st_mtime)
    print(f"评估模型: {latest_dir}")

    # 检查模型文件
    best_model_path = latest_dir / 'best_model.pth'
    if not best_model_path.exists():
        print("✗ 未找到最佳模型文件")
        return False

    # 检查训练历史
    history_path = latest_dir / 'training_history.csv'
    if history_path.exists():
        print(f"✓ 找到训练历史: {history_path}")

    # 评估实现
    try:
        import torch
        import numpy as np
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        import pandas as pd

        print("\n加载数据...")
        X_test = np.load('./data/X_test.npy')
        y_test = np.load('./data/y_test.npy')
        print(f"  测试集: {X_test.shape}")

        print("\n加载模型...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        try:
            checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(best_model_path, map_location=device)

        print(f"✓ 检查点信息:")
        if 'epoch' in checkpoint:
            print(f"  训练轮数: {checkpoint['epoch'] + 1}")
        if 'rmse' in checkpoint:
            print(f"  验证RMSE: {checkpoint['rmse']:.4f}")

        # 读取训练历史
        if history_path.exists():
            history = pd.read_csv(history_path)
            print(f"\n训练历史:")
            print(f"  最佳验证RMSE: {history['val_rmse'].min():.4f}")
            print(f"  最佳验证MAE: {history['val_mae'].min():.4f}")
            print(f"  最终训练损失: {history['train_loss'].iloc[-1]:.4f}")
            print(f"  最终验证损失: {history['val_loss'].iloc[-1]:.4f}")

        # 生成评估报告
        evaluation_report = {
            'model_path': str(best_model_path),
            'test_samples': len(X_test),
            'best_epoch': int(checkpoint.get('epoch', -1)),
            'best_val_rmse': float(checkpoint.get('rmse', -1))
        }

        report_path = latest_dir / 'evaluation_report.json'
        with open(report_path, 'w') as f:
            json.dump(evaluation_report, f, indent=2)

        print(f"\n✓ 评估报告已保存: {report_path}")

        # 生成可视化（如果有绘图脚本）
        plot_script = 'plot_train.py'
        if Path(plot_script).exists():
            print(f"\n生成训练曲线...")
            try:
                subprocess.run(
                    ['python', plot_script, str(latest_dir)],
                    check=True,
                    capture_output=True
                )
                print(f"✓ 训练曲线已保存到: {latest_dir}/plots/")
            except:
                print("⚠️  训练曲线生成失败")

        return True

    except Exception as e:
        print(f"✗ 评估出错: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_summary(success, config):
    """打印总结"""
    print("\n" + "=" * 60)
    if success:
        print("✅ 全部完成!")
        print("=" * 60)

        # 查找输出目录
        output_dirs = list(Path('./outputs').glob('training_*'))
        if output_dirs:
            latest_dir = max(output_dirs, key=lambda x: x.stat().st_mtime)

            print(f"\n输出目录: {latest_dir}")
            print(f"\n生成的文件:")

            files_to_check = [
                ('best_model.pth', '最佳模型'),
                ('training_history.csv', '训练历史'),
                ('evaluation_report.json', '评估报告'),
                ('config.json', '训练配置')
            ]

            for filename, description in files_to_check:
                filepath = latest_dir / filename
                if filepath.exists():
                    print(f"  ✓ {filename} - {description}")
                else:
                    print(f"  ○ {filename} - {description} (未生成)")

    else:
        print("❌ 流程未完成")

    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Mamba血糖预测 - 快速启动脚本（完整版）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        示例:
          python quickstart_complete.py                     # 使用默认配置
          python quickstart_complete.py --model-size large  # 指定模型规模
          python quickstart_complete.py --skip-preprocess   # 跳过预处理
          python quickstart_complete.py --epochs 50         # 训练50轮
          python quickstart_complete.py --batch-size 512    # 指定批次大小
          python quickstart_complete.py --use-sequence      # 构建并使用序列特征
        """
    )

    parser.add_argument(
        '--model-size',
        choices=['small', 'medium', 'large', 'xlarge'],
        help='模型规模 (默认根据显存自动选择)'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='训练轮数 (默认: 100)'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        help='批次大小 (默认根据显存自动选择)'
    )

    parser.add_argument(
        '--skip-preprocess',
        action='store_true',
        help='跳过数据预处理'
    )

    parser.add_argument(
        '--use-sequence',
        action='store_true',
        help='构建并使用序列特征数据'
    )

    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='跳过模型训练'
    )

    parser.add_argument(
        '--skip-evaluation',
        action='store_true',
        help='跳过模型评估'
    )

    parser.add_argument(
        '--config',
        type=str,
        help='使用自定义配置文件'
    )

    args = parser.parse_args()

    # 标题
    print("\n" + "=" * 60)
    print("Mamba血糖预测 - 快速启动（完整版）")
    print("=" * 60)

    # 环境检查
    if not check_environment():
        print("\n✗ 环境检查失败")
        print("\n安装依赖:")
        print("  pip install -r requirements.txt")
        print("或:")
        print("  pip install torch mamba-ssm pandas numpy scikit-learn pyyaml tqdm")
        return

    # 数据检查
    if not check_data():
        print("\n✗ 数据文件检查失败")
        return

    # 生成配置
    if args.config and Path(args.config).exists():
        print(f"\n使用配置文件: {args.config}")
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = generate_config(args)

    # 执行流程
    success = True

    # 数据预处理
    if not args.skip_preprocess:
        if not run_preprocessing():
            success = False
    else:
        print("\n跳过预处理")

    # 序列特征构建
    if success and args.use_sequence:
        if not run_sequence_build():
            success = False

    # 模型训练
    if success and not args.skip_training:
        if not run_training(config, use_sequence=args.use_sequence):
            success = False
    else:
        if args.skip_training:
            print("\n跳过训练")

    # 模型评估
    if success and not args.skip_evaluation:
        run_evaluation()
    else:
        if args.skip_evaluation:
            print("\n跳过评估")

    # 总结
    print_summary(success, config)


if __name__ == '__main__':
    main()
