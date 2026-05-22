# -*- coding: utf-8 -*-
"""
OhioT1DM 跨数据集验证方案
===========================
完整流程：
  Step 1: 下载 OhioT1DM 数据集（从Kaggle）
  Step 2: 预处理为与BrisT1D相同的特征格式
  Step 3: 用相同的模型架构在OhioT1DM上训练
  Step 4: 评估 + Clarke Error Grid分析
  Step 5: 跨数据集迁移测试（BrisT1D模型直接在OhioT1DM上推理）

用法:
  python cross_dataset_ohio.py --step download   # 步骤1：下载数据
  python cross_dataset_ohio.py --step preprocess  # 步骤2：预处理
  python cross_dataset_ohio.py --step train       # 步骤3：训练
  python cross_dataset_ohio.py --step evaluate    # 步骤4：评估
  python cross_dataset_ohio.py --step transfer    # 步骤5：迁移测试
  python cross_dataset_ohio.py --step all         # 全部步骤
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json
import os
import sys
import argparse
import xml.etree.ElementTree as ET
import glob
import pickle
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_glucose_model import (
    MambaGlucosePredictor, GlucoseDataset, CompleteLoss, Trainer
)
from clarke_error_grid import clarke_error_grid, plot_clarke_error_grid, compute_clinical_metrics

# ============================================================
# 全局配置
# ============================================================
OHIO_RAW_DIR = Path('./data/ohiot1dm_raw')
OHIO_DATA_DIR = Path('./data/ohiot1dm')
OHIO_OUTPUT_DIR = Path('./outputs/ohio_cross_validation')
BRIST1D_MODEL_PATH = Path('./outputs/training_20260109_165220/best_model.pth')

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

# BrisT1D模型的输入维度: 72步 × 6通道 = 432
BRIST1D_INPUT_DIM = 432

TRAIN_CONFIG = {
    'batch_size': 256,
    'epochs': 15,
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'loss_alpha': 0.1,
    'loss_beta': 0.5,
    'loss_gamma': 0.05,
    'trend_mode': 'full',
}


# ============================================================
# Step 1: 下载数据
# ============================================================
def step_download():
    """从Kaggle下载OhioT1DM数据集"""
    print('=' * 60)
    print('Step 1: 下载OhioT1DM数据集')
    print('=' * 60)
    
    OHIO_RAW_DIR.mkdir(parents=True, exist_ok=True)
    
    # 检查是否已下载
    existing = list(OHIO_RAW_DIR.glob('*.xml')) + list(OHIO_RAW_DIR.glob('**/*.xml'))
    if existing:
        print(f"  已找到 {len(existing)} 个XML文件，跳过下载。")
        return True
    
    print("\n  尝试通过Kaggle API下载...")
    try:
        import subprocess
        result = subprocess.run(
            ['kaggle', 'datasets', 'download', '-d', 'ryanmouton/ohiot1dm',
             '-p', str(OHIO_RAW_DIR), '--unzip'],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode == 0:
            print(f"  ✅ 下载成功!")
            return True
        else:
            print(f"  Kaggle API 错误: {result.stderr[:200]}")
    except FileNotFoundError:
        print("  未安装Kaggle CLI。")
    except Exception as e:
        print(f"  下载失败: {e}")
    
    # 手动下载指引
    print("\n" + "=" * 60)
    print("  请手动下载OhioT1DM数据集:")
    print("  1. 访问 https://www.kaggle.com/datasets/ryanmouton/ohiot1dm")
    print("  2. 点击 'Download' 下载数据集")
    print(f"  3. 解压到: {OHIO_RAW_DIR.resolve()}")
    print("  4. 重新运行此脚本: python cross_dataset_ohio.py --step preprocess")
    print("=" * 60)
    return False


# ============================================================
# Step 2: 预处理OhioT1DM
# ============================================================
def parse_ohio_xml(xml_path):
    """
    解析OhioT1DM的XML文件，提取时序数据。
    
    OhioT1DM XML格式:
      <patient id="559">
        <glucose_level>
          <event ts="..." value="..."/>
        </glucose_level>
        <basal> ... </basal>
        <temp_basal> ... </temp_basal>
        <bolus> ... </bolus>
        <meal> ... </meal>
        <exercise> ... </exercise>
        <basis_heart_rate> ... </basis_heart_rate>
        <basis_steps> ... </basis_steps>
        ...
      </patient>
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    patient_id = root.get('id', 'unknown')
    
    # 解析各类事件
    data = {
        'glucose': [],      # CGM读数
        'basal': [],        # 基础胰岛素
        'bolus': [],        # 追加胰岛素
        'meal': [],         # 进食
        'exercise': [],     # 运动
        'heart_rate': [],   # 心率
        'steps': [],        # 步数
    }
    
    # 解析CGM血糖
    for elem in root.iter('glucose_level'):
        for event in elem.findall('event'):
            ts = event.get('ts')
            val = event.get('value')
            if ts and val:
                try:
                    data['glucose'].append({
                        'ts': pd.to_datetime(ts),
                        'value': float(val)
                    })
                except:
                    pass
    
    # 解析胰岛素 (basal)
    for elem in root.iter('basal'):
        for event in elem.findall('event'):
            ts = event.get('ts')
            val = event.get('value')
            if ts and val:
                try:
                    data['basal'].append({
                        'ts': pd.to_datetime(ts),
                        'value': float(val)
                    })
                except:
                    pass
    
    # 解析胰岛素 (bolus)
    for elem in root.iter('bolus'):
        for event in elem.findall('event'):
            ts_begin = event.get('ts_begin') or event.get('ts')
            bwz_carb = event.get('bwz_carb_input', '0')
            dose = event.get('dose', '0')
            if ts_begin:
                try:
                    data['bolus'].append({
                        'ts': pd.to_datetime(ts_begin),
                        'dose': float(dose) if dose else 0.0,
                        'carbs': float(bwz_carb) if bwz_carb else 0.0,
                    })
                except:
                    pass
    
    # 解析进食
    for elem in root.iter('meal'):
        for event in elem.findall('event'):
            ts = event.get('ts')
            carbs = event.get('carbs', '0')
            if ts:
                try:
                    data['meal'].append({
                        'ts': pd.to_datetime(ts),
                        'carbs': float(carbs) if carbs else 0.0,
                    })
                except:
                    pass
    
    # 解析心率
    for elem in root.iter('basis_heart_rate'):
        for event in elem.findall('event'):
            ts = event.get('ts')
            val = event.get('value')
            if ts and val:
                try:
                    data['heart_rate'].append({
                        'ts': pd.to_datetime(ts),
                        'value': float(val)
                    })
                except:
                    pass
    
    # 解析步数
    for elem in root.iter('basis_steps'):
        for event in elem.findall('event'):
            ts = event.get('ts')
            val = event.get('value')
            if ts and val:
                try:
                    data['steps'].append({
                        'ts': pd.to_datetime(ts),
                        'value': float(val)
                    })
                except:
                    pass
    
    return patient_id, data


def build_ohio_features(patient_id, data, window_hours=6, pred_horizon_min=60, step_min=5):
    """
    将OhioT1DM的事件数据构建为与BrisT1D相似的特征矩阵。
    
    使用滑动窗口，每个样本包含过去window_hours小时的时序特征，
    预测pred_horizon_min分钟后的血糖值。
    
    特征通道（每个时间步6维，与BrisT1D对齐）：
      bg, insulin, carbs, hr, steps, cals（cals用0填充）
    """
    # 构建5分钟间隔的规则时间网格
    glucose_df = pd.DataFrame(data['glucose'])
    if glucose_df.empty:
        return None, None
    
    glucose_df = glucose_df.sort_values('ts').drop_duplicates('ts')
    
    # 确定时间范围
    t_start = glucose_df['ts'].min()
    t_end = glucose_df['ts'].max()
    
    # 创建规则网格
    time_index = pd.date_range(start=t_start, end=t_end, freq=f'{step_min}min')
    df = pd.DataFrame(index=time_index)
    
    # 重采样血糖到5分钟网格
    glucose_df = glucose_df.set_index('ts')
    df['bg'] = glucose_df['value'].reindex(df.index, method='nearest', tolerance=pd.Timedelta(minutes=3))
    
    # 重采样胰岛素（basal + bolus合并）
    df['insulin'] = 0.0
    for rec in data['basal']:
        idx = df.index.get_indexer([rec['ts']], method='nearest')[0]
        if 0 <= idx < len(df):
            df.iloc[idx, df.columns.get_loc('insulin')] += rec['value']
    for rec in data['bolus']:
        idx = df.index.get_indexer([rec['ts']], method='nearest')[0]
        if 0 <= idx < len(df):
            df.iloc[idx, df.columns.get_loc('insulin')] += rec['dose']
    
    # 重采样碳水化合物
    df['carbs'] = 0.0
    for rec in data['meal']:
        idx = df.index.get_indexer([rec['ts']], method='nearest')[0]
        if 0 <= idx < len(df):
            df.iloc[idx, df.columns.get_loc('carbs')] += rec['carbs']
    for rec in data['bolus']:
        if rec['carbs'] > 0:
            idx = df.index.get_indexer([rec['ts']], method='nearest')[0]
            if 0 <= idx < len(df):
                df.iloc[idx, df.columns.get_loc('carbs')] += rec['carbs']
    
    # 重采样心率
    df['hr'] = 0.0
    if data['heart_rate']:
        hr_df = pd.DataFrame(data['heart_rate']).set_index('ts').sort_index()
        df['hr'] = hr_df['value'].reindex(df.index, method='nearest',
                                           tolerance=pd.Timedelta(minutes=10)).fillna(0)
    
    # 重采样步数
    df['steps'] = 0.0
    if data['steps']:
        steps_df = pd.DataFrame(data['steps']).set_index('ts').sort_index()
        df['steps'] = steps_df['value'].reindex(df.index, method='nearest',
                                                  tolerance=pd.Timedelta(minutes=10)).fillna(0)
    
    # cals 通道（BrisT1D有但Ohio没有，用0填充）
    df['cals'] = 0.0
    
    # 填充缺失值
    df['bg'] = df['bg'].interpolate(method='linear', limit=6).ffill().bfill()
    
    # OhioT1DM血糖单位是mg/dL，转换为mmol/L
    df['bg'] = df['bg'] / 18.0182
    
    # 构建滑动窗口样本
    window_steps = window_hours * 60 // step_min  # 72 steps
    pred_steps = pred_horizon_min // step_min       # 12 steps
    
    feature_cols = ['bg', 'insulin', 'carbs', 'hr', 'steps', 'cals']
    
    X_list = []
    y_list = []
    
    valid_mask = df['bg'].notna()
    
    for i in range(window_steps, len(df) - pred_steps):
        # 检查窗口内血糖数据完整性
        window = df.iloc[i - window_steps:i]
        target_idx = i + pred_steps
        
        if target_idx >= len(df):
            break
        
        bg_valid = window['bg'].notna().sum()
        if bg_valid < window_steps * 0.8:  # 要求80%以上有效
            continue
        
        target_bg = df.iloc[target_idx]['bg']
        if pd.isna(target_bg) or target_bg <= 0:
            continue
        
        # 展平为1D特征向量（与BrisT1D的flat模式一致）
        features = window[feature_cols].values.flatten()  # (72*6,) = (432,)
        
        X_list.append(features)
        y_list.append(target_bg)
    
    if not X_list:
        return None, None
    
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    
    return X, y


def step_preprocess():
    """预处理OhioT1DM数据"""
    print('=' * 60)
    print('Step 2: 预处理OhioT1DM数据')
    print('=' * 60)
    
    # 查找XML文件
    xml_files = list(OHIO_RAW_DIR.rglob('*.xml'))
    if not xml_files:
        print(f"  错误: 在 {OHIO_RAW_DIR} 中未找到XML文件!")
        print(f"  请先运行: python cross_dataset_ohio.py --step download")
        return False
    
    print(f"  找到 {len(xml_files)} 个XML文件")
    
    # 按训练/测试分组（OhioT1DM通常有train和test子目录）
    train_xmls = [f for f in xml_files if 'train' in str(f).lower()]
    test_xmls = [f for f in xml_files if 'test' in str(f).lower()]
    
    if not train_xmls and not test_xmls:
        # 如果没有明确分组，按患者ID拆分
        train_xmls = xml_files[:len(xml_files)*3//4]
        test_xmls = xml_files[len(xml_files)*3//4:]
    
    print(f"  训练XML: {len(train_xmls)}, 测试XML: {len(test_xmls)}")
    
    # 解析和构建特征
    all_X_train, all_y_train = [], []
    all_X_test, all_y_test = [], []
    
    for xml_path in train_xmls:
        print(f"\n  处理 {xml_path.name}...")
        patient_id, data = parse_ohio_xml(xml_path)
        print(f"    患者 {patient_id}: {len(data['glucose'])} 血糖记录")
        
        X, y = build_ohio_features(patient_id, data)
        if X is not None:
            all_X_train.append(X)
            all_y_train.append(y)
            print(f"    生成 {len(y)} 个训练样本, 特征维度: {X.shape[1]}")
    
    for xml_path in test_xmls:
        print(f"\n  处理 {xml_path.name}...")
        patient_id, data = parse_ohio_xml(xml_path)
        print(f"    患者 {patient_id}: {len(data['glucose'])} 血糖记录")
        
        X, y = build_ohio_features(patient_id, data)
        if X is not None:
            all_X_test.append(X)
            all_y_test.append(y)
            print(f"    生成 {len(y)} 个测试样本, 特征维度: {X.shape[1]}")
    
    if not all_X_train:
        print("\n  错误: 未能生成任何训练样本!")
        return False
    
    X_train = np.concatenate(all_X_train)
    y_train = np.concatenate(all_y_train)
    
    if all_X_test:
        X_test = np.concatenate(all_X_test)
        y_test = np.concatenate(all_y_test)
    else:
        # 从训练集中拆分
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42
        )
    
    # 拆分训练/验证
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42
    )
    
    # 标准化（按患者/全局RobustScaler）
    from sklearn.preprocessing import RobustScaler
    n_features = X_train.shape[1]
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # 处理NaN/Inf
    for arr in [X_train_scaled, X_val_scaled, X_test_scaled]:
        arr[np.isnan(arr)] = 0
        arr[np.isinf(arr)] = 0
    
    # 特征维度可能与BrisT1D不同(432)，需要对齐
    brist1d_dim = BRIST1D_INPUT_DIM
    ohio_dim = X_train_scaled.shape[1]
    
    print(f"\n  OhioT1DM特征维度: {ohio_dim}")
    print(f"  BrisT1D特征维度: {brist1d_dim}")
    
    if ohio_dim < brist1d_dim:
        # 零填充到相同维度（用于迁移测试）
        pad = brist1d_dim - ohio_dim
        X_train_padded = np.pad(X_train_scaled, ((0,0),(0,pad)), constant_values=0)
        X_val_padded = np.pad(X_val_scaled, ((0,0),(0,pad)), constant_values=0)
        X_test_padded = np.pad(X_test_scaled, ((0,0),(0,pad)), constant_values=0)
        print(f"  已零填充到 {brist1d_dim} 维（用于迁移测试）")
    else:
        X_train_padded = X_train_scaled[:, :brist1d_dim]
        X_val_padded = X_val_scaled[:, :brist1d_dim]
        X_test_padded = X_test_scaled[:, :brist1d_dim]
    
    # 保存
    OHIO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # 原始维度（用于Ohio原生训练）
    np.save(OHIO_DATA_DIR / 'X_train.npy', X_train_scaled.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'X_val.npy', X_val_scaled.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'X_test.npy', X_test_scaled.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'y_train.npy', y_train.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'y_val.npy', y_val.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'y_test.npy', y_test.astype(np.float32))
    
    # 对齐维度（用于BrisT1D模型迁移测试）
    np.save(OHIO_DATA_DIR / 'X_train_aligned.npy', X_train_padded.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'X_val_aligned.npy', X_val_padded.astype(np.float32))
    np.save(OHIO_DATA_DIR / 'X_test_aligned.npy', X_test_padded.astype(np.float32))
    
    # 保存元信息
    meta = {
        'n_train': len(y_train),
        'n_val': len(y_val),
        'n_test': len(y_test),
        'ohio_dim': int(ohio_dim),
        'aligned_dim': int(brist1d_dim),
        'y_train_range': [float(y_train.min()), float(y_train.max())],
        'y_test_range': [float(y_test.min()), float(y_test.max())],
    }
    with open(OHIO_DATA_DIR / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    
    with open(OHIO_DATA_DIR / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n  ✅ 预处理完成!")
    print(f"  训练: {X_train_scaled.shape}")
    print(f"  验证: {X_val_scaled.shape}")
    print(f"  测试: {X_test_scaled.shape}")
    print(f"  y范围: [{y_test.min():.2f}, {y_test.max():.2f}] mmol/L")
    print(f"  保存到: {OHIO_DATA_DIR}")
    return True


# ============================================================
# Step 3: 在OhioT1DM上训练
# ============================================================
def step_train():
    """用相同架构在OhioT1DM上训练"""
    print('=' * 60)
    print('Step 3: 在OhioT1DM上训练模型')
    print('=' * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  设备: {device}")
    
    # 加载数据
    X_train = np.load(OHIO_DATA_DIR / 'X_train.npy')
    y_train = np.load(OHIO_DATA_DIR / 'y_train.npy')
    X_val = np.load(OHIO_DATA_DIR / 'X_val.npy')
    y_val = np.load(OHIO_DATA_DIR / 'y_val.npy')
    X_test = np.load(OHIO_DATA_DIR / 'X_test.npy')
    y_test = np.load(OHIO_DATA_DIR / 'y_test.npy')
    
    print(f"  训练: {X_train.shape}, 验证: {X_val.shape}, 测试: {X_test.shape}")
    
    input_dim = X_train.shape[1]
    
    train_ds = GlucoseDataset(X_train, y_train)
    val_ds = GlucoseDataset(X_val, y_val)
    test_ds = GlucoseDataset(X_test, y_test)
    
    train_loader = DataLoader(train_ds, batch_size=TRAIN_CONFIG['batch_size'],
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=TRAIN_CONFIG['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=TRAIN_CONFIG['batch_size'])
    
    # 创建模型
    model = MambaGlucosePredictor(
        input_dim=input_dim,
        **MODEL_CONFIG
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数: {n_params:,}")
    
    criterion = CompleteLoss(
        alpha=TRAIN_CONFIG['loss_alpha'],
        beta=TRAIN_CONFIG['loss_beta'],
        gamma=TRAIN_CONFIG['loss_gamma'],
        trend_mode=TRAIN_CONFIG['trend_mode']
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAIN_CONFIG['epochs']
    )
    
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = OHIO_OUTPUT_DIR / f'ohio_train_{ts}'
    
    trainer = Trainer(
        model, train_loader, val_loader, test_loader,
        criterion, optimizer, scheduler, device,
        str(output_dir), current_bg_idx=train_ds.current_bg_idx
    )
    
    # 保存配置
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.json', 'w') as f:
        json.dump({**MODEL_CONFIG, **TRAIN_CONFIG, 'input_dim': input_dim,
                   'dataset': 'OhioT1DM'}, f, indent=2)
    
    trainer.train(TRAIN_CONFIG['epochs'])
    
    print(f"\n  ✅ OhioT1DM训练完成!")
    print(f"  最佳RMSE: {trainer.best_rmse:.4f}")
    print(f"  输出目录: {output_dir}")
    return str(output_dir)


# ============================================================
# Step 4: 评估 + Clarke Error Grid
# ============================================================
def step_evaluate():
    """评估OhioT1DM训练结果"""
    print('=' * 60)
    print('Step 4: OhioT1DM评估 + Clarke Error Grid')
    print('=' * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 找最新的Ohio训练输出
    ohio_runs = sorted(OHIO_OUTPUT_DIR.glob('ohio_train_*'))
    if not ohio_runs:
        print("  错误: 未找到OhioT1DM训练输出!")
        return False
    
    latest_run = ohio_runs[-1]
    model_path = latest_run / 'best_model.pth'
    print(f"  使用模型: {model_path}")
    
    # 加载数据
    X_test = np.load(OHIO_DATA_DIR / 'X_test.npy')
    y_test = np.load(OHIO_DATA_DIR / 'y_test.npy')
    
    # 加载模型
    input_dim = X_test.shape[1]
    model = MambaGlucosePredictor(input_dim=input_dim, **MODEL_CONFIG).to(device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    # 推理
    X_tensor = torch.FloatTensor(X_test).to(device)
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_tensor), 256):
            preds = model(X_tensor[i:i+256])
            all_preds.append(preds.cpu().numpy())
    predictions = np.concatenate(all_preds)
    
    rmse = np.sqrt(np.mean((predictions - y_test) ** 2))
    mae = np.mean(np.abs(predictions - y_test))
    print(f"\n  OhioT1DM 测试 RMSE: {rmse:.4f} mmol/L")
    print(f"  OhioT1DM 测试 MAE:  {mae:.4f} mmol/L")
    
    # Clarke Error Grid
    zones, zone_counts = clarke_error_grid(y_test, predictions)
    n = len(zones)
    ab_pct = (zone_counts['A'] + zone_counts['B']) / n * 100
    
    print(f"\n  Clarke Error Grid:")
    for z in ['A', 'B', 'C', 'D', 'E']:
        print(f"    Zone {z}: {zone_counts[z]} ({zone_counts[z]/n*100:.1f}%)")
    print(f"    A+B: {ab_pct:.1f}%")
    
    # 绘图
    eval_dir = latest_run / 'evaluation'
    eval_dir.mkdir(exist_ok=True)
    
    plot_clarke_error_grid(y_test, predictions, zones, zone_counts,
                           eval_dir / 'clarke_grid_ohio.png')
    
    metrics = compute_clinical_metrics(y_test, predictions)
    
    result = {
        'dataset': 'OhioT1DM',
        'model': 'BiMamba-CrossAttention (same architecture)',
        'test_rmse': float(rmse),
        'test_mae': float(mae),
        'clarke_zones': {z: {'count': zone_counts[z], 'percent': zone_counts[z]/n*100}
                        for z in ['A', 'B', 'C', 'D', 'E']},
        'ab_percent': float(ab_pct),
        'clinical_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                            for k, v in metrics.items()},
    }
    with open(eval_dir / 'ohio_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n  ✅ 评估完成! 结果保存到: {eval_dir}")
    return True


# ============================================================
# Step 5: 跨数据集迁移测试
# ============================================================
def step_transfer():
    """用BrisT1D训练的模型直接在OhioT1DM上测试"""
    print('=' * 60)
    print('Step 5: 跨数据集迁移测试')
    print('  BrisT1D模型 → OhioT1DM数据')
    print('=' * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载对齐维度的OhioT1DM数据
    aligned_path = OHIO_DATA_DIR / 'X_test_aligned.npy'
    if not aligned_path.exists():
        print("  错误: 未找到对齐维度的数据! 请先运行 --step preprocess")
        return False
    
    X_test = np.load(aligned_path)
    y_test = np.load(OHIO_DATA_DIR / 'y_test.npy')
    
    print(f"  测试数据: {X_test.shape}")
    
    # 加载BrisT1D最佳模型
    model = MambaGlucosePredictor(input_dim=BRIST1D_INPUT_DIM, **MODEL_CONFIG).to(device)
    ckpt = torch.load(BRIST1D_MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"  BrisT1D模型加载成功 (训练RMSE: {ckpt.get('rmse', 'N/A')})")
    
    # 推理
    X_tensor = torch.FloatTensor(X_test).to(device)
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_tensor), 256):
            preds = model(X_tensor[i:i+256])
            all_preds.append(preds.cpu().numpy())
    predictions = np.concatenate(all_preds)
    
    rmse = np.sqrt(np.mean((predictions - y_test) ** 2))
    mae = np.mean(np.abs(predictions - y_test))
    
    print(f"\n  迁移测试 RMSE: {rmse:.4f} mmol/L")
    print(f"  迁移测试 MAE:  {mae:.4f} mmol/L")
    
    # Clarke Error Grid
    zones, zone_counts = clarke_error_grid(y_test, predictions)
    n = len(zones)
    ab_pct = (zone_counts['A'] + zone_counts['B']) / n * 100
    
    print(f"\n  Clarke Error Grid (迁移):")
    for z in ['A', 'B', 'C', 'D', 'E']:
        print(f"    Zone {z}: {zone_counts[z]} ({zone_counts[z]/n*100:.1f}%)")
    print(f"    A+B: {ab_pct:.1f}%")
    
    # 保存结果
    transfer_dir = OHIO_OUTPUT_DIR / 'transfer_test'
    transfer_dir.mkdir(parents=True, exist_ok=True)
    
    plot_clarke_error_grid(y_test, predictions, zones, zone_counts,
                           transfer_dir / 'clarke_grid_transfer.png')
    
    metrics = compute_clinical_metrics(y_test, predictions)
    
    result = {
        'experiment': 'Cross-dataset Transfer (BrisT1D → OhioT1DM)',
        'source_model': str(BRIST1D_MODEL_PATH),
        'test_rmse': float(rmse),
        'test_mae': float(mae),
        'clarke_zones': {z: {'count': zone_counts[z], 'percent': zone_counts[z]/n*100}
                        for z in ['A', 'B', 'C', 'D', 'E']},
        'ab_percent': float(ab_pct),
        'clinical_metrics': {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                            for k, v in metrics.items()},
    }
    with open(transfer_dir / 'transfer_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    # 生成对比报告
    print(f"\n  ── 跨数据集对比 ──")
    print(f"  {'指标':20s} {'BrisT1D':>12s} {'OhioT1DM(迁移)':>14s}")
    print(f"  {'-'*48}")
    print(f"  {'RMSE (mmol/L)':20s} {'1.0594':>12s} {rmse:>14.4f}")
    print(f"  {'MAE (mmol/L)':20s} {'—':>12s} {mae:>14.4f}")
    print(f"  {'Clarke A+B (%)':20s} {'—':>12s} {ab_pct:>14.1f}")
    
    print(f"\n  ✅ 迁移测试完成! 结果保存到: {transfer_dir}")
    return True


# ============================================================
# 综合对比报告
# ============================================================
def generate_comparison_report():
    """生成BrisT1D vs OhioT1DM对比报告"""
    print('\n' + '=' * 60)
    print('跨数据集验证综合报告')
    print('=' * 60)
    
    report = {}
    
    # 加载BrisT1D Clarke结果
    brist1d_clarke = Path('./outputs/clarke_analysis/clarke_results.json')
    if brist1d_clarke.exists():
        with open(brist1d_clarke) as f:
            report['brist1d'] = json.load(f)
    
    # 加载Ohio原生训练结果
    ohio_runs = sorted(OHIO_OUTPUT_DIR.glob('ohio_train_*/evaluation/ohio_results.json'))
    if ohio_runs:
        with open(ohio_runs[-1]) as f:
            report['ohio_native'] = json.load(f)
    
    # 加载迁移测试结果
    transfer_path = OHIO_OUTPUT_DIR / 'transfer_test/transfer_results.json'
    if transfer_path.exists():
        with open(transfer_path) as f:
            report['ohio_transfer'] = json.load(f)
    
    if not report:
        print("  暂无结果数据。请先运行各步骤。")
        return
    
    # 打印对比表
    headers = ['指标']
    rows = {}
    
    for key, label in [('brist1d', 'BrisT1D'), ('ohio_native', 'OhioT1DM(原生)'),
                        ('ohio_transfer', 'OhioT1DM(迁移)')]:
        if key in report:
            headers.append(label)
            r = report[key]
            rows.setdefault('RMSE', []).append(f"{r['test_rmse']:.4f}")
            rows.setdefault('MAE', []).append(f"{r['test_mae']:.4f}")
            rows.setdefault('Clarke A+B%', []).append(f"{r['ab_percent']:.1f}")
            rows.setdefault('Zone A%', []).append(
                f"{r['clarke_zones']['A']['percent']:.1f}")
    
    # 输出
    col_w = 16
    print(f"\n  {'':16s}", end='')
    for h in headers[1:]:
        print(f"{h:>{col_w}s}", end='')
    print()
    print(f"  {'-'*(16 + col_w*len(headers[1:]))}")
    
    for metric, vals in rows.items():
        print(f"  {metric:16s}", end='')
        for v in vals:
            print(f"{v:>{col_w}s}", end='')
        print()
    
    # 保存报告
    report_path = OHIO_OUTPUT_DIR / 'comparison_report.json'
    OHIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n  报告已保存: {report_path}")


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='OhioT1DM跨数据集验证')
    parser.add_argument('--step', type=str, default='all',
                       choices=['download', 'preprocess', 'train', 'evaluate',
                                'transfer', 'report', 'all'],
                       help='执行步骤')
    args = parser.parse_args()
    
    steps = {
        'download': step_download,
        'preprocess': step_preprocess,
        'train': step_train,
        'evaluate': step_evaluate,
        'transfer': step_transfer,
        'report': generate_comparison_report,
    }
    
    if args.step == 'all':
        for step_name in ['download', 'preprocess', 'train', 'evaluate', 'transfer', 'report']:
            print(f"\n{'#' * 60}")
            print(f"# {step_name.upper()}")
            print(f"{'#' * 60}")
            result = steps[step_name]()
            if result is False:
                print(f"\n⚠️ Step {step_name} 失败，后续步骤中止。")
                break
    else:
        steps[args.step]()


if __name__ == '__main__':
    main()
