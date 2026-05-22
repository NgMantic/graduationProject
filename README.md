# 毕业设计项目展示版：基于 BiMamba + Cross-Attention 的血糖预测系统

> 本项目用于毕业设计/毕业论文，目标是基于多模态生理数据预测未来 1 小时血糖值（回归任务）。

## 1. 项目简介

本系统围绕连续血糖预测构建完整工程链路：
- 数据预处理与特征工程
- 序列化输入构建（可选）
- BiMamba + Cross-Attention 模型训练
- 评估与临床可解释性分析（Clarke Error Grid）

核心代码目录已整理为可提交、可复现实验的结构。

## 2. 技术路线

### 模型结构
- **Feature Embedding**：输入映射与归一化
- **Bidirectional Mamba Encoder**：双向时序建模
- **Cross-Channel Attention**：跨通道特征交互
- **Prediction Head**：回归输出未来血糖值

### 损失函数（CompleteLoss）
- MSE 主损失
- 趋势一致性损失
- 危险区域惩罚（低/高血糖）
- 方向偏差惩罚

## 3. 数据与任务

### BrisT1D 任务数据
- 原始：`data/train.csv`, `data/test.csv`, `data/activities.txt`
- 预处理：`X_train/y_train`, `X_val/y_val`, `X_test/y_test`
- 序列特征：`X_*_seq.npy`, `sequence_meta.json`

### OhioT1DM 跨数据集实验
- 原始：`data/ohiot1dm_raw/`
- 预处理：`data/ohiot1dm/`（含 aligned 特征与 meta）

## 4. 目录结构（核心）

```text
.
├─ quickstart.py
├─ preprocess_brist1d.py
├─ build_sequence_data.py
├─ train_glucose_model.py
├─ cross_dataset_ohio.py
├─ clarke_error_grid.py
├─ plot_train.py
├─ data/
└─ outputs/
```

## 5. 快速开始

```bash
python quickstart.py
```

可选序列输入：
```bash
python build_sequence_data.py --data-dir ./data
# Windows PowerShell
$env:USE_SEQUENCE="1"
python train_glucose_model.py
```

## 6. 实验输出

训练结果默认保存到：
- `outputs/training_YYYYMMDD_HHMMSS/`
  - `best_model.pth`
  - `training_history.csv`
  - `training_summary.json`

跨数据集与临床分析输出：
- `outputs/ohio_cross_validation/`
- `outputs/clarke_analysis/`

## 7. 说明

本仓库为毕业设计展示与论文支撑代码包。大体积模型、训练中间件与原始大数据文件已通过 `.gitignore` 排除，便于 GitHub 管理与论文系统提交。
