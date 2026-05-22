# 血糖预测项目（Mamba + 注意力）

本项目基于多模态生理特征与历史血糖序列，构建回归模型预测未来 1 小时血糖值。整体流程包括：数据预处理与特征工程、可选序列化特征构建、Mamba + 注意力模型训练、评估与可视化。

## 架构概览

核心模型位于 `train_glucose_model.py`，结构如下：

1. **FeatureEmbedding**
   - 将输入特征映射到 `d_model` 维度，并进行归一化与非线性变换。
2. **PositionalEncoding**
   - 为序列维度提供可扩展的位置编码（可在序列化特征时启用）。
3. **BidirectionalMambaEncoder**
   - 双向 Mamba Block 编码器，捕捉序列上下文的双向依赖。
4. **CrossChannelAttention（可选）**
   - 跨通道自注意力，学习不同生理特征之间的交互关系。
5. **GlucosePredictionHead**
   - 多层感知机回归头，输出未来血糖的连续值。

损失函数使用 `CompleteLoss`，包含：
- MSE 主损失
- 趋势一致性损失
- 危险区域惩罚（低/高血糖区间）
- 方向惩罚（抑制大幅方向性误差）

## 数据集与特征

项目使用 BrisT1D 类似格式的连续血糖监测数据，核心数据文件位于 `./data`：

- `train.csv`：训练数据
- `test.csv`：测试数据（可选）
- `activities.txt`：活动类型列表

预处理脚本 `preprocess_brist1d.py` 会生成：

- `X_train.npy / y_train.npy`
- `X_val.npy / y_val.npy`
- `X_test.npy / y_test.npy`
- `preprocessor_state.pkl`（保存特征名与归一化状态）

可选序列化特征（按时间步展开）由 `build_sequence_data.py` 生成：

- `X_train_seq.npy / X_val_seq.npy / X_test_seq.npy`
- `sequence_meta.json`（序列长度、步长、时间顺序等元数据）

## 方案与训练流程

### 1) 数据预处理

执行 `preprocess_brist1d.py` 完成：
- 缺失值处理
- 活动类别编码
- 血糖/胰岛素/碳水/心率/步数等衍生统计特征
- 特征裁剪与归一化
- 训练/验证/测试集划分

### 2) 可选序列化特征

如果希望使用“时间序列展开”输入，可运行：

```
python build_sequence_data.py --data-dir ./data
```

训练时设置环境变量 `USE_SEQUENCE=1`，模型会按序列维度重塑输入。

### 3) 模型训练与评估

训练脚本：`train_glucose_model.py`  
训练完成后输出在 `./outputs/training_YYYYMMDD_HHMMSS/`：

- `best_model.pth`：验证集 RMSE 最优模型
- `training_history.csv`：训练日志
- `training_summary.json`：关键指标摘要

### 4) 训练曲线可视化

```
python plot_train.py outputs/training_YYYYMMDD_HHMMSS
```

输出图表在 `./plots/` 或训练目录下的 `plots/`。

## 快速开始

推荐使用一键脚本：

```
python quickstart.py
```

该脚本会完成环境检查、数据预处理、训练与评估（可通过参数跳过某些步骤）。

## 目录结构

```
.
├─ data/                       # 原始数据与预处理后的 numpy 数据
├─ outputs/                    # 训练输出（模型、日志、报告）
├─ plots/                      # 可视化结果
├─ preprocess_brist1d.py       # 预处理与特征工程
├─ build_sequence_data.py      # 序列化特征构建
├─ train_glucose_model.py      # 训练主脚本（模型+损失+Trainer）
├─ quickstart.py               # 一键训练入口
└─ plot_train.py               # 训练曲线可视化
```

## 备注

本项目当前为**回归预测任务**（未来 1 小时血糖数值），非分类任务。若需扩展为风险分层分类，需要额外定义分类标签与评估指标。

## 实现思路

一开始是Mamba-Attention融合、最后做三级风险分层分类。但是训练的时候发现特征维度对不上，标签也缺少分层语义，强行跑通后产生了欠拟合，然后调整了下架构，把问题改成预测未来1小时血糖值（后续做个划分一样可以成为二分类）。仍保留 Mamba + 注意力作为核心思路，但在数据层与任务层做了调整。“历史血糖与相关生理信号的时间序列特征”这个是mamba的硬性需求，在一开始文档那边的静态数据就不太合适，损失函数也从分类损失换成了回归框架下更贴合趋势与风险区间的组合损失。

技术方向还是那个方向——Mamba-Attention融合，但是技术细节调整了下，然后训练效果还不错，曲线你那边那台电脑跑出来也能看出来效果很好，数据在测试集上拟合的也没问题。

推理那块的内容就很灵活而且简单了，根据你自己需要的工程问题调用和处理模型就行

环境是conda activate mamba 在 WSL下运行，对应文件夹找个空位置，按住shift鼠标右键有个选项是打开wsl，然后激活环境就可以运行python代码了 也可以用pycharm的ssh环境来做配置（有点麻烦 但是后面很好用）总之最后调整代码、重新训练都走的这个流程。
