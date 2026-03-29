
## 1. 项目目的

本项目实现了一个基于 **CIFAR-10 / CIFAR-100** 数据集的图像分类完整流水线，涵盖以下环节：

1. **数据下载与准备** — 自动下载 CIFAR 数据集并按类别存储为 PNG 图像，同时划分训练集、验证集和测试集。
2. **数据增强** — 使用 Albumentations 库对训练图像进行多种随机变换（旋转、翻转、颜色抖动、模糊等），扩充训练数据以提升模型泛化能力。
3. **模型构建** — 采用针对小尺寸图像（32×32）优化的 **ResNet-50** 架构。
4. **模型训练** — 使用 SGD（Nesterov 动量）、Warmup + Cosine Annealing 学习率调度、CutMix 数据增强、Label Smoothing 等技术进行训练，并支持早停（Early Stopping）。
5. **模型评估** — 在测试集上计算分类准确率，生成分类报告（precision / recall / F1），并可绘制混淆矩阵、ROC 曲线、PR 曲线等可视化图表。

---

## 2. 项目文件架构

```
3036514095/
├── main.py                          # 主入口：串联整个流水线
├── scripts/
│   ├── data_download.py             # 数据下载与存储
│   ├── data_augmentation.py         # 数据增强
│   ├── model_architectures.py       # 模型定义（ResNet-50）
│   ├── train_utils.py               # 训练/验证工具函数
│   └── evaluation_metrics.py        # 评估指标与可视化
├── data/                            # （运行后自动生成）数据目录
│   ├── raw/                         #   原始数据（train/val/test 按类别文件夹组织）
│   └── augmented/                   #   增强后的训练数据
├── results/                         # （运行后自动生成）输出目录
│   ├── models/                      #   模型权重（best_model.pth, final_model.pth）
│   └── results/                     #   评估结果
└── README.md                        # 本文件
```

### 各文件功能说明

| 文件 | 功能 |
|---|---|
| **`main.py`** | 项目主入口。解析命令行参数，依次调用数据收集、数据增强、模型构建、训练和评估五个阶段，并设置随机种子保证可复现性。 |
| **`scripts/data_download.py`** | 封装了 `CIFAR10Downloader` 和 `CIFAR100Downloader` 两个类，负责通过 torchvision 下载 CIFAR-10/100 数据集，并将图像按类别保存为 PNG 文件到 `train/`、`val/`、`test/` 目录（默认 80%/20% 训练/验证划分）。 |
| **`scripts/data_augmentation.py`** | 基于 Albumentations 库实现 `ImageAugmenter` 类。对每张原始训练图像生成多个增强版本（旋转、翻转、平移缩放、颜色抖动、高斯/运动模糊等），同时保留原始图像。 |
| **`scripts/model_architectures.py`** | 定义 `ResNet50` 模型类。基于 torchvision 的 ResNet-50，针对 CIFAR 小尺寸图像做了关键修改：将首层卷积核从 7×7 改为 3×3、移除 MaxPool 层以保留空间分辨率、在全连接层前添加 Dropout（0.1）正则化。 |
| **`scripts/train_utils.py`** | 提供训练和验证的核心工具：数据加载（`load_data`）、损失函数和优化器定义（`define_loss_and_optimizer`）、单轮训练（`train_epoch`，支持 CutMix）、单轮验证（`validate_epoch`）、模型检查点保存/加载，以及 Warmup + CosineAnnealing + Constant 三阶段学习率调度。 |
| **`scripts/evaluation_metrics.py`** | 提供模型评估函数（`evaluate_model`）和丰富的可视化工具：Top-K 准确率计算、混淆矩阵、ROC 曲线、Precision-Recall 曲线、校准曲线，以及正确/错误预测样本可视化。 |

---

## 3. 环境配置

### 3.1 Python 版本

- Python >= 3.8

### 3.2 依赖安装

```bash
pip install torch torchvision numpy scikit-learn matplotlib seaborn tqdm albumentations pillow
```

> 如需 GPU 加速训练，请根据 CUDA 版本安装对应的 PyTorch，参考 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)。

### 3.3 主要依赖列表

| 依赖包 | 用途 |
|---|---|
| `torch` / `torchvision` | 深度学习框架、模型架构、数据集下载 |
| `albumentations` | 高性能图像增强 |
| `numpy` | 数值计算 |
| `scikit-learn` | 分类报告、ROC/PR 曲线计算 |
| `matplotlib` / `seaborn` | 可视化绘图 |
| `tqdm` | 训练进度条 |
| `Pillow` | 图像读写 |

---

## 4. 训练

### 4.1 一键运行（默认 CIFAR-100）

```bash
python main.py
```

此命令将按顺序执行：数据下载 → 数据增强 → 模型构建 → 训练 → 评估。

### 4.2 自定义参数

```bash
python main.py \
    --dataset cifar100 \
    --batch_size 128 \
    --num_epochs 120 \
    --lr 0.05 \
    --weight_decay 1e-3 \
    --aug_count 3 \
    --early_stopping_patience 20 \
    --seed 42 \
    --device cuda
```

### 4.3 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--dataset` | `cifar100` | 数据集选择：`cifar10` 或 `cifar100` |
| `--data_dir` | `data` | 数据存放根目录 |
| `--output_dir` | `results` | 结果输出目录 |
| `--aug_count` | `3` | 每张图像生成的增强副本数量 |
| `--batch_size` | `128` | 批次大小 |
| `--num_epochs` | `120` | 最大训练轮数 |
| `--lr` | `0.05` | 初始学习率 |
| `--weight_decay` | `1e-3` | L2 正则化系数 |
| `--save_freq` | `1` | 每 N 轮保存一次检查点 |
| `--early_stopping_patience` | `20` | 早停耐心值（验证损失连续多少轮不改善则停止） |
| `--device` | `cuda`（若可用） | 训练设备 |
| `--num_workers` | `4` | 数据加载线程数 |
| `--seed` | `42` | 随机种子 |

### 4.4 训练策略

- **优化器**：SGD（momentum=0.9, Nesterov=True）
- **学习率调度**：Warmup（5 epochs, 线性从 0.2×lr 到 lr）→ Cosine Annealing（衰减至 0.0001）→ 常量阶段
- **损失函数**：CrossEntropyLoss（Label Smoothing=0.05）
- **正则化**：CutMix（alpha=1.0）、Dropout（0.1）、Weight Decay（1e-3）
- **早停**：基于验证集损失，耐心值为 20 轮

---

## 5. 训练结果

训练完成后，以下文件将自动生成：

| 输出文件 | 说明 |
|---|---|
| `results/models/best_model.pth` | 验证集损失最低的最佳模型检查点（含模型权重、优化器状态、调度器状态） |
| `results/models/final_model.pth` | 训练结束后的最终模型权重（`state_dict`） |
| `training_metrics.txt` | 测试集上的分类报告（每个类别的 precision、recall、F1-score） |
| `cifar_pipeline.log` | 完整的训练日志 |

最后实际训练完成的acc为89%.

### 评估指标

模型在测试集上使用 `sklearn.metrics.classification_report` 生成每个类别的：

- **Precision**（精确率）
- **Recall**（召回率）
- **F1-Score**
- **Support**（样本数）

此外，`evaluation_metrics.py` 还支持生成以下可视化（可在代码中按需调用）：

- 混淆矩阵（Confusion Matrix）
- ROC 曲线（Receiver Operating Characteristic）
- Precision-Recall 曲线
- 校准曲线（Calibration Curve）
- Top-K 准确率
- 正确/错误预测样本可视化
