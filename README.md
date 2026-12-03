# 实验三：CIFAR-10 图像分类

## 1. 项目简介

本项目使用 PyTorch 实现三层 CNN，在 CIFAR-10 上完成训练、验证和独立测试。针对基础模型的过拟合，进一步比较数据增强、Dropout、权重衰减和学习率调度，并用 Grad-CAM 分析基础模型与改进模型的预测差异。

## 2. 项目结构

```text
./
├── data.py                    # 数据加载、划分、增强与样本检查
├── model.py                   # 三层 CNN 和前向检查
├── train.py                   # 基础模型及对照实验的训练和验证
├── evaluate.py                # 独立测试、混淆矩阵和误分类样本
├── plot_result.py             # 基础训练曲线
├── compare_augmentation.py    # A0-A4 数据增强结果汇总
├── compare_regularization.py  # B0-B4 优化对照结果汇总
├── grad_cam.py                # 配对预测统计和 Grad-CAM
├── .gitignore
├── requirements.txt
└── README.md
```

按下节准备 CIFAR-10 后，即可运行代码。`outputs/` 和 `figures/` 会由脚本自动生成，分别保存训练和评估产物及数据样本图，当前项目结构只有可运行代码，没有这些结果文件。

## 3. 运行环境与数据

本机电脑上实验使用 Python 3.12、PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu，在 Windows CPU 环境运行。`requirements.txt` 列出全部依赖。若要使用 CPU 构建，先从 PyTorch 的 CPU 软件源安装 `torch` 和 `torchvision`，再用依赖清单补齐其余软件包。

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch, torchvision, numpy, matplotlib; print(torch.__version__, torchvision.__version__)"
```

从 [CIFAR-10 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html) 下载 **Python 版**并解压。将 `cifar-10-batches-py/` 放到项目根目录的 `data/` 下，确保其中包含 `data_batch_1` 至 `data_batch_5`、`test_batch` 和 `batches.meta`。加载器只读取本地文件。

原始训练集按固定种子 42 划分为 40,000 张训练图和 10,000 张验证图，另保留 10,000 张独立测试图。图像经 `ToTensor()` 转为张量，再按三个通道均值和标准差均为 0.5 归一化。随机增强在转张量前执行，仅用于训练集。

## 4. 运行方法

在仓库根目录用 PowerShell 执行。可使用 `--smoke` 各运行一个训练批次和验证批次，检查参数更新和权重回读。单次训练可用 `--output-dir` 指定新目录，也可以不指定。以下完整流程使用默认训练目录，供后续评估和汇总脚本读取。


### 4.1 基础实验

```powershell
python data.py
python model.py
python train.py --smoke
python train.py
python evaluate.py
python plot_result.py
```

基础模型为三组卷积、ReLU 和最大池化。三个卷积块依次输出 `32×16×16`、`64×8×8`、`128×4×4`，展平后经过 `2048 → 128 → 10` 的分类头，共 356,810 个可训练参数。各组均从头初始化，使用 CPU、种子 42、Adam、初始学习率 0.001、Batch Size 128 和 CrossEntropyLoss。基础实验训练 30 轮，按最高验证准确率保存权重，并列时取较早的一轮。

### 4.2 数据增强和优化对照

```powershell
foreach ($group in 'A1','A2','A3','A4') {
    python train.py --augmentation $group
    if ($LASTEXITCODE -ne 0) { throw "$group failed" }
}
python compare_augmentation.py

foreach ($group in 'B0','B1','B2','B3','B4') {
    python train.py --regularization $group
    if ($LASTEXITCODE -ne 0) { throw "$group failed" }
}
python compare_regularization.py
```

A0 复用基础训练。A1-A4 各训练 30 轮。B0-B4 固定使用 A3，各训练 50 轮，以相同预算对比优化策略。具体配置和结果见第 5 节，详细分析见实验报告。两个汇总脚本读取上述默认目录的完整训练记录并生成对比曲线，优化对比还会核对各组最佳权重。

### 4.3 改进模型测试与 Grad-CAM

```powershell
python evaluate.py --checkpoint outputs/regularization/B4/best.pt --output-dir outputs/regularization/B4/test
python grad_cam.py
```

Grad-CAM 读取基础 CNN 和 B4 的最佳权重，配对比较完整测试集，并使用真实类别作为热力图目标。在从头复现的流程中，完成基础训练后也可直接运行 `python train.py --regularization B4`，再执行本节命令。

## 5. 实验结果与产物

| 模型 | 最佳验证准确率 | 测试准确率 |
|---|---:|---:|
| 基础 CNN | 75.21%（第 11 轮） | 74.44% |
| B4 | 83.31%（第 47 轮） | 82.72% |

基础 CNN 的验证 Loss 在第 8 轮降至 0.7541，第 30 轮升至 1.9885，同期训练 Loss 继续下降，表现出过拟合。

| 组别 | 数据增强（30 轮） | 最佳轮次 | 最佳验证准确率 |
|---|---|---:|---:|
| A0 | 无 | 11 | 75.21% |
| A1 | 水平翻转（概率 0.5） | 20 | 77.36% |
| A2 | 随机裁剪（填充 4 像素后裁回 32×32） | 30 | 79.40% |
| A3 | 随机裁剪 + 水平翻转 | 30 | 81.00% |
| A4 | A3 + 颜色扰动（亮度、对比度、饱和度幅度均为 0.2） | 29 | 80.90% |

A3 在这次运行中比 A0 高 5.79 个百分点，因此后续使用 A3。

| 组别 | A3 基础上的优化策略（50 轮） | 最佳轮次 | 最佳验证准确率 |
|---|---|---:|---:|
| B0 | 无 | 49 | 81.94% |
| B1 | 分类头 Dropout（`p=0.3`） | 45 | 81.79% |
| B2 | Adam Weight Decay（`1e-4`） | 45 | 82.29% |
| B3 | `ReduceLROnPlateau`（验证 Loss，`patience=3`，`factor=0.5`） | 44 | 82.83% |
| B4 | B2 与 B3 的组合 | 47 | 83.31% |

关于这部分的进一步分析见实验报告。

以下为运行实验的生成文件的介绍：

| 输出目录 | 主要文件 |
|---|---|
| `figures/` | `cifar10_samples.png`，数据检查生成的样本图 |
| `outputs/baseline/` | `history.csv`、`best.pt`、`config.json`、`summary.json`、`curves.png` |
| `outputs/baseline/test/`、`outputs/regularization/B4/test/` | `metrics.json`、混淆矩阵 CSV 和热力图、误分类样本图及索引 |
| `outputs/augmentation/`、`outputs/regularization/` | 各组的训练记录和权重、`comparison.csv`、`val_accuracy.png`、`val_loss.png` |
| `outputs/analysis/` | `prediction_changes.json`、`selected_cases.json` 和 Grad-CAM 对比图 |

基础快速检查会保存在 `outputs/baseline_smoke/`。

## 6. 复现说明与局限性

该项目仅含可运行代码，不包括原始数据文件和已运行得到的结果文件，复现需要下载数据集，并一一运行程序得到结果文件。实验固定种子，CPU 环境及依赖版本可能影响结果与运行耗时。各策略以固定验证集表现比较。Grad-CAM 从最后一层卷积的 8×8 特征图上采样，适合观察相对响应位置，其分辨率和个例数量限制了可作出的推断。
