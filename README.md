# 人脸识别系统

> 本项目是深圳大学计算机视觉实验三的课程作业，这是一个基于深度学习的人脸识别系统，使用卷积神经网络（CNN）对人脸图像进行分类识别。


## 项目概述

本项目实现了一个端到端的人脸识别系统，包含数据预处理、模型训练、测试评估和结果可视化等完整功能。系统使用预训练的ResNet18作为骨干网络，能够对10个不同的人脸类别进行准确分类。

## 相关链接

如果对CNN卷积神经网络比较感兴趣或者想了解一下更多样的网络框架可以参考以下作品

- **多种现代CNN网络架构在多种分类数据集的参考实现**: [GitHub Repository](https://github.com/Metecade/CvClassify-CNN-Classification-Benchmark)
- **结合了Transformer以及预训练-微调阶段的网络框架**: [GitHub Repository](https://github.com/Metecade/Multi-Dataset-ViT-MAE-Image-Classification)

## 主要特性

- ✅ **数据预处理**：自动数据增强和标准化处理
- ✅ **深度学习模型**：基于ResNet18的CNN架构
- ✅ **类别平衡**：支持加权采样处理不平衡数据集
- ✅ **训练监控**：实时损失和准确率可视化
- ✅ **全面评估**：混淆矩阵、分类报告和性能指标
- ✅ **结果可视化**：测试样本预测结果展示

## 数据集结构

```
db/
├── 1_BlurFace/
│   ├── train/ (训练集)
│   └── test/  (测试集)
├── 2_ClifBar/
├── 3_David/
├── 4_Dudek/
├── 5_FaceOcc1/
├── 6_FaceOcc2/
├── 7_FleetFace/
├── 8_Girl/
├── 9_Jumping/
└── 10_Mhyang/
```

## 项目结构

```
face_detect/
├── dataset.py          # 数据集加载和处理
├── preprocess.py       # 图像预处理模块
├── model.py            # CNN模型定义
├── loss.py             # 损失函数
├── train.py            # 训练逻辑
├── test.py             # 测试和评估
├── main.py             # 主程序入口
├── requirements.txt    # 依赖包列表
├── module/             # 保存训练好的模型
└── result/             # 保存训练和测试结果
    ├── confusion_matrices/     # 混淆矩阵
    ├── misclassified_samples/  # 误分类样本
    ├── test_results/           # 测试结果
    ├── test_visualizations/    # 测试可视化
    ├── training_logs/          # 训练日志
    └── training_plots/         # 训练曲线图
```

## 安装依赖

### 环境要求

- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA支持（可选，用于GPU加速）

### 安装步骤

1. 克隆项目到本地：
```bash
git clone git@github.com:Metecade/FaceDetect.git
cd face_detect
```

2. 安装依赖包：
```bash
pip install -r requirements.txt
```

## 使用说明

### 1. 准备数据集

将人脸图像数据放置在`db/`目录下，按照上述目录结构组织。每个类别的文件夹名称以数字开头（如`1_BlurFace`），内部包含`train/`和`test/`子目录。

### 2. 运行训练和测试

直接运行主程序：

```bash
python main.py
```

### 3. 配置参数

在`main.py`中可以调整以下主要参数：

- `batch_size`: 批次大小（默认32）
- `epochs`: 训练轮数（默认5）
- `target_samples`: 每类目标样本数（默认1000）
- `val_split`: 验证集比例（默认0.2）

## 模型架构

- **骨干网络**: 预训练的ResNet18
- **特征维度**: 512维嵌入向量
- **分类器**: 线性分类器
- **输入尺寸**: 112×112 RGB图像

## 训练特性

- **数据增强**: 随机水平翻转、模糊、亮度调整
- **类别平衡**: 使用加权随机采样
- **学习率调度**: StepLR调度器
- **早停机制**: 基于验证集性能
- **模型保存**: 自动保存最佳模型

## 结果输出详细说明

训练完成后，系统会在`result/`目录下生成详细的结果文件，每个子目录都包含特定类型的分析结果：

### 1. 训练过程记录 (training_logs/)

#### training_history.txt
- **每轮训练详情**: 
  - 训练损失和准确率变化
  - 验证损失和准确率变化
- **最佳训练详情**: 
  - 训练损失和准确率变化
  - 验证损失和准确率变化

#### training_summary.txt
```
训练配置摘要:
- 训练轮数: 5
- 批次大小: 32  
- 学习率: 0.0001
- 最终测试准确率: 85.32%
- 最佳验证准确率: 87.45%
- 训练总时长: 1小时23分钟
```

### 2. 训练曲线图 (training_plots/)

![training_progress_epoch_5.png](result/training_plots/training_progress_epoch_5.png)

#### Trainning and Validation Loss
- **训练损失曲线**: 蓝线是训练集的曲线，可以看到其实两轮就已经接近收敛了
- **验证损失曲线**: 红线是验证集的曲线，可以看到其实一轮就已经收敛了

#### Trainning and Validation Accuracy
- **准确率变化**: 准确率基本维持在一个接近百分百的位置


### 3. 混淆矩阵分析 (confusion_matrices/)

![confusion_matrix.png](result/confusion_matrices/confusion_matrix.png)

#### confusion_matrix.png
- **热力图显示**: 使用颜色深浅表示分类结果数量
- **类别标签**: 清晰显示10个人脸类别名称
- **数值标注**: 在每个格子中显示具体的分类数量
- **对角线分析**: 对角线元素表示正确分类的数量

![confusion_matrix_normalized.png](result/confusion_matrices/confusion_matrix_normalized.png)

#### confusion_matrix_normalized.png
- **归一化版本**: 显示百分比而不是绝对数量
- **比例分析**: 便于比较不同类别的分类准确率
- **错误模式**: 帮助识别常见的分类错误模式

### 4. 测试结果可视化 (test_visualizations/)

![prediction_samples.png](result/test_visualizations/prediction_samples.png)

#### prediction_confidence_dist.png
- **置信度分布**: 显示模型预测置信度的直方图
- **正确vs错误**: 分别显示正确和错误预测的置信度分布
- **阈值分析**: 帮助选择合适的置信度阈值

### 5. 误分类样本分析 (misclassified_samples/)

![high_confidence_errors.png](result/misclassified_samples/high_confidence_errors.png)

#### misclassified_samples.png
- **错误案例展示**: 专门展示被错误分类的样本
- **详细信息**: 
  - 真实类别
  - 预测类别  
  - 预测置信度
  - 可能的错误原因
- **模式分析**: 帮助理解模型的局限性


### 6. 详细测试报告 (test_results/)

#### classification_report.txt
```
              precision    recall  f1-score   support

    BlurFace     0.9217    1.0000    0.9592       200
     ClifBar     1.0000    1.0000    1.0000       200
       David     1.0000    0.9057    0.9505       350
       Dudek     0.9934    1.0000    0.9967       300
    FaceOcc1     1.0000    1.0000    1.0000       300
    FaceOcc2     1.0000    1.0000    1.0000       200
   FleetFace     0.9554    1.0000    0.9772       300
        Girl     1.0000    1.0000    1.0000       200
     Jumping     1.0000    1.0000    1.0000       150
      Mhyang     1.0000    1.0000    1.0000       200

    accuracy                         0.9862      2400
   macro avg     0.9870    0.9906    0.9884      2400
weighted avg     0.9871    0.9862    0.9861      2400
```

#### detailed_results.txt
```
总体准确率: 98.62%
总测试样本数: 2400

各类别详细统计:
----------------------------------------
类别 0 (BlurFace): 样本数=200, 准确率=100.00%
类别 1 (ClifBar): 样本数=200, 准确率=100.00%
类别 2 (David): 样本数=350, 准确率=90.57%
类别 3 (Dudek): 样本数=300, 准确率=100.00%
类别 4 (FaceOcc1): 样本数=300, 准确率=100.00%
类别 5 (FaceOcc2): 样本数=200, 准确率=100.00%
类别 6 (FleetFace): 样本数=300, 准确率=100.00%
类别 7 (Girl): 样本数=200, 准确率=100.00%
类别 8 (Jumping): 样本数=150, 准确率=100.00%
类别 9 (Mhyang): 样本数=200, 准确率=100.00%
```


## 模型性能优化建议

### 1. 数据层面优化
```python
# 增加更多数据增强技术
transforms.Compose([
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=3),
    CustomPreprocess(target_size=(112, 112)),
    transforms.ToTensor(),
])
```

### 2. 模型架构改进
- **更深网络**: 使用ResNet50或ResNet101
- **注意力机制**: 添加SE-Net或CBAM模块
- **多尺度特征**: 结合FPN(Feature Pyramid Network)
- **知识蒸馏**: 使用大模型指导小模型训练

### 3. 训练策略优化
- **渐进式训练**: 先用小图像训练，再用大图像微调
- **混合精度训练**: 使用FP16加速训练过程
- **学习率预热**: 训练初期使用较小学习率逐渐增加
- **标签平滑**: 缓解过拟合问题

### 4. 部署优化
- **模型量化**: 将FP32模型量化为INT8
- **模型剪枝**: 移除不重要的连接和神经元
- **TensorRT优化**: 针对NVIDIA GPU的推理加速
- **ONNX转换**: 支持多平台部署


## 技术细节

### 1. 数据预处理模块 (preprocess.py)

#### ImagePreprocessor类
- **目标尺寸**: 将所有图像统一调整为112×112像素
- **颜色空间**: 确保所有图像转换为RGB格式
- **重采样方法**: 使用LANCZOS算法进行高质量图像缩放

#### CustomPreprocess类
- **标准化**: 使用ImageNet预训练模型的标准化参数
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]
- **数据增强**: 训练时应用随机变换提高模型泛化能力

### 2. 数据集处理 (dataset.py)

#### HumanDataset类特性
- **智能数据分割**: 自动将训练集按指定比例分割为训练集和验证集
- **数据增强技术**:
  - 随机水平翻转 (概率50%)
  - 随机高斯模糊 (半径0.5-2.0)
  - 随机亮度调整 (0.8-1.2倍)
- **类别平衡处理**:
  - 支持上采样到指定样本数量
  - 计算样本权重用于加权采样
  - 统计并报告类别分布情况

#### 数据加载优化
- **多进程加载**: 使用4个工作进程并行加载数据
- **内存管理**: 高效的数据缓存和批次处理
- **错误处理**: 自动跳过损坏的图像文件

### 3. 模型架构 (model.py)

#### CNNModel详细结构
```
输入: [Batch_Size, 3, 112, 112]
    ↓
ResNet18骨干网络 (预训练)
├── Conv Block 1: 64 channels
├── Conv Block 2: 128 channels  
├── Conv Block 3: 256 channels
├── Conv Block 4: 512 channels
    ↓
全局平均池化: [Batch_Size, 512, 1, 1]
    ↓
特征嵌入层: 512 → feature_dim (默认512)
    ↓  
分类器: feature_dim → num_classes (10)
    ↓
输出: 特征向量 + 分类概率
```

#### 模型特点
- **预训练权重**: 使用ImageNet预训练的ResNet18
- **双输出设计**: 同时输出特征向量和分类结果
- **参数统计**: 
  - 总参数量: ~11M
  - 可训练参数: ~11M

### 4. 训练策略 (train.py)

#### 优化器配置
- **Adam优化器**: 
  - 学习率: 1e-4 (经验证的最优值)
  - 权重衰减: 1e-5 (防止过拟合)
  - Beta1: 0.9, Beta2: 0.999

#### 学习率调度
- **StepLR调度器**:
  - 步长: 10个epoch
  - 衰减因子: 0.5
  - 确保训练后期收敛稳定

#### 训练监控
- **实时指标跟踪**:
  - 训练损失和准确率
  - 验证损失和准确率  
  - 每个epoch的用时统计
- **早停机制**: 基于验证集性能自动停止训练
- **模型保存**: 自动保存最佳验证准确率的模型

#### 损失函数 (loss.py)
- **CrossEntropyLossWrapper**: 
  - 包装标准交叉熵损失
  - 支持标签平滑 (可选)
  - 自动处理批次维度

### 5. 评估系统 (test.py)

#### 全面评估指标
- **准确率计算**: 整体准确率和每类准确率
- **混淆矩阵**: 可视化分类错误模式
- **分类报告**: 精确率、召回率、F1分数
- **样本可视化**: 展示预测结果和真实标签

#### 可视化功能
- **预测结果展示**: 随机选择样本显示预测vs真实
- **误分类分析**: 专门展示分类错误的样本
- **置信度分析**: 显示模型预测的置信度分布

### 6. 类别平衡策略

#### 加权采样机制
```python
# 计算每个类别的样本权重
class_weights = 1.0 / class_counts
sample_weights = [class_weights[label] for label in all_labels]

# 使用加权随机采样器
sampler = WeightedRandomSampler(sample_weights, len(dataset))
```

#### 数据上采样
- **目标样本数**: 每类1000张图像
- **增强策略**: 通过数据增强生成更多样本
- **质量保证**: 确保增强后的图像质量

## 常见问题

### 待补充

## 贡献

欢迎提交Issue和Pull Request来改进项目。

## 许可证

本项目仅用于学习和研究目的。