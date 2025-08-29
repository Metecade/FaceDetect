import torch
import torchvision.transforms as transforms
from torch.utils.data import WeightedRandomSampler
from preprocess import CustomPreprocess
from dataset import HumanDataset
from model import CNNModel
from loss import CrossEntropyLossWrapper
from train import train_model
from test import test_and_visualize
import logging
import os

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 数据集配置
    root_dir = "db"
    batch_size = 32
    num_classes = 10
    epochs = 5  # 增加训练轮数以充分利用更多数据
    target_samples = 1000  # 每个类别上采样到1000张图片
    val_split = 0.2  # 验证集占训练集的20%
    
    # 类别名称
    class_names = [
        "BlurFace", "ClifBar", "David", "Dudek", "FaceOcc1", 
        "FaceOcc2", "FleetFace", "Girl", "Jumping", "Mhyang"
    ]
    
    logger.info("=" * 60)
    logger.info("Face Detection Training System")
    logger.info("=" * 60)
    logger.info(f"Dataset directory: {root_dir}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Target samples per class: {target_samples}")
    logger.info(f"Validation split: {val_split * 100}%")
    logger.info(f"Training epochs: {epochs}")
    logger.info(f"Batch size: {batch_size}")

    # 图像变换配置 - 包含数据增强
    # 训练时的变换（包含数据增强）
    train_transform = transforms.Compose([
        CustomPreprocess(target_size=(112, 112)),  # 统一输出尺寸
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet标准化
    ])
    
    # 验证和测试时的变换（不包含数据增强）
    eval_transform = transforms.Compose([
        CustomPreprocess(target_size=(112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 创建数据集
    logger.info("\n" + "-" * 50)
    logger.info("Loading datasets...")
    logger.info("-" * 50)
    
    train_dataset = HumanDataset(
        root_dir=root_dir, 
        mode='train', 
        transform=train_transform,
        target_samples=target_samples,
        val_split=val_split
    )
    
    val_dataset = HumanDataset(
        root_dir=root_dir,
        mode='val',
        transform=eval_transform,
        target_samples=target_samples,
        val_split=val_split
    )
    
    test_dataset = HumanDataset(
        root_dir=root_dir,
        mode='test',
        transform=eval_transform
    )
    
    # 打印数据集统计信息
    logger.info("\nDataset Statistics:")
    logger.info(f"Training set: {len(train_dataset)} samples")
    logger.info(f"Validation set: {len(val_dataset)} samples") 
    logger.info(f"Test set: {len(test_dataset)} samples")
    
    # 显示类别分布
    train_dist = train_dataset.get_class_distribution()
    val_dist = val_dataset.get_class_distribution()
    test_dist = test_dataset.get_class_distribution()
    
    logger.info("\nClass distribution:")
    for i, class_name in enumerate(class_names):
        logger.info(f"  {class_name}: Train={train_dist.get(i, 0)}, Val={val_dist.get(i, 0)}, Test={test_dist.get(i, 0)}")

    # 创建数据加载器
    # 训练集使用加权采样来平衡类别
    sample_weights = train_dataset.get_sample_weights()
    if sample_weights is not None:
        sampler = WeightedRandomSampler(sample_weights, len(train_dataset), replacement=True)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4
        )
        logger.info("Using weighted sampling for balanced training")
    else:
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
        )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    # 创建模型
    logger.info("\n" + "-" * 50)
    logger.info("Initializing model...")
    logger.info("-" * 50)
    
    model = CNNModel(num_classes=num_classes, feature_dim=512)
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # 损失函数和优化器
    criterion = CrossEntropyLossWrapper()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # 训练模型
    logger.info("\n" + "-" * 50)
    logger.info("Starting training...")
    logger.info("-" * 50)
    
    # 确保模型保存目录存在
    os.makedirs('module', exist_ok=True)
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        save_path='module/cnn_model_enhanced.pth'
    )
    
    # 应用学习率调度器
    for epoch in range(epochs):
        scheduler.step()

    # 测试模型
    logger.info("\n" + "-" * 50)
    logger.info("Starting comprehensive testing...")
    logger.info("-" * 50)
    
    # 加载最佳模型进行测试
    model.load_state_dict(torch.load('module/cnn_model_enhanced.pth', map_location=device))
    
    test_results = test_and_visualize(
        model=model,
        test_loader=test_loader,
        device=device,
        class_names=class_names,
        visualize_num=30,  # 可视化更多样本
        save_all_results=True
    )
    
    # 保存最终结果摘要
    logger.info("\n" + "=" * 60)
    logger.info("Training and Testing Complete!")
    logger.info("=" * 60)
    logger.info(f"Final Test Accuracy: {test_results['accuracy']:.2f}%")
    
    logger.info("\nPer-class Accuracies:")
    for i, (class_name, acc) in enumerate(zip(class_names, test_results['class_accuracies'])):
        logger.info(f"  {class_name}: {acc:.2f}%")
    
    logger.info(f"\nBest Validation Accuracy: {max(history['val_acc']):.2f}%")
    logger.info(f"Final Training Accuracy: {history['train_acc'][-1]:.2f}%")
    
    # 保存训练摘要
    summary_file = 'result/training_summary.txt'
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("Training and Testing Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  - Epochs: {epochs}\n")
        f.write(f"  - Batch size: {batch_size}\n")
        f.write(f"  - Target samples per class: {target_samples}\n")
        f.write(f"  - Validation split: {val_split}\n")
        f.write(f"  - Device: {device}\n\n")
        
        f.write(f"Final Results:\n")
        f.write(f"  - Test Accuracy: {test_results['accuracy']:.2f}%\n")
        f.write(f"  - Best Validation Accuracy: {max(history['val_acc']):.2f}%\n")
        f.write(f"  - Final Training Accuracy: {history['train_acc'][-1]:.2f}%\n\n")
        
        f.write("Per-class Test Accuracies:\n")
        for i, (class_name, acc) in enumerate(zip(class_names, test_results['class_accuracies'])):
            f.write(f"  {class_name}: {acc:.2f}%\n")
    
    logger.info(f"\nAll results saved to 'result/' directory")
    logger.info(f"Training summary saved to: {summary_file}")
    logger.info("=" * 60)

if __name__ == '__main__':
    main()