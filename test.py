import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import os
import logging
from PIL import Image

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建结果目录
os.makedirs('result', exist_ok=True)
os.makedirs('result/test_results', exist_ok=True)
os.makedirs('result/test_visualizations', exist_ok=True)
os.makedirs('result/confusion_matrices', exist_ok=True)
os.makedirs('result/misclassified_samples', exist_ok=True)

def test_and_visualize(model, test_loader, device, class_names=None, visualize_num=20, save_all_results=True):
    """
    测试模型并生成详细的可视化结果
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备
        class_names: 类别名称列表
        visualize_num: 可视化样本数量
        save_all_results: 是否保存所有结果
    """
    model.eval()
    model.to(device)
    softmax = nn.Softmax(dim=1)
    
    if class_names is None:
        class_names = [f"Class {i}" for i in range(10)]
    
    # 存储所有预测结果
    all_preds = []
    all_probs = []
    all_labels = []
    all_images = []
    all_embeddings = []
    
    correct_predictions = 0
    total_predictions = 0
    class_correct = np.zeros(10)
    class_total = np.zeros(10)
    
    logger.info("Starting model evaluation...")
    logger.info(f"Total test samples: {len(test_loader.dataset)}")
    
    with torch.no_grad():
        test_iterator = tqdm(test_loader, desc="Testing", unit="batch")
        
        for imgs, labels in test_iterator:
            imgs = imgs.to(device)
            embeddings, logits = model(imgs)
            probs = softmax(logits)
            preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_images.extend(imgs.cpu().numpy())
            all_embeddings.extend(embeddings.cpu().numpy())
            
            # 计算准确率统计
            correct = (preds.cpu() == labels).sum().item()
            correct_predictions += correct
            total_predictions += labels.size(0)
            
            # 每类准确率统计
            for i in range(labels.size(0)):
                label = labels[i]
                class_total[label] += 1
                if preds.cpu()[i] == label:
                    class_correct[label] += 1
            
            current_acc = 100 * correct_predictions / total_predictions
            test_iterator.set_postfix({"Accuracy": f"{current_acc:.2f}%"})
    
    # 转换为numpy数组
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_images = np.array(all_images)
    all_embeddings = np.array(all_embeddings)
    
    # 计算总体准确率
    overall_accuracy = 100 * correct_predictions / total_predictions
    
    # 计算每类准确率
    class_accuracies = []
    for i in range(10):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            class_accuracies.append(acc)
        else:
            class_accuracies.append(0.0)
    
    # 打印详细结果
    print_detailed_results(all_preds, all_probs, all_labels, class_names, 
                          overall_accuracy, class_accuracies, class_total)
    
    # 保存测试结果
    if save_all_results:
        save_test_results(all_preds, all_probs, all_labels, class_names, 
                         overall_accuracy, class_accuracies, class_total)
    
    # 生成混淆矩阵
    plot_confusion_matrix(all_labels, all_preds, class_names)
    
    # 生成分类报告
    generate_classification_report(all_labels, all_preds, class_names)
    
    # 可视化预测结果
    visualize_predictions(all_images, all_labels, all_preds, all_probs, 
                         class_names, visualize_num)
    
    # 分析错误分类样本
    analyze_misclassified_samples(all_images, all_labels, all_preds, all_probs, 
                                 class_names, max_samples=20)
    
    # 生成类别分布图
    plot_class_distribution(all_labels, all_preds, class_names)
    
    # 生成概率分布分析
    analyze_prediction_confidence(all_probs, all_labels, all_preds, class_names)
    
    logger.info(f"测试完成！总体准确率: {overall_accuracy:.2f}%")
    logger.info("所有结果已保存到 result/ 目录")
    
    return {
        'accuracy': overall_accuracy,
        'class_accuracies': class_accuracies,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels,
        'embeddings': all_embeddings
    }

def print_detailed_results(preds, probs, labels, class_names, overall_acc, class_accs, class_totals):
    """打印详细的测试结果"""
    print("\n" + "="*80)
    print("详细测试结果")
    print("="*80)
    
    print(f"总体准确率: {overall_acc:.2f}%")
    print(f"总测试样本数: {len(labels)}")
    
    print("\n各类别详细结果:")
    print("-" * 60)
    print(f"{'类别':<15} {'样本数':<8} {'准确率':<10} {'类别名称':<20}")
    print("-" * 60)
    
    for i in range(len(class_names)):
        print(f"{i:<15} {int(class_totals[i]):<8} {class_accs[i]:.2f}%{'':<5} {class_names[i]:<20}")
    
    print("\n前20个样本的预测结果:")
    print("-" * 80)
    for i in range(min(20, len(preds))):
        confidence = probs[i][preds[i]]
        status = "✓" if preds[i] == labels[i] else "✗"
        print(f"[{i+1:03d}] {status} 真实: {labels[i]} ({class_names[labels[i]]}), "
              f"预测: {preds[i]} ({class_names[preds[i]]}), 置信度: {confidence:.3f}")

def save_test_results(preds, probs, labels, class_names, overall_acc, class_accs, class_totals):
    """保存测试结果到文件"""
    results_file = 'result/test_results/detailed_results.txt'
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("详细测试结果报告\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"总体准确率: {overall_acc:.2f}%\n")
        f.write(f"总测试样本数: {len(labels)}\n\n")
        
        f.write("各类别详细统计:\n")
        f.write("-" * 40 + "\n")
        for i in range(len(class_names)):
            f.write(f"类别 {i} ({class_names[i]}): "
                   f"样本数={int(class_totals[i])}, 准确率={class_accs[i]:.2f}%\n")
        
        f.write(f"\n所有样本预测详情:\n")
        f.write("-" * 40 + "\n")
        for i in range(len(preds)):
            confidence = probs[i][preds[i]]
            status = "正确" if preds[i] == labels[i] else "错误"
            f.write(f"样本{i+1:04d}: {status} | 真实={labels[i]} | 预测={preds[i]} | 置信度={confidence:.4f}\n")
    
    logger.info(f"详细结果已保存至: {results_file}")

def plot_confusion_matrix(labels, preds, class_names):
    """生成并保存混淆矩阵"""
    cm = confusion_matrix(labels, preds)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Number of samples'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig('result/confusion_matrices/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 归一化混淆矩阵
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'})
    plt.title('Normalized Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig('result/confusion_matrices/confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("混淆矩阵已保存")

def generate_classification_report(labels, preds, class_names):
    """生成分类报告"""
    report = classification_report(labels, preds, target_names=class_names, digits=4)
    
    print("\n分类报告:")
    print("-" * 80)
    print(report)
    
    # 保存到文件
    with open('result/test_results/classification_report.txt', 'w', encoding='utf-8') as f:
        f.write("分类报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    
    logger.info("分类报告已保存")

def visualize_predictions(images, labels, preds, probs, class_names, num_samples=20):
    """可视化预测结果"""
    # 随机选择样本进行可视化
    indices = np.random.choice(len(images), min(num_samples, len(images)), replace=False)
    
    rows = 4
    cols = 5
    fig, axes = plt.subplots(rows, cols, figsize=(20, 16))
    fig.suptitle('测试样本预测结果', fontsize=16, fontweight='bold')
    
    for i, idx in enumerate(indices[:rows*cols]):
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        
        # 显示图像
        img = images[idx].transpose(1, 2, 0)
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        ax.imshow(img)
        
        # 设置标题
        true_label = labels[idx]
        pred_label = preds[idx]
        confidence = probs[idx][pred_label]
        
        if true_label == pred_label:
            color = 'green'
            status = '✓'
        else:
            color = 'red'
            status = '✗'
        
        title = f"{status} 真实: {class_names[true_label]}\n预测: {class_names[pred_label]}\n置信度: {confidence:.3f}"
        ax.set_title(title, color=color, fontsize=10, fontweight='bold')
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(len(indices), rows*cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('result/test_visualizations/prediction_samples.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("预测样本可视化已保存")

def analyze_misclassified_samples(images, labels, preds, probs, class_names, max_samples=20):
    """分析错误分类的样本"""
    # 找出错误分类的样本
    misclassified_indices = np.where(labels != preds)[0]
    
    if len(misclassified_indices) == 0:
        logger.info("没有错误分类的样本！")
        return
    
    logger.info(f"总共有 {len(misclassified_indices)} 个错误分类样本")
    
    # 按置信度排序，显示最confident的错误预测
    confidences = probs[misclassified_indices, preds[misclassified_indices]]
    sorted_indices = misclassified_indices[np.argsort(-confidences)]
    
    # 可视化最confident的错误预测
    num_show = min(max_samples, len(sorted_indices))
    rows = 4
    cols = 5
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 16))
    fig.suptitle('高置信度错误分类样本 (按置信度降序)', fontsize=16, fontweight='bold')
    
    for i in range(min(num_show, rows*cols)):
        idx = sorted_indices[i]
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        
        # 显示图像
        img = images[idx].transpose(1, 2, 0)
        if img.max() <= 1:
            img = (img * 255).astype(np.uint8)
        ax.imshow(img)
        
        true_label = labels[idx]
        pred_label = preds[idx]
        confidence = probs[idx][pred_label]
        
        title = f"真实: {class_names[true_label]}\n预测: {class_names[pred_label]}\n置信度: {confidence:.3f}"
        ax.set_title(title, color='red', fontsize=10, fontweight='bold')
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(num_show, rows*cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('result/misclassified_samples/high_confidence_errors.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("错误分类分析已保存")

def plot_class_distribution(labels, preds, class_names):
    """绘制类别分布对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 真实标签分布
    unique_labels, counts_true = np.unique(labels, return_counts=True)
    ax1.bar(range(len(unique_labels)), counts_true, color='skyblue', alpha=0.7)
    ax1.set_title('真实标签分布', fontweight='bold')
    ax1.set_xlabel('类别')
    ax1.set_ylabel('样本数量')
    ax1.set_xticks(range(len(unique_labels)))
    ax1.set_xticklabels([class_names[i] for i in unique_labels], rotation=45)
    
    # 预测标签分布
    unique_preds, counts_pred = np.unique(preds, return_counts=True)
    ax2.bar(range(len(unique_preds)), counts_pred, color='lightcoral', alpha=0.7)
    ax2.set_title('预测标签分布', fontweight='bold')
    ax2.set_xlabel('类别')
    ax2.set_ylabel('样本数量')
    ax2.set_xticks(range(len(unique_preds)))
    ax2.set_xticklabels([class_names[i] for i in unique_preds], rotation=45)
    
    plt.tight_layout()
    plt.savefig('result/test_results/class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("类别分布图已保存")

def analyze_prediction_confidence(probs, labels, preds, class_names):
    """分析预测置信度"""
    # 计算每个样本的预测置信度
    confidences = probs[np.arange(len(preds)), preds]
    
    # 正确和错误预测的置信度分布
    correct_mask = (labels == preds)
    correct_confidences = confidences[correct_mask]
    incorrect_confidences = confidences[~correct_mask]
    
    plt.figure(figsize=(12, 8))
    
    # 上半部分：置信度分布对比
    plt.subplot(2, 2, 1)
    plt.hist(correct_confidences, bins=30, alpha=0.7, label='正确预测', color='green')
    plt.hist(incorrect_confidences, bins=30, alpha=0.7, label='错误预测', color='red')
    plt.xlabel('预测置信度')
    plt.ylabel('频次')
    plt.title('预测置信度分布对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 上半部分：每类平均置信度
    plt.subplot(2, 2, 2)
    class_confidences = []
    for i in range(len(class_names)):
        class_mask = (preds == i)
        if np.sum(class_mask) > 0:
            class_confidences.append(np.mean(confidences[class_mask]))
        else:
            class_confidences.append(0)
    
    plt.bar(range(len(class_names)), class_confidences, color='steelblue', alpha=0.7)
    plt.xlabel('类别')
    plt.ylabel('平均置信度')
    plt.title('各类别平均预测置信度')
    plt.xticks(range(len(class_names)), [f'C{i}' for i in range(len(class_names))], rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 下半部分：置信度vs准确率散点图
    plt.subplot(2, 2, 3)
    confidence_bins = np.linspace(0, 1, 11)
    bin_accuracies = []
    bin_centers = []
    
    for i in range(len(confidence_bins)-1):
        bin_mask = (confidences >= confidence_bins[i]) & (confidences < confidence_bins[i+1])
        if np.sum(bin_mask) > 0:
            bin_accuracy = np.mean(correct_mask[bin_mask])
            bin_accuracies.append(bin_accuracy)
            bin_centers.append((confidence_bins[i] + confidence_bins[i+1]) / 2)
    
    plt.plot(bin_centers, bin_accuracies, 'bo-', linewidth=2, markersize=8)
    plt.plot([0, 1], [0, 1], 'r--', alpha=0.7, label='理想情况')
    plt.xlabel('置信度区间')
    plt.ylabel('实际准确率')
    plt.title('置信度校准图')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 下半部分：置信度统计信息
    plt.subplot(2, 2, 4)
    plt.axis('off')
    stats_text = """置信度统计:
        总样本数: {}
        平均置信度: {:.4f}
        置信度标准差: {:.4f}

        正确预测:
        - 数量: {}
        - 平均置信度: {:.4f}

        错误预测:
        - 数量: {}
        - 平均置信度: {:.4f}
    """.format(
        len(confidences),
        np.mean(confidences),
        np.std(confidences),
        len(correct_confidences),
        np.mean(correct_confidences),
        len(incorrect_confidences),
        np.mean(incorrect_confidences)
    )
        
    plt.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('result/test_results/confidence_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("置信度分析已保存")