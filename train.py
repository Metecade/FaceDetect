import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建结果目录
os.makedirs('result', exist_ok=True)
os.makedirs('result/training_logs', exist_ok=True)
os.makedirs('result/training_plots', exist_ok=True)

# -------------------- 训练函数 -------------------- #
def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=10, save_path='module/cnn_model.pth'):
    model.to(device)
    criterion.to(device)
    
    # 训练历史记录
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'batch_losses': []
    }
    
    best_val_acc = 0.0
    best_model_state = None
    
    logger.info(f"Starting training for {epochs} epochs...")
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    for epoch in range(epochs):
        logger.info(f"\nEpoch {epoch + 1}/{epochs}")
        logger.info("-" * 50)
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        batch_iterator = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}", unit="batch")
        
        for batch_idx, (imgs, labels) in enumerate(batch_iterator):
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            _, logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            # 计算准确率
            _, predicted = torch.max(logits.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            train_loss += loss.item()
            
            # 更新进度条
            current_acc = 100 * train_correct / train_total
            batch_iterator.set_postfix({
                "Loss": f"{loss.item():.4f}", 
                "Acc": f"{current_acc:.2f}%"
            })
            
            history['batch_losses'].append(loss.item())
        
        # 计算训练集指标
        epoch_train_loss = train_loss / len(train_loader)
        epoch_train_acc = 100 * train_correct / train_total
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        
        # 验证阶段
        val_loss, val_acc = validate_model(model, val_loader, criterion, device)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            logger.info(f"New best validation accuracy: {best_val_acc:.2f}%")
        
        # 输出epoch结果
        logger.info(f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}%")
        logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # 每5个epoch保存一次训练图表
        if (epoch + 1) % 5 == 0:
            save_training_plots(history, epoch + 1)
    
    # 保存最佳模型
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        torch.save(model.state_dict(), save_path)
        logger.info(f"Best model saved to {save_path} with validation accuracy: {best_val_acc:.2f}%")
    else:
        torch.save(model.state_dict(), save_path)
        logger.info(f"Model saved to {save_path}")
    
    # 保存最终训练图表和日志
    save_training_plots(history, epochs)
    save_training_logs(history)
    
    return history

def validate_model(model, val_loader, criterion, device):
    """验证函数"""
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        val_iterator = tqdm(val_loader, desc="Validation", unit="batch", leave=False)
        for imgs, labels in val_iterator:
            imgs, labels = imgs.to(device), labels.to(device)
            _, logits = model(imgs)
            loss = criterion(logits, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            
            val_iterator.set_postfix({"Loss": f"{loss.item():.4f}"})
    
    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * val_correct / val_total
    
    return avg_val_loss, val_accuracy

def save_training_plots(history, epoch):
    """保存训练过程的可视化图表"""
    plt.style.use('default')
    
    # 创建子图
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Training Progress - Epoch {epoch}', fontsize=16, fontweight='bold')
    
    # 损失曲线
    epochs_range = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss', fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 准确率曲线
    ax2.plot(epochs_range, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs_range, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training and Validation Accuracy', fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 批次损失曲线
    ax3.plot(history['batch_losses'], 'g-', alpha=0.7, linewidth=1)
    ax3.set_title('Batch-wise Training Loss', fontweight='bold')
    ax3.set_xlabel('Batch')
    ax3.set_ylabel('Loss')
    ax3.grid(True, alpha=0.3)
    
    # 训练统计表格
    ax4.axis('tight')
    ax4.axis('off')
    
    # 创建统计数据
    stats_data = []
    if history['train_loss']:
        stats_data.extend([
            ['Final Train Loss', f"{history['train_loss'][-1]:.4f}"],
            ['Final Train Acc', f"{history['train_acc'][-1]:.2f}%"],
            ['Final Val Loss', f"{history['val_loss'][-1]:.4f}"],
            ['Final Val Acc', f"{history['val_acc'][-1]:.2f}%"],
            ['Best Val Acc', f"{max(history['val_acc']):.2f}%"],
            ['Total Batches', f"{len(history['batch_losses'])}"]
        ])
    
    if stats_data:
        table = ax4.table(cellText=stats_data,
                         colLabels=['Metric', 'Value'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 1.5)
        ax4.set_title('Training Statistics', fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(f'result/training_plots/training_progress_epoch_{epoch}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training plots saved to result/training_plots/training_progress_epoch_{epoch}.png")

def save_training_logs(history):
    """保存训练日志到文件"""
    log_file = 'result/training_logs/training_history.txt'
    
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("Training History Log\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Epoch-wise Results:\n")
        f.write("-" * 30 + "\n")
        for epoch in range(len(history['train_loss'])):
            f.write(f"Epoch {epoch + 1:2d}: ")
            f.write(f"Train Loss: {history['train_loss'][epoch]:.4f}, ")
            f.write(f"Train Acc: {history['train_acc'][epoch]:.2f}%, ")
            f.write(f"Val Loss: {history['val_loss'][epoch]:.4f}, ")
            f.write(f"Val Acc: {history['val_acc'][epoch]:.2f}%\n")
        
        f.write(f"\nBest Performance:\n")
        f.write("-" * 20 + "\n")
        if history['val_acc']:
            best_epoch = np.argmax(history['val_acc']) + 1
            f.write(f"Best Validation Accuracy: {max(history['val_acc']):.2f}% (Epoch {best_epoch})\n")
            f.write(f"Corresponding Train Accuracy: {history['train_acc'][best_epoch-1]:.2f}%\n")
            f.write(f"Final Validation Accuracy: {history['val_acc'][-1]:.2f}%\n")
            f.write(f"Final Training Accuracy: {history['train_acc'][-1]:.2f}%\n")
    
    logger.info(f"Training logs saved to {log_file}")

# -------------------- 学习率调度器支持 -------------------- #
def train_with_scheduler(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs=10):
    """支持学习率调度器的训练函数"""
    history = train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs)
    
    # 添加学习率历史记录
    if hasattr(scheduler, 'get_last_lr'):
        lr_history = []
        for epoch in range(epochs):
            lr_history.append(scheduler.get_last_lr()[0])
            scheduler.step()
        
        # 保存学习率图表
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, epochs + 1), lr_history, 'b-', linewidth=2)
        plt.title('Learning Rate Schedule', fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.grid(True, alpha=0.3)
        plt.savefig('result/training_plots/learning_rate_schedule.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Learning rate schedule plot saved.")
    
    return history