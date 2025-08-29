import os
import random
import numpy as np
from torch.utils.data import Dataset
from PIL import Image, ImageFilter, ImageEnhance
import torchvision.transforms as transforms
from collections import defaultdict
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建人脸数据集类（可以分别存储训练集和测试集）
class HumanDataset(Dataset):
    def __init__(self, root_dir, mode='train', transform=None, target_samples=1000, val_split=0.2):
        """
        自定义用于图像分类的人类数据集加载器。

        参数：
        - root_dir (str): 数据集根目录（例如："db"）
        - mode (str): "train", "val", 或 "test" 模式
        - transform (callable): 图像变换方法（如Resize, ToTensor等）
        - target_samples (int): 每个类别的目标样本数量（仅对train模式有效）
        - val_split (float): 验证集比例（从训练集中分割）
        """
        assert mode in ['train', 'val', 'test'], "mode must be 'train', 'val', or 'test'"

        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform
        self.target_samples = target_samples
        self.val_split = val_split
        self.data = []
        self.class_stats = defaultdict(int)
        
        # 数据增强变换（用于上采样）
        self.augmentation_transforms = [
            self._horizontal_flip,
            self._random_blur,
            self._random_brightness
        ]

        # 依次遍历1到10类（目录名以数字开头）
        for label in range(1, 11):
            person_folder = [f for f in os.listdir(root_dir) if f.startswith(f"{label}_")]
            if not person_folder:
                continue  # 如果没有该类则跳过

            person_path = os.path.join(root_dir, person_folder[0])
            
            if mode in ['train', 'val']:
                # 处理训练集和验证集
                train_path = os.path.join(person_path, 'train')
                if not os.path.exists(train_path):
                    continue
                    
                images = [f for f in os.listdir(train_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                images.sort()  # 为了保证一致性排序
                
                # 分割训练集和验证集
                random.seed(42)  # 固定种子以确保一致性
                random.shuffle(images)
                val_size = int(len(images) * self.val_split)
                
                if mode == 'train':
                    train_images = images[val_size:]
                    # 上采样到目标数量
                    train_data = self._upsample_class_data(train_path, train_images, label - 1)
                    self.data.extend(train_data)
                    self.class_stats[label - 1] = len(train_data)
                else:  # mode == 'val'
                    val_images = images[:val_size]
                    for img_name in val_images:
                        img_path = os.path.join(train_path, img_name)
                        self.data.append((img_path, label - 1))
                    self.class_stats[label - 1] = len(val_images)
            
            else:  # mode == 'test'
                # 处理测试集 - 使用所有图像
                test_path = os.path.join(person_path, 'test')
                if not os.path.exists(test_path):
                    continue
                    
                images = [f for f in os.listdir(test_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                images.sort()  # 为了保证一致性排序
                
                # 使用所有测试图像
                for img_name in images:
                    img_path = os.path.join(test_path, img_name)
                    self.data.append((img_path, label - 1))
                self.class_stats[label - 1] = len(images)
        
        # 打印统计信息
        logger.info(f"Dataset loaded in {mode} mode:")
        for class_idx, count in self.class_stats.items():
            logger.info(f"  Class {class_idx}: {count} images")
        logger.info(f"  Total: {len(self.data)} images")

    def _upsample_class_data(self, class_path, original_images, label):
        """对单个类别的数据进行上采样到目标数量"""
        class_data = []
        
        # 添加原始图像
        for img_name in original_images:
            img_path = os.path.join(class_path, img_name)
            class_data.append((img_path, label, 'original'))
        
        # 如果原始图像数量已经超过目标数量，随机选择目标数量
        if len(class_data) >= self.target_samples:
            random.shuffle(class_data)
            return class_data[:self.target_samples]
        
        # 需要增强的数量
        need_augment = self.target_samples - len(class_data)
        
        # 循环使用原始图像进行数据增强
        for i in range(need_augment):
            # 选择一个原始图像
            original_idx = i % len(original_images)
            img_name = original_images[original_idx]
            img_path = os.path.join(class_path, img_name)
            
            # 选择一个增强方法
            augment_type = self.augmentation_transforms[i % len(self.augmentation_transforms)]
            class_data.append((img_path, label, augment_type.__name__))
        
        return class_data
    
    def _horizontal_flip(self, image):
        """水平翻转"""
        return image.transpose(Image.FLIP_LEFT_RIGHT)
    
    def _random_blur(self, image):
        """随机模糊"""
        radius = random.uniform(0.5, 2.0)
        return image.filter(ImageFilter.GaussianBlur(radius=radius))
    
    def _random_brightness(self, image):
        """随机亮度调整"""
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        if len(self.data[idx]) == 3:
            img_path, label, augment_type = self.data[idx]
        else:
            img_path, label = self.data[idx]
            augment_type = 'original'
        
        image = Image.open(img_path).convert('RGB')
        
        # 如果需要数据增强且不是原始图像
        if self.mode == 'train' and augment_type != 'original':
            if augment_type == '_horizontal_flip':
                image = self._horizontal_flip(image)
            elif augment_type == '_random_blur':
                image = self._random_blur(image)
            elif augment_type == '_random_brightness':
                image = self._random_brightness(image)
        
        # 应用预处理变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self):
        """返回类别分布统计"""
        return dict(self.class_stats)
    
    def get_sample_weights(self):
        """获取样本权重用于平衡训练"""
        if self.mode != 'train':
            return None
            
        # 计算每个类别的权重（与样本数成反比）
        class_counts = [self.class_stats[i] for i in range(10)]
        total_samples = sum(class_counts)
        class_weights = [total_samples / count for count in class_counts]
        
        # 为每个样本分配权重
        sample_weights = []
        for _, label in [(d[0], d[1]) if len(d) == 2 else (d[0], d[1]) for d in self.data]:
            sample_weights.append(class_weights[label])
            
        return sample_weights