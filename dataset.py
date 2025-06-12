import os
import random
from torch.utils.data import Dataset
from PIL import Image

# 创建人脸数据集类（可以分别存储训练集和测试集）
class HumanDataset(Dataset):
    def __init__(self, root_dir, mode='train', transform=None):
        """
        自定义用于图像分类的人类数据集加载器。

        参数：
        - root_dir (str): 数据集根目录（例如："db"）
        - mode (str): "train" 或 "test" 模式
        - transform (callable): 图像变换方法（如Resize, ToTensor等）
        """
        assert mode in ['train', 'test'], "mode must be 'train' or 'test'"

        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform
        self.data = []

        # 依次遍历1到10类（目录名以数字开头）
        for label in range(1, 11):
            person_folder = [f for f in os.listdir(root_dir) if f.startswith(f"{label}_")]
            if not person_folder:
                continue  # 如果没有该类则跳过

            person_path = os.path.join(root_dir, person_folder[0])
            sub_path = os.path.join(person_path, mode)
            if not os.path.exists(sub_path):
                continue

            images = [f for f in os.listdir(sub_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            images.sort()  # 为了保证一致性排序

            if mode == 'train':
                # 取全部训练集图像
                for img_name in images:
                    img_path = os.path.join(sub_path, img_name)
                    self.data.append((img_path, label - 1))  # 标签从0开始
            else:  # mode == 'test'
                # 随机选择10张图像
                sampled_imgs = random.sample(images, min(10, len(images)))
                for img_name in sampled_imgs:
                    img_path = os.path.join(sub_path, img_name)
                    self.data.append((img_path, label - 1))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label