import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageEnhance
import torchvision.transforms as transforms
import random


class ImagePreprocessor:
    def __init__(self, target_size=(112, 112)):
        self.target_size = target_size
    
    def preprocess(self, image):
        """
        对输入图像进行预处理
        
        参数:
        - image: PIL Image对象
        
        返回:
        - 预处理后的PIL Image对象
        """
        if not isinstance(image, Image.Image):
            raise ValueError("Input must be a PIL Image")
        
        # 转换为RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 调整图像尺寸
        image = image.resize(self.target_size, Image.Resampling.LANCZOS)
        
        return image


# 自定义变换类
class CustomPreprocess:
    def __init__(self, target_size=(112, 112)):
        self.preprocessor = ImagePreprocessor(target_size)

    def __call__(self, image):
        # 确保输入是PIL图像
        if not isinstance(image, Image.Image):
            image = transforms.ToPILImage()(image)

        image_pil = image.convert('RGB')
        processed_image = self.preprocessor.preprocess(image_pil)

        # 确保返回的是PIL图像
        if isinstance(processed_image, np.ndarray):
            processed_image = Image.fromarray(processed_image)
        elif torch.is_tensor(processed_image):
            processed_image = transforms.ToPILImage()(processed_image)

        return processed_image

