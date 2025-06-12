import cv2
import numpy as np
import dlib
import torch
from PIL import Image, ImageFilter, ImageEnhance
from facenet_pytorch import MTCNN
import torchvision.transforms as transforms
import random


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

# 图像预处理类
class ImagePreprocessor:
    def __init__(self, target_size=(112, 112)):
        self.target_size = target_size
        self.mtcnn = MTCNN(
            select_largest=False,
            post_process=False,  # 禁用内部后处理
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.detector = dlib.get_frontal_face_detector()
        # 确保模型文件路径正确
        self.predictor = dlib.shape_predictor('shape_predictor_5_face_landmarks.dat')

        self.detect_false_ = 1e-4
        self.detect_true_ = 1e-4
        self.detect_cnt = 0
        self.extract_false_ = 1e-4
        self.extract_true_ = 1e-4
        self.extract_cnt = 0

    # 预处理类的整体模块进行流程
    def preprocess(self, image):
        image = self.random_augmentations(image)
        # return image.resize(self.target_size, Image.BILINEAR)
        face = self.detect_face(image)

        if face is None:
            # 未检测到人脸，使用原始图像并调整到目标尺寸
            return image.resize(self.target_size, Image.BILINEAR)

        landmarks = self.detect_landmarks(face)
        if landmarks is None:
            # print("2")
            return image.resize(self.target_size, Image.BILINEAR)

        aligned = self.align_face(face, landmarks)
        enhanced = self.enhance_image(aligned)

        # 确保返回的是numpy数组
        if isinstance(enhanced, np.ndarray):
            # 调整到统一尺寸
            enhanced = cv2.resize(enhanced, self.target_size)
            # print("333")
            return enhanced
        else:
            return image.resize(self.target_size, Image.BILINEAR)

    # 数据增强：随机扰动
    def random_augmentations(self, image):
        # 随机水平翻转
        if random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)

        # 随机亮度调整
        enhancer = ImageEnhance.Brightness(image)
        image = enhancer.enhance(random.uniform(0.8, 1.2))

        # 随机模糊处理
        # if random.random() > 0.5:
        #     image = image.filter(ImageFilter.GaussianBlur(radius=1))

        return image

    # 利用mtcnn进行人脸检测
    def detect_face(self, image):
        # 使用MTCNN获取人脸边界框
        boxes, _ = self.mtcnn.detect(image)
        self.detect_cnt += 1

        if boxes is None:
            self.detect_false_ += 1
            if self.detect_cnt % 30 == 0:
                self.detect_cnt = 0
                print(f"人脸检测成功率为 ： {self.detect_true_ / (self.detect_true_ + self.detect_false_)}")
            return None

        # 选择最大人脸并扩展边界
        box = boxes[0]
        expansion = 0.2  # 扩展20%边界
        w = box[2] - box[0]
        h = box[3] - box[1]
        new_box = [
            max(0, box[0] - w * expansion / 2),
            max(0, box[1] - h * expansion / 2),
            min(image.width, box[2] + w * expansion / 2),
            min(image.height, box[3] + h * expansion / 2)
        ]
        face = image.crop(new_box)

        self.detect_true_ += 1
        if self.detect_cnt % 30 == 0:
            self.detect_cnt = 0
            print(f"人脸检测成功率为 ： {self.detect_true_ / (self.detect_true_ + self.detect_false_)}")

        return face

    # 利用dlib进行人脸关键点检测
    def detect_landmarks(self, image):
        img_cv = np.array(image)
        img_gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
        # dets = self.detector(img_gray)
        self.extract_cnt += 1

        # if len(dets) == 0:
        #     return None

        # 提取出五个关键点（左眼，右眼，鼻子，左嘴角，右嘴角）
        # shape = self.predictor(img_gray, dets[0])
        rect = dlib.rectangle(0, 0, img_gray.shape[1], img_gray.shape[0])
        shape = self.predictor(img_gray, rect)
        landmarks = [(shape.part(i).x, shape.part(i).y) for i in range(5)]
        # print(landmarks)

        # 关键点不存在的情况
        if any(p is None for p in landmarks):
            self.extract_false_ += 1
            if self.extract_cnt % 30 == 0:
                self.extract_cnt = 0
                print(f"关键点提取成功率为 ： {self.extract_true_ / (self.extract_true_ + self.extract_false_)}")

            return None

        self.extract_true_ += 1
        if self.extract_cnt % 30 == 0:
            self.extract_cnt = 0
            print(f"关键点提取成功率为 ： {self.extract_true_ / (self.extract_true_ + self.extract_false_)}")

        return np.array(landmarks, dtype=np.float32)

    def align_face(self, image, landmarks):
        # 初始化标准关键点
        ref = np.array([
            [30.2946, 51.6963], [65.5318, 51.5014],
            [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]
        ], dtype=np.float32)
        if landmarks.shape != ref.shape:
            return image

        # 利用仿射变换进行关键点对齐
        tfm = cv2.estimateAffinePartial2D(landmarks, ref, method=cv2.LMEDS)[0]
        aligned = cv2.warpAffine(np.array(image), tfm, (96, 112))
        return Image.fromarray(aligned)

    def enhance_image(self, image):
        # 将PIL图像转换为OpenCV格式 (BGR)
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # 转换为YUV色彩空间进行直方图均衡化
        img_yuv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])

        # 转换回BGR
        img_eq = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

        # 去噪处理
        # img_denoised = cv2.fastNlMeansDenoisingColored(img_eq, None, 10, 10, 7, 21)

        # 转换为RGB格式返回
        return cv2.cvtColor(img_eq, cv2.COLOR_BGR2RGB)  # 返回numpy数组
