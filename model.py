import torch
import torch.nn as nn
from torchvision.models import resnet18

# -------------------- 纯CNN模型 -------------------- #
class CNNModel(nn.Module):
    def __init__(self, num_classes=10, feature_dim=512):
        super().__init__()
        # 使用 ResNet18 作为特征提取器
        resnet = resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # 去掉 avgpool 和 fc

        # 池化层 + 全连接层
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # 输出 [B, 512, 1, 1]
        self.embedding = nn.Linear(512, feature_dim)     # 生成嵌入特征向量
        self.classifier = nn.Linear(feature_dim, num_classes)  # 最终分类

    def forward(self, x):
        x = self.backbone(x)                  # [B, 512, H, W]
        x = self.global_pool(x)               # [B, 512, 1, 1]
        x = x.view(x.size(0), -1)             # [B, 512]
        feat = self.embedding(x)              # [B, feature_dim]
        out = self.classifier(feat)           # [B, num_classes]
        return feat, out                      # 返回特征向量和分类结果
