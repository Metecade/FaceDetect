import torch
import torch.nn as nn
from torchvision.models import resnet18

# # -------------------- 模型骨干网络 -------------------- #
# class CNNTransformerModel(nn.Module):
#     def __init__(self, embed_dim=512, num_heads=8, num_layers=5, num_classes=10):
#         super().__init__()
#         # CNN backbone (ResNet18)
#         resnet = resnet18(pretrained=True)
#         self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # 去除avgpool和fc
#
#         # Flatten feature map and apply transformer encoder
#         self.conv_proj = nn.Conv2d(512, embed_dim, kernel_size=1)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # Pool + Linear projection
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         self.fc = nn.Linear(embed_dim, num_classes)
#
#     def forward(self, x):
#         x = self.backbone(x)  # [B, 512, H, W]
#         x = self.conv_proj(x)  # [B, C=embed_dim, H, W]
#         B, C, H, W = x.shape
#         x = x.flatten(2).permute(2, 0, 1)  # [HW, B, C]
#         x = self.transformer(x)  # [HW, B, C]
#         x = x.permute(1, 2, 0)  # [B, C, HW]
#         x = self.pool(x).squeeze(-1)  # [B, C]
#         return x, self.fc(x)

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
