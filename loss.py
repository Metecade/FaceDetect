import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- 交叉熵损失包装器 -------------------- #
class CrossEntropyLossWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, embeddings, labels):
        """
        由于原模型输出为 (embedding, logits)，这里只接 logits 即可
        """
        logits = embeddings  # 此处 embeddings 实为 logits，由 train.py 调整而来
        return self.loss_fn(logits, labels)

# # -------------------- 自适应融合损失函数 -------------------- #
# class AdaptiveFaceLoss(nn.Module):
#     def __init__(self, num_classes, embedding_size, margins=[0.5, 0.35, 1.35], scale=30.0):
#         super().__init__()
#         self.margins = nn.Parameter(torch.tensor(margins))
#         self.scale = scale
#         self.classifier = nn.Linear(embedding_size, num_classes, bias=False)
#         self.adaptive_weights = nn.Parameter(torch.ones(3))
#         self.eps = 1e-6
#
#     def forward(self, embeddings, labels):
#         weights = torch.softmax(self.adaptive_weights, dim=0)
#
#         embeddings_norm = F.normalize(embeddings)
#         weights_norm = F.normalize(self.classifier.weight)
#
#         cosine = torch.mm(embeddings_norm, weights_norm.t())
#         theta = torch.acos(torch.clamp(cosine, -1 + self.eps, 1 - self.eps))
#
#         one_hot = torch.zeros_like(cosine)
#         one_hot.scatter_(1, labels.view(-1, 1), 1.0)
#
#         # ArcFace
#         margin_cosine1 = torch.cos(theta + self.margins[0])
#         arcface_logits = self.scale * (one_hot * margin_cosine1 + (1 - one_hot) * cosine)
#         loss_arc = F.cross_entropy(arcface_logits, labels)
#
#         # CosFace
#         margin_cosine2 = cosine - self.margins[1]
#         cosface_logits = self.scale * (one_hot * margin_cosine2 + (1 - one_hot) * cosine)
#         loss_cos = F.cross_entropy(cosface_logits, labels)
#
#         # SphereFace
#         sphereface_logits = self.scale * (one_hot * torch.cos(self.margins[2] * theta) + (1 - one_hot) * cosine)
#         loss_sphere = F.cross_entropy(sphereface_logits, labels)
#
#         # 自适应融合
#         losses = torch.stack([loss_arc, loss_cos, loss_sphere])
#         total_loss = torch.sum(weights * losses)
#
#         # 自适应更新（防梯度爆炸）
#         with torch.no_grad():
#             self.adaptive_weights.data += 0.01 * losses.detach()
#
#         return total_loss