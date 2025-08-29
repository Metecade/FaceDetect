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
