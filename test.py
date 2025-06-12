import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def test_and_visualize(model, test_loader, device, class_names=None, visualize_num=10):
    model.eval()
    model.to(device)
    softmax = nn.Softmax(dim=1)

    true_ = 0
    false_ = 0

    all_preds = []
    all_probs = []
    all_labels = []
    all_images = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            embeddings, logits = model(imgs)
            probs = softmax(logits)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_images.extend(imgs.cpu().numpy())

    # 打印所有测试图像的预测类别和置信度
    for i, (pred, prob, label) in enumerate(zip(all_preds, all_probs, all_labels)):
        if label == pred:
            true_ += 1
        else:
            false_ += 1
        print(f"[{i+1:03d}] GT: {label}, Pred: {pred}, Probs: {np.round(prob, 3)}")

    print(f"最终的准确率为 ： {true_ / (true_ + false_)}")

    # 可视化前 visualize_num 张图像及其热力图
    for i in range(min(visualize_num, len(all_images)) + 30, min(visualize_num, len(all_images)) + 60, 3):
        img = all_images[i].transpose(1, 2, 0)  # [C,H,W] -> [H,W,C]
        pred = all_preds[i]
        prob = all_probs[i]
        label = all_labels[i]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        # 图像展示
        ax1.imshow(img)
        ax1.set_title(f"GT: {label} | Pred: {pred}\nConf: {prob[pred]:.2f}")
        ax1.axis('off')

        # 热力图展示
        sns.heatmap(np.expand_dims(prob, axis=0), cmap='coolwarm', annot=True,
                    xticklabels=class_names if class_names else list(range(len(prob))),
                    yticklabels=["Confidence"], fmt=".2f", ax=ax2, cbar=False)
        ax2.set_title("Class Probabilities")

        plt.tight_layout()
        plt.show()

