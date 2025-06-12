import torch
import matplotlib.pyplot as plt
from tqdm import tqdm  # 导入 tqdm

# -------------------- 训练函数 -------------------- #
def train_model(model, train_loader, criterion, optimizer, device, epochs=10):
    model.to(device)
    criterion.to(device)
    history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        batch_iterator = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch")

        for imgs, labels in batch_iterator:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            _, logits = model(imgs)  # 使用 logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_iterator.set_postfix({"Loss": f"{loss.item():.4f}"})
            history.append(loss.item())

        avg_loss = epoch_loss / len(train_loader)
        # history.append(avg_loss)
        print(f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f}")

    plt.plot(history, label='Loss')
    plt.xlabel('batch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid()
    plt.show()

    torch.save(model.state_dict(), 'module/cnn_model.pth')
    print("模型已保存为 cnn_model.pth")

# # -------------------- 训练函数 -------------------- #
# def train_model(model, train_loader, criterion, optimizer, device, epochs=10):
#     model.to(device)
#     criterion.to(device)
#     history = []
#
#     for epoch in range(epochs):
#         model.train()
#         epoch_loss = 0
#
#         # 使用 tqdm 包裹 train_loader，添加进度条
#         batch_iterator = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch")
#
#         for batch in batch_iterator:
#             imgs, labels = batch
#             imgs, labels = imgs.to(device), labels.to(device)
#
#             optimizer.zero_grad()
#             embeddings, logits = model(imgs)
#             loss = criterion(embeddings, labels)
#             loss.backward()
#             optimizer.step()
#
#             epoch_loss += loss.item()
#
#             # 更新进度条描述信息
#             batch_iterator.set_postfix({"Loss": f"{loss.item():.4f}"})
#
#         avg_loss = epoch_loss / len(train_loader)
#         history.append(avg_loss)
#         print(f"Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f}")
#
#     # 绘制损失曲线
#     plt.plot(history, label='Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.title('Training Loss')
#     plt.legend()
#     plt.grid()
#     plt.show()
#
#     # 保存模型
#     torch.save(model.state_dict(), 'cnn_transformer_model.pth')
#     print("模型已保存为 cnn_transformer_model.pth")



#
# # -------------------- 训练函数 -------------------- #
# def train_model(model, train_loader, criterion, optimizer, device, epochs=10):
#     model.to(device)
#     criterion.to(device)
#     history = []
#
#     for epoch in range(epochs):
#         model.train()
#         epoch_loss = 0
#
#         for batch in train_loader:
#             imgs, labels = batch
#             imgs, labels = imgs.to(device), labels.to(device)
#
#             optimizer.zero_grad()
#             embeddings, logits = model(imgs)
#             loss = criterion(embeddings, labels)
#             loss.backward()
#             optimizer.step()
#
#             epoch_loss += loss.item()
#
#         avg_loss = epoch_loss / len(train_loader)
#         history.append(avg_loss)
#         print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")
#
#     # 绘制损失曲线
#     plt.plot(history, label='Loss')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.title('Training Loss')
#     plt.legend()
#     plt.grid()
#     plt.show()
#
#     # 保存模型
#     torch.save(model.state_dict(), 'cnn_transformer_model.pth')
#     print("模型已保存为 cnn_transformer_model.pth")