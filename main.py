import torch
import torchvision.transforms as transforms
from torch.utils.hipify.hipify_python import preprocessor
from preprocess import CustomPreprocess
from dataset import HumanDataset
from model import CNNModel
from loss import CrossEntropyLossWrapper
from train import train_model
from test import test_and_visualize


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
    root_dir = "db"
    batch_size = 32
    num_classes = 10
    epochs = 1

    # cpu跑的话尺寸设小一点
    image_transform = transforms.Compose([
        # transforms.Resize((112, 92)),
        CustomPreprocess(target_size=(112, 112)),  # 统一输出尺寸
        transforms.ToTensor()
    ])

    train_dataset = HumanDataset(root_dir=root_dir, mode='train', transform=image_transform)
    test_dataset = HumanDataset(root_dir=root_dir, mode='test', transform=image_transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    model = CNNModel(num_classes=num_classes, feature_dim=512)
    loss_fn = CrossEntropyLossWrapper()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train_model(model, train_loader, loss_fn, optimizer, device, epochs=epochs)
    test_and_visualize(model, test_loader, device)

if __name__ == '__main__':
    main()