# Imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import random

# Dataset Class for Image Frames
class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, sequence_length=16):
        self.root_dir = root_dir
        self.transform = transform
        self.sequence_length = sequence_length
        self.classes = sorted(os.listdir(root_dir))  # Class list

        self.video_frames = []
        self.labels = []
        self.class_counts = [0] * len(self.classes)  # 用于统计每个类别的样本数量

        for idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                videos = {}
                for file_name in sorted(os.listdir(class_dir)):
                    if file_name.endswith('.png'):
                        video_id = file_name.split('_')[0]
                        if video_id not in videos:
                            videos[video_id] = []
                        videos[video_id].append(os.path.join(class_dir, file_name))

                for video_id, frames in videos.items():
                    sampled_frames = frames[::2]
                    if len(sampled_frames) >= self.sequence_length:
                        self.video_frames.append(sampled_frames)
                        self.labels.append(idx)
                        self.class_counts[idx] += 1  # 更新类别样本计数

    def __len__(self):
        return len(self.video_frames)

    def __getitem__(self, idx):
        frames_paths = self.video_frames[idx]
        label = self.labels[idx]

        start_idx = random.randint(0, len(frames_paths) - self.sequence_length)
        selected_frames = frames_paths[start_idx:start_idx + self.sequence_length]

        frames = []
        for img_path in selected_frames:
            image = Image.open(img_path)
            if self.transform:
                image = self.transform(image)
            frames.append(image)

        frames = torch.stack(frames)  # Stack frames into a single tensor
        return frames, label


# 计算类别权重
def calculate_class_weights(dataset):
    # 获取类别样本数量
    class_counts = dataset.class_counts
    # 使用类别样本数量的倒数作为权重
    total_count = sum(class_counts)
    class_weights = [total_count / count if count > 0 else 0 for count in class_counts]
    return torch.tensor(class_weights, dtype=torch.float32)


# CNN-LSTM Model Definition
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size=256, num_layers=2, num_classes=14):  # Adjust num_classes as per your dataset
        super(CNNLSTM, self).__init__()
        resnet = models.resnet34(weights='DEFAULT')
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)  # Output number of classes
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        c_out = [self.cnn(x[:, t, :, :, :]).view(batch_size, -1) for t in range(seq_len)]
        c_out = torch.stack(c_out, dim=1)
        lstm_out, _ = self.lstm(c_out)
        outputs = self.fc(lstm_out[:, -1, :])  # Use output from last time step
        return outputs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Training Function
def train_model(model, train_loader, class_weights, val_loader=None, num_epochs=10, device='cuda'):
    print(f"Training on device: {device}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))  # 使用计算的类别权重
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    best_accuracy = 0.0

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        all_predictions = []
        all_labels = []
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}')

        for videos, labels in progress_bar:
            # Move data to GPU
            videos, labels = videos.to(device), labels.to(device)

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(videos)

            # Loss computation
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = epoch_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)

        print(f'Epoch {epoch + 1}/{num_epochs}:')
        print(f'Training Loss: {avg_train_loss:.4f}, Training Accuracy: {accuracy:.4f}')

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), 'best_model.pth')
            print(f'New best accuracy: {best_accuracy:.4f} - Model saved.')

        if val_loader is not None:
            val_loss = evaluate_model(model, val_loader, criterion, device)
            print(f'Validation Loss: {val_loss:.4f}')

def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_labels, all_predictions)
    print(f'Validation Accuracy: {accuracy:.4f}')
    return avg_loss
def evaluate_and_report(model, test_loader, device):
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for videos, labels in test_loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=test_loader.dataset.classes))
# Main Script
if __name__ == "__main__":
    # Paths for the dataset
    train_root_dir = 'D:/stevens/595/Train'
    test_root_dir = 'D:/stevens/595/test'

    # Data transforms
    transform = transforms.Compose([
        # transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0)),  # 随机裁剪到指定大小并缩放
        transforms.RandomHorizontalFlip(),  # 随机水平翻转
        transforms.RandomRotation(degrees=15),  # 随机旋转 -15 到 +15 度
        # transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),  # 调整亮度、对比度、饱和度、色调
        transforms.RandomGrayscale(p=0.1),  # 以 10% 概率将图像转换为灰度
        # transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0)),  # 高斯模糊
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 随机平移
        transforms.ToTensor(),  # 转换为张量
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
    ])

    # Datasets and DataLoaders
    train_dataset = ImageDataset(train_root_dir, transform=transform, sequence_length=16)
    test_dataset = ImageDataset(test_root_dir, transform=transform, sequence_length=16)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, pin_memory=True)

    # 计算类别权重
    class_weights = calculate_class_weights(train_dataset)

    # Model initialization
    model = CNNLSTM(num_classes=len(train_dataset.classes)).to(device)

    # Training
    train_model(model, train_loader, class_weights=class_weights, num_epochs=50, device=device)

    # Evaluate and report
    evaluate_and_report(model, test_loader, device=device)
