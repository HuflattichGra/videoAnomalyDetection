import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import classification_report
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

# -------------------------------
# 数据加载器
# -------------------------------

class FrameDataset(Dataset):
    def __init__(self, root_dir, sequence_length=16, transform=None):
        """
        root_dir: 数据根目录，每个子文件夹对应一个类别
        sequence_length: 每个序列的帧数
        transform: 数据增强
        """
        self.root_dir = root_dir
        self.sequence_length = sequence_length
        self.transform = transform
        self.data, self.labels = self._prepare_data()

    def _prepare_data(self):
        data, labels = [], []
        classes = sorted(os.listdir(self.root_dir))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        for cls in classes:
            class_dir = os.path.join(self.root_dir, cls)
            videos = {}
            for file_name in sorted(os.listdir(class_dir)):
                if file_name.endswith('.png'):
                    video_id = '_'.join(file_name.split('_')[:-1])  # 提取视频ID
                    if video_id not in videos:
                        videos[video_id] = []
                    videos[video_id].append(os.path.join(class_dir, file_name))

            for frames in videos.values():
                if len(frames) >= self.sequence_length:
                    data.append(frames)
                    labels.append(self.class_to_idx[cls])

        return data, labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        frame_paths = self.data[idx]
        label = self.labels[idx]

        # 从帧中采样
        if len(frame_paths) > self.sequence_length:
            step = len(frame_paths) // self.sequence_length
            sampled_frames = frame_paths[::step][:self.sequence_length]
        else:
            sampled_frames = frame_paths[:self.sequence_length]

        frames = []
        for frame_path in sampled_frames:
            image = Image.open(frame_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            frames.append(image)

        frames = torch.stack(frames)  # [sequence_length, C, H, W]
        return frames, label

# -------------------------------
# WeightedRandomSampler
# -------------------------------

def get_weighted_sampler(dataset):
    class_counts = np.bincount(dataset.labels)
    class_weights = 1.0 / class_counts
    sample_weights = np.array([class_weights[label] for label in dataset.labels])

    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    return sampler

# -------------------------------
# 多头注意力机制
# -------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads

        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"

        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.fc = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()

        x = x.view(-1, c, h, w)
        cnn_features = self.cnn(x).view(batch_size, seq_len, -1)

        lstm_out, _ = self.lstm(cnn_features)
        attn_out = self.attention(lstm_out)

        context = attn_out.mean(dim=1)
        out = self.fc(context)
        return out, attn_out  # 返回分类结果和注意力权重


class CNNLSTMWithMultiHeadAttention(nn.Module):
    def __init__(self, hidden_size=256, num_layers=1, num_heads=8, num_classes=14, dropout=0.5):
        super(CNNLSTMWithMultiHeadAttention, self).__init__()
        base_model = models.resnet18(pretrained=True)
        self.cnn = nn.Sequential(*list(base_model.children())[:-1])

        self.lstm = nn.LSTM(
            input_size=512, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0
        )

        self.attention = MultiHeadAttention(hidden_size * 2, num_heads)

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()

        x = x.view(-1, c, h, w)
        cnn_features = self.cnn(x).view(batch_size, seq_len, -1)

        lstm_out, _ = self.lstm(cnn_features)
        attn_out = self.attention(lstm_out)

        context = attn_out.mean(dim=1)
        out = self.fc(context)
        return out

# -------------------------------
# 训练与优化
# -------------------------------

def train_model(model, train_loader, val_loader=None, num_epochs=10, device='cuda'):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    for epoch in range(num_epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for frames, labels in train_loader:
            frames, labels = frames.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_accuracy = correct / total
        print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {total_loss:.4f} - Accuracy: {train_accuracy:.4f}")

        if val_loader:
            evaluate_model(model, val_loader, device)
            scheduler.step(train_accuracy)

def evaluate_model(model, test_loader, device='cuda'):
    model.eval()
    correct, total = 0, 0
    all_labels, all_predictions = [], []

    with torch.no_grad():
        for frames, labels in test_loader:
            frames, labels = frames.to(device), labels.to(device)
            outputs, _ = model(frames)  # 如果模型返回注意力权重，保留解包。如果不需要权重，忽略 `_`
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    accuracy = correct / total
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(all_labels, all_predictions, target_names=test_loader.dataset.idx_to_class.values()))

    return accuracy

# -------------------------------
# 注意力可视化函数（可选）
# -------------------------------

def visualize_attention(model, data_loader, device='cuda'):
    model.eval()
    frames, labels = next(iter(data_loader))
    frames = frames.to(device)

    with torch.no_grad():
        outputs, attn_weights = model(frames)
    attn_weights = attn_weights.squeeze(-1).cpu().numpy()  # [batch_size, seq_len]

    batch_size = frames.size(0)

    for i in range(batch_size):
        fig, ax = plt.subplots(1, 1, figsize=(10, 2))
        ax.bar(range(len(attn_weights[i])), attn_weights[i])
        ax.set_xlabel("Frame Index")
        ax.set_ylabel("Attention Weight")
        ax.set_title(f"Sample {i+1} - Attention Visualization")
        plt.show()

# -------------------------------
# 主程序
# -------------------------------

if __name__ == "__main__":
    train_root = "D:/stevens/595/Train"
    test_root = "D:/stevens/595/test"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = FrameDataset(train_root, sequence_length=16, transform=transform)
    test_dataset = FrameDataset(test_root, sequence_length=16, transform=transform)

    train_sampler = get_weighted_sampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=8, sampler=train_sampler, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)

    num_classes = len(train_dataset.class_to_idx)
    model = CNNLSTMWithMultiHeadAttention(num_classes=num_classes)

    train_model(model, train_loader, val_loader=None, num_epochs=1)
    evaluate_model(model, test_loader)
