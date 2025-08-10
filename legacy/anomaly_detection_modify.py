import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, SubsetRandomSampler
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import KFold
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.nn import TransformerEncoder, TransformerEncoderLayer

# Dataset Class for Image Frames
class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, sequence_length=16):
        self.root_dir = root_dir
        self.transform = transform
        self.sequence_length = sequence_length
        self.classes = sorted(os.listdir(root_dir))

        self.video_frames = []
        self.labels = []
        self.class_counts = {class_name: 0 for class_name in self.classes}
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
                        self.class_counts[class_name] += 1

    def __len__(self):
        return len(self.video_frames)

    def __getitem__(self, idx):
        frames_paths = self.video_frames[idx]
        label = self.labels[idx]
        if len(frames_paths) > self.sequence_length:
            step = len(frames_paths) // self.sequence_length
            selected_frames = frames_paths[::step][:self.sequence_length]
        else:
            selected_frames = frames_paths[:self.sequence_length]
        frames = []
        for img_path in selected_frames:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            frames.append(image)
        frames = torch.stack(frames)
        return frames, label


# Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss()(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss


# CNN-LSTM Model with Attention
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size=256, num_layers=2, num_classes=14, dropout=0.5):
        super(CNNLSTM, self).__init__()
        efficientnet = models.efficientnet_b0(weights='DEFAULT')
        self.cnn = nn.Sequential(*list(efficientnet.children())[:-1])

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        c_out = []
        for t in range(seq_len):
            cnn_out = self.cnn(x[:, t, :, :, :])
            c_out.append(cnn_out.view(batch_size, -1))
        c_out = torch.stack(c_out, dim=1)
        lstm_out, _ = self.lstm(c_out)

        attention_weights = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)
        attended_out = torch.sum(attention_weights * lstm_out, dim=1)

        output = self.fc(attended_out)
        return output

from torch.nn import Transformer


# class CNNTransformer(nn.Module):
#     def __init__(self, hidden_size=256, num_classes=14, num_layers=4, nhead=8, dropout=0.1):
#         super(CNNTransformer, self).__init__()
#         # EfficientNet for feature extraction
#         efficientnet = models.efficientnet_b0(weights='DEFAULT')
#         self.cnn = nn.Sequential(*list(efficientnet.children())[:-1])
#
#         # Transformer Encoder
#         encoder_layer = TransformerEncoderLayer(
#             d_model=1280,  # Feature size from EfficientNet
#             nhead=nhead,
#             dim_feedforward=hidden_size * 4,
#             dropout=dropout,
#             activation='relu'
#         )
#         self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # Fully connected layer for classification
#         self.fc = nn.Linear(1280, num_classes)
#
#     def forward(self, x):
#         # x shape: [batch_size, seq_len, C, H, W]
#         batch_size, seq_len, c, h, w = x.size()
#
#         # Extract features for each frame using CNN
#         cnn_features = []
#         for t in range(seq_len):
#             cnn_out = self.cnn(x[:, t, :, :, :])
#             cnn_features.append(cnn_out.view(batch_size, -1))  # Flatten
#         cnn_features = torch.stack(cnn_features, dim=1)  # [batch_size, seq_len, feature_size]
#
#         # Pass features through Transformer Encoder
#         transformer_out = self.transformer(cnn_features)  # [batch_size, seq_len, feature_size]
#
#         # Classification using the last time step
#         output = self.fc(transformer_out[:, -1, :])  # [batch_size, num_classes]
#         return output

# Training Function
def train_model(model, train_loader, val_loader=None, num_epochs=10, device='cuda'):
    print(f"Training on device: {device}")
    model = model.to(device)
    criterion = FocalLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
    scaler = torch.cuda.amp.GradScaler()

    best_accuracy = 0.0
    patience = 5
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        all_predictions = []
        all_labels = []

        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}')

        for videos, labels in progress_bar:
            videos, labels = videos.to(device), labels.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(videos)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        accuracy = accuracy_score(all_labels, all_predictions)
        print(f'Epoch {epoch + 1}/{num_epochs} - Loss: {epoch_loss:.4f} - Accuracy: {accuracy:.4f}')

        scheduler.step(accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), 'best_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping")
                break


# K-Fold Cross Validation
def k_fold_cross_validation(model_class, dataset, k=5, num_epochs=10, batch_size=32, device='cuda'):
    kfold = KFold(n_splits=k, shuffle=True)
    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        print(f"Fold {fold + 1}/{k}")
        train_sampler = SubsetRandomSampler(train_idx)
        val_sampler = SubsetRandomSampler(val_idx)

        train_loader = DataLoader(dataset, sampler=train_sampler, batch_size=batch_size, pin_memory=True)
        val_loader = DataLoader(dataset, sampler=val_sampler, batch_size=batch_size, pin_memory=True)

        model = model_class()
        train_model(model, train_loader, val_loader, num_epochs=num_epochs, device=device)


# Visualization
def plot_confusion_matrix(model, loader, device):
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=loader.dataset.classes)
    disp.plot(cmap=plt.cm.Blues)
    plt.show()
# 测试集验证函数
def evaluate_test_set(model, loader, device):
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 生成分类报告和混淆矩阵
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=loader.dataset.classes))

    cm = confusion_matrix(all_labels, all_predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=loader.dataset.classes)
    disp.plot(cmap=plt.cm.Blues)
    plt.show()


# Main Script
if __name__ == "__main__":
    train_root_dir = 'D:/stevens/595/Train'
    test_root_dir = 'D:/stevens/595/Test'

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=15),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0)),
        transforms.ToTensor(),
    ])

    # 加载训练数据集
    train_dataset = ImageDataset(train_root_dir, transform=transform, sequence_length=16)
    class_counts = train_dataset.class_counts
    total_samples = sum(class_counts.values())
    weights = [total_samples / class_counts[cls] for cls in train_dataset.classes]
    sample_weights = [weights[label] for label in train_dataset.labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_dataset, sampler=sampler, batch_size=32, pin_memory=True)

    # 加载测试数据集
    test_dataset = ImageDataset(test_root_dir, transform=transform, sequence_length=16)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, pin_memory=True)

    # 执行 k-fold 交叉验证
    model_class = CNNLSTM
    k_fold_cross_validation(model_class, train_dataset, k=3, num_epochs=70)

    # 加载最优模型进行测试集评估
    device = 'cuda'
    best_model = CNNLSTM(num_classes=len(train_dataset.classes))
    best_model = CNNLSTM(num_classes=len(train_dataset.classes))
    best_model.load_state_dict(torch.load('best_model.pth', map_location=device, weights_only=True))
    best_model = best_model.to(device='cuda')
    evaluate_test_set(best_model, test_loader, device='cuda')

