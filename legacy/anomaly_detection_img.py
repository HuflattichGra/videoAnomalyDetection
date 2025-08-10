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

# Dataset Class for Image Frames
class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, sequence_length=16):
        self.root_dir = root_dir
        self.transform = transform
        self.sequence_length = sequence_length
        self.classes = sorted(os.listdir(root_dir))  # Class list

        # List of file paths and labels
        self.image_paths = []
        self.labels = []
        for idx, class_name in enumerate(self.classes):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                image_files = sorted([f for f in os.listdir(class_dir) if f.endswith('.png')])
                for i in range(0, len(image_files) - sequence_length + 1, sequence_length):
                    segment = image_files[i:i + sequence_length]
                    segment_paths = [os.path.join(class_dir, img) for img in segment]
                    self.image_paths.append(segment_paths)
                    self.labels.append(idx)  # Use class index as label

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        segment_paths = self.image_paths[idx]
        label = self.labels[idx]

        frames = []
        for img_path in segment_paths:
            image = Image.open(img_path)
            if self.transform:
                image = self.transform(image)
            frames.append(image)

        frames = torch.stack(frames)  # Stack frames into a single tensor
        return frames, label

# CNN-LSTM Model Definition
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size=256, num_layers=2, num_classes=14):  # Adjust num_classes as per your dataset
        super(CNNLSTM, self).__init__()
        resnet = models.resnet18(weights='DEFAULT')
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)  # Output number of classes
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        c_out = [self.cnn(x[:, t, :, :, :]).view(batch_size, -1) for t in range(seq_len)]
        c_out = torch.stack(c_out, dim=1)
        lstm_out, _ = self.lstm(c_out)
        outputs = self.fc(lstm_out[:, -1, :])  # Use output from last time step
        return outputs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择 GPU 或 CPU

# Training Function
def train_model(model, train_loader, val_loader=None, num_epochs=10, device='cuda'):
    print(f"Training on device: {device}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()  # Multiclass loss function
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        all_predictions = []
        all_labels = []
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}')

        for videos, labels in progress_bar:
            # Move data to GPU
            videos, labels = videos.to(device), labels.to(device)
            # print("Data device:", videos.device, labels.device)  # 检查数据是否在 GPU 上

            # Zero gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(videos)
            # print("Output device:", outputs.device)  # 检查输出是否在 GPU 上

            # Loss computation
            loss = criterion(outputs, labels)
            # print("Loss computed on device:", loss.device)  # 检查损失是否在 GPU 上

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

        # Check GPU memory usage
        # print("Allocated memory:", torch.cuda.memory_allocated(device=device) / (1024 ** 2), "MB")
        # print("Reserved memory:", torch.cuda.memory_reserved(device=device) / (1024 ** 2), "MB")

        if val_loader is not None:
            val_loss = evaluate_model(model, val_loader, criterion, device)
            print(f'Validation Loss: {val_loss:.4f}')

# Evaluation Function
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

# Evaluation and Reporting Function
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
    train_root_dir = 'D:/stevens/595/Train'  # Path to training dataset
    test_root_dir = 'D:/stevens/595/test'  # Path to testing dataset

    # Data transforms
    transform = transforms.Compose([
        # transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # Datasets and DataLoaders
    train_dataset = ImageDataset(train_root_dir, transform=transform, sequence_length=16)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True)

    test_dataset = ImageDataset(test_root_dir, transform=transform, sequence_length=16)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, pin_memory=True)

    # Model initialization
    model = CNNLSTM(num_classes=len(train_dataset.classes)).to(device)  # Adjust num_classes based on your dataset

    # Training
    train_model(model, train_loader, num_epochs=50, device=device)

    # Evaluate and report
    evaluate_and_report(model, test_loader, device=device)
    evaluate_and_report(model, test_loader, device=device)
