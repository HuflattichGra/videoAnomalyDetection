# Imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.video import r3d_18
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

        frames = torch.stack(frames).permute(1, 0, 2, 3)  # Stack frames into a single tensor
        return frames, label

# 3D CNN Model Definition
class ResNet3D(nn.Module):
    def __init__(self, num_classes=14):  # Adjust num_classes based on your dataset
        super(ResNet3D, self).__init__()
        self.resnet3d = r3d_18(pretrained=True)
        self.resnet3d.fc = nn.Linear(self.resnet3d.fc.in_features, num_classes)

    def forward(self, x):
        # Expecting input shape to be [batch_size, channels, depth, height, width]
        return self.resnet3d(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        # transforms.Resize((112, 112)),  # Smaller size to fit in GPU memory
        transforms.ToTensor(),
    ])

    # Datasets and DataLoaders
    train_dataset = ImageDataset(train_root_dir, transform=transform, sequence_length=16)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, pin_memory=True)

    test_dataset = ImageDataset(test_root_dir, transform=transform, sequence_length=16)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, pin_memory=True)

    # Model initialization
    model = ResNet3D(num_classes=len(train_dataset.classes)).to(device)

    # Training
    train_model(model, train_loader, num_epochs=100, device=device)

    # Evaluate and report
    evaluate_and_report(model, test_loader, device=device)
