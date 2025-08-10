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

        # Ensure consistent frame sampling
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

# CNN-LSTM Model Definition
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size=256, num_layers=2, num_classes=14, dropout=0.5):
        super(CNNLSTM, self).__init__()
        # Use a deeper ResNet
        resnet = models.resnet34(weights='DEFAULT')
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])

        self.lstm = nn.LSTM(
            input_size=512,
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

        # Process through CNN
        c_out = []
        for t in range(seq_len):
            cnn_out = self.cnn(x[:, t, :, :, :])
            c_out.append(cnn_out.view(batch_size, -1))
        c_out = torch.stack(c_out, dim=1)

        # Process through LSTM
        lstm_out, _ = self.lstm(c_out)

        # Attention mechanism
        attention_weights = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)
        attended_out = torch.sum(attention_weights * lstm_out, dim=1)

        # Final classification
        output = self.fc(attended_out)
        return output

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training Function
def train_model(model, train_loader, val_loader=None, num_epochs=10, device='cuda'):
    print(f"Training on device: {device}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1) # Multiclass loss function
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3
    )
    best_accuracy = 0.0
    patience = 10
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
            outputs = model(videos)
            loss = criterion(outputs, labels)

            loss.backward()
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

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
        if accuracy > best_accuracy:

            best_accuracy = accuracy
            torch.save(model.state_dict(), 'best_model.pth')
            print(f'New best accuracy: {best_accuracy:.4f} - Model saved.')

        if val_loader is not None:
            val_accuracy = evaluate_model(model, val_loader, criterion, device)
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save(model.state_dict(), 'best_model.pth')
                print(f'New best accuracy: {best_accuracy:.4f} - Model saved.')
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f'Early stopping after {patience} epochs without improvement')
                break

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
    print(f'Validation Loss: {avg_loss:.4f}')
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
    # transform = transforms.Compose([
    #     # transforms.Resize((224, 224)),
    #     transforms.RandomHorizontalFlip(),  # Data augmentation
    #     transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    #     transforms.ToTensor(),
    # ])
    transform = transforms.Compose([
        # transforms.RandomResizedCrop((224, 224), scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=15),
        # transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0)),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # Datasets and DataLoaders
    train_dataset = ImageDataset(train_root_dir, transform=transform, sequence_length=16)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True)

    test_dataset = ImageDataset(test_root_dir, transform=transform, sequence_length=16)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, pin_memory=True)

    # Model initialization
    model = CNNLSTM(num_classes=len(train_dataset.classes)).to(device)  # Adjust num_classes based on your dataset

    # Training
    train_model(model, train_loader, num_epochs=85, device=device)

    # Evaluate and report
    evaluate_and_report(model, test_loader, device=device)
    # evaluate_and_report(model, test_loader, device=device)
