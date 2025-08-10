import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import random
import zipfile


# Dataset class remains the same as before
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

        return torch.stack(frames), label


def load_data_from_local_dirs(train_dir, test_dir, transform, sequence_length=16, train_val_split=[0.8, 0.2]):
    # Check if directories exist
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        raise FileNotFoundError("Training or testing directory not found")

    # Load datasets
    train_dataset = ImageDataset(train_dir, transform=transform, sequence_length=sequence_length)
    test_dataset = ImageDataset(test_dir, transform=transform, sequence_length=sequence_length)

    # Split train dataset into train and validation sets
    total_train_size = len(train_dataset)
    train_size = int(total_train_size * train_val_split[0])
    val_size = total_train_size - train_size

    train_dataset, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    return train_dataset, val_dataset, test_dataset, train_dataset.dataset.classes


def load_data_from_jupyter_home(transform, sequence_length=16, train_val_test_split=[0.7, 0.2, 0.1]):
    jupyter_home = os.path.expanduser("~")
    zip_file_path = os.path.join(jupyter_home, "Test.zip")

    # Create data directory if it doesn't exist
    if not os.path.exists('data/'):
        os.makedirs('data/')

    # Extract zip file if it exists
    if os.path.exists(zip_file_path):
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extractall('data/')
    else:
        raise FileNotFoundError("Test.zip not found in Jupyter home directory")

    data_dir = 'data/'
    classes = sorted(os.listdir(data_dir))

    dataset = ImageDataset(data_dir, transform=transform, sequence_length=sequence_length)

    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(total_size * train_val_test_split[0])
    val_size = int(total_size * train_val_test_split[1])
    test_size = total_size - train_size - val_size

    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    return train_dataset, val_dataset, test_dataset, classes


class MobileNetLSTM(nn.Module):
    def __init__(self, hidden_size=512, num_layers=3, num_classes=14):
        super(MobileNetLSTM, self).__init__()

        # Load MobileNetV2 and remove the last layer
        mobilenet = models.mobilenet_v2(weights='DEFAULT')
        self.features = nn.Sequential(*list(mobilenet.children())[:-1])

        # Add adaptive pooling to ensure fixed size output
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=1280,  # MobileNetV2's output channels
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()

        # Process each frame through CNN
        cnn_output = []
        for t in range(seq_len):
            # Process one frame
            frame = x[:, t, :, :, :]  # (batch_size, C, H, W)
            frame_features = self.features(frame)  # CNN features
            frame_features = self.adaptive_pool(frame_features)  # Pool to fixed size
            frame_features = frame_features.view(batch_size, -1)  # Flatten
            cnn_output.append(frame_features)

        # Stack all frames' features
        cnn_output = torch.stack(cnn_output, dim=1)  # (batch_size, seq_len, features)

        # Process through LSTM
        lstm_out, _ = self.lstm(cnn_output)

        # Use last time step output for classification
        output = self.fc(lstm_out[:, -1, :])
        return output


# Training Function
def train_model(model, train_loader, val_loader=None, num_epochs=20, device='cuda'):
    print(f"Training on device: {device}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()  # Multiclass loss function
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val_accuracy = 0.0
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
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = epoch_loss / len(train_loader)
        train_accuracy = accuracy_score(all_labels, all_predictions)
        print(f'Epoch {epoch + 1}/{num_epochs}:')
        print(f'Training Loss: {avg_train_loss:.4f}, Training Accuracy: {train_accuracy:.4f}')

        if val_loader is not None:
            val_loss, val_accuracy = evaluate_model(model, val_loader, criterion, device)
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(model.state_dict(), 'best_model.pth')
            print(f'Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}')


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
    return avg_loss, accuracy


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


if __name__ == "__main__":
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Define the local train and test directories
    train_dir = "D:/stevens/595/Train"
    test_dir = "D:/stevens/595/test"

    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    try:
        # Load and split the data
        train_dataset, val_dataset, test_dataset, classes = load_data_from_local_dirs(
            train_dir, test_dir,
            transform=transform,
            sequence_length=16,
            train_val_split=[0.8, 0.2]
        )

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

        # Initialize model
        model = MobileNetLSTM(
            hidden_size=512,
            num_layers=3,
            num_classes=len(classes)
        ).to(device)

        # Training parameters
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # Train the model
        train_model(model, train_loader, val_loader, num_epochs=40, device=device)

        # Evaluate final model
        print("\nEvaluating final model...")
        model.load_state_dict(torch.load('best_model.pth'))
        evaluate_and_report(model, test_loader, device=device)

    except Exception as e:
        print(f"An error occurred: {str(e)}")
