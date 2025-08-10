# type: ignore

# Imports
import torch
print(torch.cuda.is_available())
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
from scipy.io import loadmat
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import random
print(cv2.__version__)
# Dataset Class
def check_label_distribution(data_loader, dataset_name=""):
    all_labels = []
    for _, labels in data_loader:
        all_labels.extend(labels.numpy())  # 收集所有标签

    all_labels = np.array(all_labels).flatten()  # 展平成一维数组
    unique_labels, counts = np.unique(all_labels, return_counts=True)
    label_distribution = dict(zip(unique_labels, counts))

    print(f"{dataset_name} label:")
    for label, count in label_distribution.items():
        print(f"label {int(label)}: {count} samples")
    print()

class VideoDataset(Dataset):
    def __init__(self, video_dir, label_dir, transform=None, is_training=True, sequence_length=16):
        self.video_dir = video_dir
        self.label_dir = label_dir
        self.transform = transform
        self.is_training = is_training
        self.sequence_length = sequence_length
        
        # List all video files
        self.video_files = [f for f in os.listdir(video_dir) if f.endswith('.avi')]
        self.video_files.sort()
        
        # Store video segments information
        self.segments = []
        for video_idx, video_file in enumerate(self.video_files):
            video_path = os.path.join(video_dir, video_file)
            num_frames = self.get_video_length(video_path)
            num_segments = max(1, (num_frames - self.sequence_length) // (self.sequence_length // 2) + 1)
            for seg_idx in range(num_segments):
                self.segments.append((video_idx, seg_idx))
    
    def get_video_length(self, video_path):
        cap = cv2.VideoCapture(video_path)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return length
    
    def load_video_segment(self, video_path, start_frame, num_frames):
        frames = []
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        for _ in range(num_frames):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if self.transform:
                frame = self.transform(Image.fromarray(frame))
            frames.append(frame)
        
        cap.release()
        
        while len(frames) < num_frames:
            frames.append(torch.zeros_like(frames[0]) if frames else torch.zeros(3, 224, 224))
            
        return torch.stack(frames)
    
    def load_labels(self, video_name, start_idx, length):
        label_file = os.path.join(self.label_dir, video_name.replace('.avi', '.mat'))
        if os.path.exists(label_file):
            labels = loadmat(label_file)['vol'].squeeze()
            end_idx = min(start_idx + length, len(labels))
            actual_labels = labels[start_idx:end_idx]
            if len(actual_labels) < length:
                padding = np.zeros(length - len(actual_labels))
                actual_labels = np.concatenate([actual_labels, padding])
            return actual_labels
        return np.zeros(length)
    
    def __len__(self):
        return len(self.segments)
    
    def __getitem__(self, idx):
        video_idx, seg_idx = self.segments[idx]
        video_file = self.video_files[video_idx]
        video_path = os.path.join(self.video_dir, video_file)
        
        start_frame = seg_idx * (self.sequence_length // 2)
        frames = self.load_video_segment(video_path, start_frame, self.sequence_length)
        
        if self.is_training:
            labels = torch.zeros(self.sequence_length)  # All normal in training
        else:
            labels = torch.from_numpy(self.load_labels(video_file, start_frame, self.sequence_length)).float()
        
        return frames, labels

# Model Definition
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size=256, num_layers=2):
        super(CNNLSTM, self).__init__()
        resnet = models.resnet18(weights='DEFAULT')
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        c_out = [self.cnn(x[:, t, :, :, :]).view(batch_size, -1) for t in range(seq_len)]
        c_out = torch.stack(c_out, dim=1)
        lstm_out, _ = self.lstm(c_out)
        outputs = self.fc(lstm_out)
        return outputs.squeeze(-1)

# Model Training Function
def train_model(model, train_loader, val_loader=None, num_epochs=10, device='gpu'):
    print(f"Training on device: {device}")
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        all_predictions = []
        all_labels = []
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for videos, labels in progress_bar:
            videos, labels = videos.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            all_predictions.extend(outputs.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = epoch_loss / len(train_loader)
        binary_preds = (np.array(all_predictions) > 0.5).astype(int)
        accuracy = accuracy_score(all_labels, binary_preds)

        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Training Loss: {avg_train_loss:.4f}, Training Accuracy: {accuracy:.4f}')

        if val_loader is not None:
            val_loss = evaluate_model(model, val_loader, criterion, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), 'best_model.pth')

# Evaluate Model Function
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

    return total_loss / len(loader)

# Function to evaluate and report
def evaluate_and_report(model, test_loader, device):
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for videos, labels in test_loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            predictions = (outputs > 0.2).float().cpu().numpy()  # Apply threshold for binary classification
            all_predictions.extend(predictions)
            all_labels.extend(labels.cpu().numpy())

    # Flatten lists
    all_predictions = np.array(all_predictions).flatten()
    all_labels = np.array(all_labels).flatten()
    unique_labels = np.unique(all_labels)
    print("label in testing dataset:", unique_labels)
    target_names = ['Normal', 'Anomaly']
    labels = [0, 1]
    if len(unique_labels) == 1:
        # 如果测试集中只有一个类别
        print("Only one label in dataset!")
        target_names = [target_names[unique_labels[0]]]
        labels = [unique_labels[0]]

        # 使用指定的标签生成分类报告
    print("\nclassification report：")
    print(classification_report(
        all_labels,
        all_predictions,
        target_names=target_names,
        labels=labels,
        zero_division=0
    ))
    # # Calculate and display classification report
    # print("\nClassification Report:")
    # print(classification_report(all_labels, all_predictions, target_names=['Normal', 'Anomaly'], zero_division=0))

# Function to display test video and labels
def display_test_video_and_label(video_path, model, device, sequence_length, transform):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < sequence_length:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if transform:
            frame = transform(Image.fromarray(frame))
        frames.append(frame)

    cap.release()

    while len(frames) < sequence_length:
        frames.append(torch.zeros_like(frames[0]))

    video_tensor = torch.stack(frames).unsqueeze(0).to(device)  # Add batch dimension
    model.eval()

    with torch.no_grad():
        output = model(video_tensor)
        prediction = (output > 0.5).float().cpu().numpy()

    print(f'Predicted class: {"Anomaly" if prediction[0] == 1 else "Normal"}')

    # Display the video frames
    for frame in frames:
        plt.imshow(frame.permute(1, 2, 0).cpu())
        plt.axis('off')
        plt.show()

# Main script
if __name__ == "__main__":
    # Paths for the dataset
    train_video_dir = r'D:\stevens\595\Avenue Dataset\training_videos'  # Path to training videos (only normal)
    train_label_dir = r'D:\stevens\595\Avenue Dataset\training_vol'   # Path to the training labels (mat files)
    test_video_dir = r'D:\stevens\595\Avenue Dataset\testing_videos'     # Path to test videos (normal and anomalies)
    test_label_dir = r'D:\stevens\595\Avenue Dataset\testing_vol'      # Path to the testing labels (mat files)

    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    # Datasets and DataLoaders
    train_dataset = VideoDataset(train_video_dir, train_label_dir, transform=transform, is_training=True)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

    test_dataset = VideoDataset(test_video_dir, test_label_dir, transform=transform, is_training=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    check_label_distribution(train_loader, dataset_name="training dataset")

    # 检查测试集标签分布
    check_label_distribution(test_loader, dataset_name="testing dataset")
    # Model initialization
    model = CNNLSTM()

    # Training
    train_model(model, train_loader, num_epochs=3, device='cuda:0')

    # Evaluate and report
    evaluate_and_report(model, test_loader, device='cuda:0')

    # Randomly select a video from the test set to display
    test_video_files = [f for f in os.listdir(test_video_dir) if f.endswith('.avi')]
    random_video_file = random.choice(test_video_files)
    random_video_path = os.path.join(test_video_dir, random_video_file)
    
    print(f"Displaying video: {random_video_file}")
    display_test_video_and_label(random_video_path, model, device='cuda:0' , sequence_length=16, transform=transform)