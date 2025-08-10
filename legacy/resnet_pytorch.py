import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# Dataset Preprocessing and Augmentation
def preprocess_data(data_dir, input_size=(224, 224), batch_size=32):
    """
    Preprocess and augment dataset using PyTorch transforms.
    """
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load dataset
    dataset = datasets.ImageFolder(data_dir, transform=transform)

    # Create data loaders
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    return data_loader, len(dataset.classes)

# Model Definition
def create_resnet_model(num_classes):
    """
    Create a ResNet model for classification.
    """
    model = models.resnet18(pretrained=True)  # Faster ResNet variant
    for param in model.parameters():
        param.requires_grad = False  # Freeze pre-trained layers

    # Replace the classifier
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )
    return model

# Training Function
def train_model(model, train_loader, device, epochs=10, learning_rate=1e-3):
    """
    Train the ResNet model.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        accuracy = correct / total
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {total_loss:.4f} - Accuracy: {accuracy:.4f}")

# Evaluation Function
def evaluate_model(model, data_loader, device):
    """
    Evaluate the ResNet model.
    """
    model.eval()
    correct, total = 0, 0
    all_labels, all_predictions = [], []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    accuracy = correct / total
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(all_labels, all_predictions))

# Main Function
if __name__ == "__main__":
    # Set up paths and device
    train_dir = "D:/stevens/595/Train"  # Update this path
    test_dir = "D:/stevens/595/test"    # Update this path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Preprocess data
    train_loader, num_classes = preprocess_data(train_dir)
    test_loader, _ = preprocess_data(test_dir)

    # Initialize and train the model
    model = create_resnet_model(num_classes)
    train_model(model, train_loader, device)

    # Evaluate the model
    evaluate_model(model, test_loader, device)