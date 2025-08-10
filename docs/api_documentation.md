# API Documentation

## Models Module (`src.models`)

### get_model(model_name, num_classes=14, **kwargs)

Factory function to create model instances.

**Parameters:**
- `model_name` (str): Model architecture name ('cnn_lstm', 'efficientnet', 'resnet3d')
- `num_classes` (int): Number of output classes
- `**kwargs`: Model-specific parameters

**Returns:**
- `torch.nn.Module`: Model instance

**Example:**
```python
from src.models import get_model

model = get_model('cnn_lstm', num_classes=14, hidden_size=256)
```

### CNNLSTM(hidden_size=256, num_layers=2, num_classes=14, dropout=0.5)

CNN-LSTM model for video anomaly detection.

**Parameters:**
- `hidden_size` (int): LSTM hidden dimension
- `num_layers` (int): Number of LSTM layers
- `num_classes` (int): Number of output classes
- `dropout` (float): Dropout rate

### EfficientNetModel(num_classes=14, sequence_length=16, dropout=0.5)

EfficientNet-based model for video classification.

**Parameters:**
- `num_classes` (int): Number of output classes
- `sequence_length` (int): Input sequence length
- `dropout` (float): Dropout rate

### ResNet3DModel(num_classes=14, dropout=0.5)

3D ResNet model for video classification.

**Parameters:**
- `num_classes` (int): Number of output classes
- `dropout` (float): Dropout rate

## Data Processing Module (`src.data_processing`)

### VideoFrameDataset(root_dir, transform=None, sequence_length=16, sampling_strategy='uniform')

Dataset class for loading video frame sequences.

**Parameters:**
- `root_dir` (str): Root directory with class subdirectories
- `transform` (callable): Image transform pipeline
- `sequence_length` (int): Number of frames per sequence
- `sampling_strategy` (str): Frame sampling method ('uniform', 'random')

**Methods:**
- `__len__()`: Returns dataset size
- `__getitem__(idx)`: Returns (frames, label) tuple
- `get_class_distribution()`: Returns class distribution statistics

### get_default_transforms(augment=True)

Returns default image transformation pipeline.

**Parameters:**
- `augment` (bool): Whether to apply data augmentation

**Returns:**
- `torchvision.transforms.Compose`: Transform pipeline

### extract_frames_from_video(video_path, output_dir, frame_interval=1)

Extract frames from video file.

**Parameters:**
- `video_path` (str): Path to video file
- `output_dir` (str): Output directory for frames
- `frame_interval` (int): Frame extraction interval

### load_mat_labels(mat_file_path)

Load labels from .mat file.

**Parameters:**
- `mat_file_path` (str): Path to .mat file

**Returns:**
- `numpy.ndarray`: Label array

### analyze_label_distribution(labels, label_names=None)

Analyze label distribution statistics.

**Parameters:**
- `labels` (array-like): Label array
- `label_names` (list): Optional class names

**Returns:**
- `dict`: Distribution statistics

## Training Module (`src.training`)

### Trainer(model, device, config)

Training pipeline for video anomaly detection models.

**Parameters:**
- `model` (torch.nn.Module): Model to train
- `device` (torch.device): Training device
- `config` (dict): Training configuration

**Methods:**
- `train(train_loader, val_loader=None, save_dir='models')`: Full training loop
- `train_epoch(train_loader)`: Single epoch training
- `validate(val_loader)`: Model validation
- `save_model(path)`: Save model checkpoint
- `load_model(path)`: Load model checkpoint

### evaluate_model(model, test_loader, device, class_names=None)

Evaluate model on test set.

**Parameters:**
- `model` (torch.nn.Module): Model to evaluate
- `test_loader` (DataLoader): Test data loader
- `device` (torch.device): Evaluation device
- `class_names` (list): Optional class names

**Returns:**
- `dict`: Evaluation results including accuracy and classification report

## Configuration

### Training Configuration Keys

```python
config = {
    'num_epochs': 50,           # Number of training epochs
    'learning_rate': 1e-3,      # Learning rate
    'weight_decay': 1e-4,       # Weight decay for regularization
    'optimizer': 'adamw',       # Optimizer name
    'scheduler': 'onecycle',    # LR scheduler name
    'patience': 10,             # Early stopping patience
    'grad_clip': 1.0,           # Gradient clipping norm
    'label_smoothing': 0.1,     # Label smoothing factor
    'steps_per_epoch': 100      # Steps per epoch (auto-calculated)
}
```

## Command Line Interface

### train.py

Main training script.

**Usage:**
```bash
python train.py [OPTIONS]
```

**Key Arguments:**
- `--model`: Model architecture
- `--train_dir`: Training data directory
- `--test_dir`: Test data directory
- `--num_epochs`: Number of epochs
- `--batch_size`: Batch size
- `--learning_rate`: Learning rate
- `--output_dir`: Output directory

### scripts/preprocess_data.py

Data preprocessing utilities.

**Commands:**
- `extract-frames`: Extract frames from videos
- `analyze-labels`: Analyze label distributions
- `validate-dataset`: Validate dataset consistency
- `video-info`: Get video information
- `resize-frames`: Resize frame images

**Usage:**
```bash
python scripts/preprocess_data.py COMMAND [OPTIONS]
```

### scripts/evaluate_model.py

Model evaluation script.

**Usage:**
```bash
python scripts/evaluate_model.py [OPTIONS]
```

**Key Arguments:**
- `--model_path`: Path to model checkpoint
- `--test_dir`: Test data directory
- `--model_type`: Model architecture
- `--save_plots`: Save visualization plots

## Error Handling

### Common Exceptions

- `ValueError`: Invalid configuration or parameters
- `FileNotFoundError`: Missing data files or directories
- `RuntimeError`: CUDA/training related errors
- `KeyError`: Missing configuration keys

### Error Messages

- **"Unknown model: {model_name}"**: Invalid model name in get_model()
- **"CUDA out of memory"**: Insufficient GPU memory, reduce batch size
- **"No label data found in .mat file"**: Invalid or corrupted label file
- **"Dataset validation failed"**: Inconsistent data and label files

## Performance Tips

### Memory Optimization
- Use `pin_memory=True` in DataLoader for GPU training
- Implement gradient checkpointing for large models
- Use mixed precision training with autocast

### Speed Optimization
- Increase `num_workers` in DataLoader
- Use SSD storage for datasets
- Preload data to memory if possible

### Accuracy Optimization
- Use data augmentation during training
- Implement learning rate scheduling
- Apply gradient clipping for stability

## Examples

### Basic Training Example

```python
import torch
from torch.utils.data import DataLoader
from src.models import get_model
from src.data_processing import VideoFrameDataset, get_default_transforms
from src.training import Trainer

# Setup data
transform = get_default_transforms(augment=True)
dataset = VideoFrameDataset('data/train', transform=transform)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# Setup model
model = get_model('cnn_lstm', num_classes=len(dataset.classes))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Setup training
config = {
    'num_epochs': 50,
    'learning_rate': 1e-3,
    'optimizer': 'adamw'
}

trainer = Trainer(model, device, config)
trainer.train(loader)
```

### Evaluation Example

```python
from src.training import evaluate_model

# Load trained model
model = get_model('cnn_lstm', num_classes=14)
checkpoint = torch.load('models/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Evaluate
results = evaluate_model(model, test_loader, device)
print(f"Test Accuracy: {results['accuracy']:.4f}")
```

### Data Analysis Example

```python
from src.data_processing import load_mat_labels, analyze_label_distribution

# Analyze labels
labels = load_mat_labels('data/labels/video01.mat')
distribution = analyze_label_distribution(labels)

for class_name, stats in distribution.items():
    print(f"{class_name}: {stats['count']} samples ({stats['percentage']:.1f}%)")
```
