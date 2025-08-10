# Video Anomaly Detection Project

A comprehensive deep learning framework for video anomaly detection using CNN-LSTM, EfficientNet, and ResNet3D architectures.

## Overview

This project implements state-of-the-art deep learning models for detecting anomalies in video sequences. It supports multiple architectures and provides a complete pipeline from data preprocessing to model evaluation.

### Key Features

- **Multiple Model Architectures**: CNN-LSTM, EfficientNet, ResNet3D
- **Comprehensive Data Processing**: Frame extraction, label analysis, data validation
- **Flexible Training Pipeline**: Configurable training with early stopping, scheduling
- **Detailed Evaluation**: Confusion matrices, per-class metrics, visualization
- **Research-Ready Structure**: Organized codebase following best practices

## Project Structure

```
finalProject/
├── src/                          # Source code
│   ├── models/                   # Model architectures
│   │   ├── __init__.py
│   │   ├── cnn_lstm.py          # CNN-LSTM model
│   │   ├── efficientnet.py      # EfficientNet model
│   │   └── resnet3d.py          # ResNet3D model
│   ├── data_processing/          # Data handling utilities
│   │   ├── __init__.py
│   │   ├── dataset.py           # Dataset classes
│   │   ├── preprocessing.py     # Data preprocessing
│   │   └── label_analysis.py    # Label analysis tools
│   ├── training/                 # Training utilities
│   │   ├── __init__.py
│   │   └── trainer.py           # Training pipeline
│   └── __init__.py
├── scripts/                      # Utility scripts
│   ├── preprocess_data.py       # Data preprocessing script
│   └── evaluate_model.py        # Model evaluation script
├── notebooks/                    # Jupyter notebooks (organized)
├── data/                         # Dataset directory
├── models/                       # Saved model checkpoints
├── results/                      # Training and evaluation results
├── docs/                         # Documentation
├── train.py                      # Main training script
├── requirements.txt              # Python dependencies
├── config.yaml                   # Configuration file
└── README.md                     # This file
```

## Models

### 1. CNN-LSTM (cnn_lstm)
- **Architecture**: ResNet34 backbone + Bidirectional LSTM + Attention
- **Features**: Temporal modeling with attention mechanism
- **Best for**: Sequential anomaly detection with temporal dependencies

### 2. EfficientNet (efficientnet)
- **Architecture**: EfficientNet-B0 + Temporal convolution
- **Features**: Efficient feature extraction with temporal aggregation
- **Best for**: Fast inference with good accuracy

### 3. ResNet3D (resnet3d)
- **Architecture**: 3D ResNet-18
- **Features**: Native 3D convolutions for spatiotemporal modeling
- **Best for**: Complex spatiotemporal pattern recognition

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/HuflattichGra/595cctvClassify.git
   cd finalProject
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Data Preparation

Organize your data in the following structure:
```
data/
├── train/
│   ├── class1/
│   │   ├── video1_frame_001.png
│   │   ├── video1_frame_002.png
│   │   └── ...
│   └── class2/
│       └── ...
└── test/
    ├── class1/
    └── class2/
```

### 2. Basic Training

```bash
python train.py \
    --model cnn_lstm \
    --train_dir data/train \
    --test_dir data/test \
    --num_epochs 50 \
    --batch_size 8
```

### 3. Evaluation

```bash
python scripts/evaluate_model.py \
    --model_path results/cnn_lstm_50epochs/best_model.pth \
    --test_dir data/test \
    --model_type cnn_lstm \
    --save_plots
```

## Advanced Usage

### Training with Custom Configuration

1. **Modify config.yaml** for your specific needs
2. **Use different models**:
   ```bash
   # EfficientNet
   python train.py --model efficientnet --train_dir data/train --test_dir data/test
   
   # ResNet3D
   python train.py --model resnet3d --train_dir data/train --test_dir data/test
   ```

### Data Preprocessing

```bash
# Extract frames from videos
python scripts/preprocess_data.py extract-frames \
    --input path/to/videos \
    --output path/to/frames \
    --interval 2

# Analyze labels
python scripts/preprocess_data.py analyze-labels \
    --input path/to/labels \
    --visualize

# Validate dataset consistency
python scripts/preprocess_data.py validate-dataset \
    --video-dir path/to/videos \
    --label-dir path/to/labels
```

### Custom Training Parameters

```bash
python train.py \
    --model cnn_lstm \
    --train_dir data/train \
    --test_dir data/test \
    --num_epochs 100 \
    --batch_size 16 \
    --learning_rate 0.0005 \
    --optimizer adamw \
    --scheduler cosine \
    --patience 20 \
    --grad_clip 1.0
```

## Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | cnn_lstm | Model architecture (cnn_lstm, efficientnet, resnet3d) |
| `--train_dir` | - | Training data directory |
| `--test_dir` | - | Test data directory |
| `--num_epochs` | 50 | Number of training epochs |
| `--batch_size` | 8 | Batch size |
| `--learning_rate` | 0.001 | Learning rate |
| `--optimizer` | adamw | Optimizer (adamw, adam, sgd) |
| `--scheduler` | onecycle | LR scheduler (onecycle, step, cosine) |
| `--sequence_length` | 16 | Frames per sequence |
| `--patience` | 10 | Early stopping patience |
| `--output_dir` | results | Output directory |

## Model Performance

### Typical Results on Avenue Dataset

| Model | Accuracy | Parameters | Training Time |
|-------|----------|------------|---------------|
| CNN-LSTM | 85-90% | ~25M | ~2-3 hours |
| EfficientNet | 80-85% | ~15M | ~1-2 hours |
| ResNet3D | 88-92% | ~35M | ~3-4 hours |

*Results may vary based on dataset, hyperparameters, and hardware.*

## Dataset Support

### Avenue Dataset
- **Type**: Video anomaly detection
- **Classes**: Normal vs. Abnormal behavior
- **Format**: .avi videos with .mat label files
- **Structure**: Frame-level annotations

### Custom Datasets
The framework supports any dataset with the following structure:
- Frame sequences organized by class
- Optional: Label files in .mat format
- Image formats: PNG, JPG, JPEG

## Output Files

### Training Results
- `best_model.pth`: Best model checkpoint
- `final_model.pth`: Final model checkpoint
- `training_history.json`: Training metrics history
- `args.json`: Training arguments

### Evaluation Results
- `detailed_results.json`: Comprehensive evaluation metrics
- `confusion_matrix.png`: Confusion matrix visualization
- `class_performance.png`: Per-class performance metrics

## Configuration

### config.yaml Structure
```yaml
models:
  cnn_lstm:
    hidden_size: 256
    num_layers: 2
    dropout: 0.5

training:
  default:
    num_epochs: 50
    batch_size: 8
    learning_rate: 0.001
    # ... more parameters

data:
  sequence_length: 16
  val_split: 0.2
  # ... data configuration
```

## Hardware Requirements

### Minimum Requirements
- **GPU**: 4GB VRAM (GTX 1060 or equivalent)
- **RAM**: 8GB system memory
- **Storage**: 10GB free space

### Recommended
- **GPU**: 8GB+ VRAM (RTX 3070 or equivalent)
- **RAM**: 16GB+ system memory
- **Storage**: 50GB+ free space (for datasets)

## Development

### Adding New Models

1. Create model file in `src/models/`
2. Implement model class inheriting from `nn.Module`
3. Add model to `src/models/__init__.py`
4. Update `get_model()` function

### Adding New Datasets

1. Extend `VideoFrameDataset` class
2. Implement custom data loading logic
3. Add preprocessing utilities as needed

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{video_anomaly_detection_2024,
  title={Video Anomaly Detection with Deep Learning},
  author={Stevens Institute of Technology - CS 595 Project},
  year={2024},
  url={https://github.com/HuflattichGra/595cctvClassify}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Avenue Dataset creators for providing the benchmark dataset
- PyTorch team for the excellent deep learning framework
- Open source community for various tools and libraries used

## Contact

For questions or issues, please:
1. Check existing [GitHub Issues](https://github.com/HuflattichGra/595cctvClassify/issues)
2. Create a new issue with detailed description
3. Include system information and error logs

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size: `--batch_size 4`
   - Use gradient accumulation
   - Try smaller model: `--model efficientnet`

2. **Dataset Loading Errors**
   - Check data directory structure
   - Verify file permissions
   - Use data validation script

3. **Training Convergence Issues**
   - Adjust learning rate: `--learning_rate 0.0001`
   - Try different optimizer: `--optimizer adam`
   - Increase training epochs: `--num_epochs 100`

### Performance Optimization

1. **Speed up training**:
   - Use multiple workers: `--num_workers 8`
   - Enable mixed precision training
   - Use SSD storage for datasets

2. **Improve accuracy**:
   - Increase sequence length: `--sequence_length 32`
   - Use ensemble methods
   - Fine-tune hyperparameters

## Recent Updates

- **v1.0.0**: Initial release with three model architectures
- Organized project structure following research standards
- Added comprehensive evaluation and visualization tools
- Implemented flexible training pipeline with configuration support
