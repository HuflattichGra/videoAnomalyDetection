"""
Main training script for video anomaly detection models.

This script provides a unified interface for training different models
on video anomaly detection datasets.
"""

import argparse
import os
import json
import torch
from torch.utils.data import DataLoader, random_split

from src.models import get_model
from src.data_processing import VideoFrameDataset, get_default_transforms
from src.training import Trainer, evaluate_model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train video anomaly detection models')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='cnn_lstm',
                       choices=['cnn_lstm', 'efficientnet', 'resnet3d'],
                       help='Model architecture to use')
    parser.add_argument('--num_classes', type=int, default=14,
                       help='Number of classes in the dataset')
    
    # Data arguments
    parser.add_argument('--train_dir', type=str, required=True,
                       help='Directory containing training data')
    parser.add_argument('--test_dir', type=str, required=True,
                       help='Directory containing test data')
    parser.add_argument('--sequence_length', type=int, default=16,
                       help='Number of frames per sequence')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='Validation split ratio')
    
    # Training arguments
    parser.add_argument('--num_epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adamw',
                       choices=['adamw', 'adam', 'sgd'],
                       help='Optimizer to use')
    parser.add_argument('--scheduler', type=str, default='onecycle',
                       choices=['onecycle', 'step', 'cosine'],
                       help='Learning rate scheduler')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                       help='Gradient clipping norm')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--save_name', type=str, default=None,
                       help='Name for saving models and results')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cuda, cpu)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def setup_device(device_arg):
    """Setup device for training."""
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    return device


def setup_data_loaders(args):
    """Setup data loaders for training and testing."""
    # Transforms
    train_transform = get_default_transforms(augment=True)
    test_transform = get_default_transforms(augment=False)
    
    # Datasets
    full_train_dataset = VideoFrameDataset(
        root_dir=args.train_dir,
        transform=train_transform,
        sequence_length=args.sequence_length
    )
    
    test_dataset = VideoFrameDataset(
        root_dir=args.test_dir,
        transform=test_transform,
        sequence_length=args.sequence_length
    )
    
    # Split training into train/validation
    if args.val_split > 0:
        val_size = int(len(full_train_dataset) * args.val_split)
        train_size = len(full_train_dataset) - val_size
        train_dataset, val_dataset = random_split(
            full_train_dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed)
        )
    else:
        train_dataset = full_train_dataset
        val_dataset = None
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = None
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Print dataset info
    print(f"Training samples: {len(train_dataset)}")
    if val_dataset:
        print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {test_dataset.classes}")
    
    return train_loader, val_loader, test_loader, test_dataset.classes


def main():
    """Main training function."""
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    
    # Setup device
    device = setup_device(args.device)
    
    # Setup data loaders
    train_loader, val_loader, test_loader, class_names = setup_data_loaders(args)
    
    # Setup model
    model = get_model(
        model_name=args.model,
        num_classes=args.num_classes,
        sequence_length=args.sequence_length
    )
    
    print(f"Model: {args.model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training configuration
    config = {
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'optimizer': args.optimizer,
        'scheduler': args.scheduler,
        'patience': args.patience,
        'grad_clip': args.grad_clip,
        'steps_per_epoch': len(train_loader)
    }
    
    # Setup trainer
    trainer = Trainer(model, device, config)
    
    # Create output directory
    save_name = args.save_name or f"{args.model}_{args.num_epochs}epochs"
    save_dir = os.path.join(args.output_dir, save_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Save arguments
    with open(os.path.join(save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Train model
    print("\nStarting training...")
    trainer.train(train_loader, val_loader, save_dir)
    
    # Load best model for evaluation
    best_model_path = os.path.join(save_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        trainer.load_model(best_model_path)
        print(f"\nLoaded best model with accuracy: {trainer.best_accuracy:.4f}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = evaluate_model(trainer.model, test_loader, device, class_names)
    
    print(f"\nTest Accuracy: {test_results['accuracy']:.4f}")
    print("\nClassification Report:")
    
    # Print classification report
    report = test_results['classification_report']
    for class_name in class_names:
        if class_name in report:
            metrics = report[class_name]
            print(f"{class_name:15s} - Precision: {metrics['precision']:.3f}, "
                  f"Recall: {metrics['recall']:.3f}, F1: {metrics['f1-score']:.3f}")
    
    # Save test results
    with open(os.path.join(save_dir, 'test_results.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        test_results_serializable = {
            'accuracy': test_results['accuracy'],
            'classification_report': test_results['classification_report']
        }
        json.dump(test_results_serializable, f, indent=2)
    
    print(f"\nResults saved to: {save_dir}")


if __name__ == '__main__':
    main()
