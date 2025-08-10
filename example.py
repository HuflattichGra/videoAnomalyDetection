"""
Example script demonstrating how to use the video anomaly detection framework.

This script shows the complete workflow from data loading to model training and evaluation.
"""

import torch
import os
from torch.utils.data import DataLoader, random_split

# Import our custom modules
from src.models import get_model
from src.data_processing import VideoFrameDataset, get_default_transforms
from src.training import Trainer, evaluate_model


def main():
    """Main example function."""
    print("Video Anomaly Detection Framework Example")
    print("=" * 50)
    
    # Configuration
    config = {
        'model_name': 'cnn_lstm',  # Options: 'cnn_lstm', 'efficientnet', 'resnet3d'
        'num_classes': 14,
        'sequence_length': 16,
        'batch_size': 4,  # Small batch size for demonstration
        'num_epochs': 5,  # Few epochs for quick demo
        'learning_rate': 1e-3,
        'train_dir': 'D:/stevens/595/Train',  # Update with your paths
        'test_dir': 'D:/stevens/595/test',
        'output_dir': 'example_results'
    }
    
    # Check if directories exist
    if not os.path.exists(config['train_dir']):
        print(f"Warning: Training directory not found: {config['train_dir']}")
        print("Please update the paths in the script to match your data location.")
        return
    
    if not os.path.exists(config['test_dir']):
        print(f"Warning: Test directory not found: {config['test_dir']}")
        print("Please update the paths in the script to match your data location.")
        return
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Data Loading
    print("\n1. Loading Data...")
    
    # Create transforms
    train_transform = get_default_transforms(augment=True)
    test_transform = get_default_transforms(augment=False)
    
    # Create datasets
    train_dataset = VideoFrameDataset(
        root_dir=config['train_dir'],
        transform=train_transform,
        sequence_length=config['sequence_length']
    )
    
    test_dataset = VideoFrameDataset(
        root_dir=config['test_dir'],
        transform=test_transform,
        sequence_length=config['sequence_length']
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {train_dataset.classes}")
    
    # Show class distribution
    print("\nTraining data class distribution:")
    train_distribution = train_dataset.get_class_distribution()
    for class_name, count in train_distribution.items():
        print(f"  {class_name}: {count} samples")
    
    # Split training data into train/validation
    val_size = int(0.2 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_subset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # 2. Model Creation
    print(f"\n2. Creating {config['model_name']} model...")
    
    model = get_model(
        model_name=config['model_name'],
        num_classes=config['num_classes'],
        sequence_length=config['sequence_length']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # 3. Training Setup
    print("\n3. Setting up training...")
    
    training_config = {
        'num_epochs': config['num_epochs'],
        'learning_rate': config['learning_rate'],
        'weight_decay': 1e-4,
        'optimizer': 'adamw',
        'scheduler': 'onecycle',
        'patience': 3,  # Early stopping patience
        'grad_clip': 1.0,
        'steps_per_epoch': len(train_loader)
    }
    
    trainer = Trainer(model, device, training_config)
    
    # 4. Training
    print("\n4. Starting training...")
    print(f"Training for {config['num_epochs']} epochs...")
    
    # Create output directory
    os.makedirs(config['output_dir'], exist_ok=True)
    
    try:
        trainer.train(train_loader, val_loader, config['output_dir'])
        print("Training completed successfully!")
    except KeyboardInterrupt:
        print("Training interrupted by user.")
        return
    except Exception as e:
        print(f"Training failed with error: {e}")
        return
    
    # 5. Evaluation
    print("\n5. Evaluating model...")
    
    # Load best model
    best_model_path = os.path.join(config['output_dir'], 'best_model.pth')
    if os.path.exists(best_model_path):
        trainer.load_model(best_model_path)
        print(f"Loaded best model with accuracy: {trainer.best_accuracy:.4f}")
    
    # Evaluate on test set
    results = evaluate_model(trainer.model, test_loader, device, test_dataset.classes)
    
    print(f"\nFinal Test Results:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    
    # Show per-class results
    print("\nPer-class Performance:")
    report = results['classification_report']
    for class_name in test_dataset.classes:
        if class_name in report:
            metrics = report[class_name]
            print(f"  {class_name}:")
            print(f"    Precision: {metrics['precision']:.3f}")
            print(f"    Recall: {metrics['recall']:.3f}")
            print(f"    F1-Score: {metrics['f1-score']:.3f}")
    
    # 6. Save Results
    print(f"\n6. Results saved to: {config['output_dir']}")
    print("   - best_model.pth: Best model checkpoint")
    print("   - final_model.pth: Final model checkpoint")
    print("   - training_history.json: Training metrics")
    
    print("\nExample completed successfully!")


def quick_test():
    """Quick test to verify the framework works."""
    print("Quick Framework Test")
    print("=" * 30)
    
    # Test model creation
    print("Testing model creation...")
    models_to_test = ['cnn_lstm', 'efficientnet', 'resnet3d']
    
    for model_name in models_to_test:
        try:
            model = get_model(model_name, num_classes=14)
            print(f"✓ {model_name}: {sum(p.numel() for p in model.parameters()):,} parameters")
        except Exception as e:
            print(f"✗ {model_name}: Failed - {e}")
    
    # Test data transforms
    print("\nTesting data transforms...")
    try:
        train_transform = get_default_transforms(augment=True)
        test_transform = get_default_transforms(augment=False)
        print("✓ Data transforms created successfully")
    except Exception as e:
        print(f"✗ Data transforms failed: {e}")
    
    print("\nFramework test completed!")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Video Anomaly Detection Example')
    parser.add_argument('--mode', type=str, default='test', 
                       choices=['test', 'full'],
                       help='Run mode: test (quick verification) or full (complete example)')
    
    args = parser.parse_args()
    
    if args.mode == 'test':
        quick_test()
    else:
        main()
