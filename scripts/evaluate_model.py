"""
Model evaluation script for video anomaly detection.

This script evaluates trained models and generates detailed reports.
"""

import argparse
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader

from src.models import get_model
from src.data_processing import VideoFrameDataset, get_default_transforms
from src.training import evaluate_model


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax1)
    ax1.set_title('Confusion Matrix (Counts)')
    ax1.set_ylabel('True Label')
    ax1.set_xlabel('Predicted Label')
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_title('Confusion Matrix (Normalized)')
    ax2.set_ylabel('True Label')
    ax2.set_xlabel('Predicted Label')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_class_performance(report, save_path=None):
    """Plot per-class performance metrics."""
    classes = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
    
    metrics = ['precision', 'recall', 'f1-score']
    scores = {metric: [report[cls][metric] for cls in classes] for metric in metrics}
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(classes))
    width = 0.25
    
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, scores[metric], width, label=metric.capitalize())
    
    ax.set_xlabel('Classes')
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Performance Metrics')
    ax.set_xticks(x + width)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def analyze_predictions(y_true, y_pred, class_names):
    """Analyze prediction patterns."""
    # Most confused classes
    cm = confusion_matrix(y_true, y_pred)
    np.fill_diagonal(cm, 0)  # Remove correct predictions
    
    print("Most confused class pairs:")
    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j] > 0:
                confused_pairs.append((class_names[i], class_names[j], cm[i, j]))
    
    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    for true_class, pred_class, count in confused_pairs[:10]:
        print(f"  {true_class} -> {pred_class}: {count} times")
    
    # Class-wise accuracy
    print("\nPer-class accuracy:")
    cm_with_diag = confusion_matrix(y_true, y_pred)
    for i, class_name in enumerate(class_names):
        total = cm_with_diag[i].sum()
        correct = cm_with_diag[i, i]
        accuracy = correct / total if total > 0 else 0
        print(f"  {class_name}: {accuracy:.3f} ({correct}/{total})")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate video anomaly detection models')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to the trained model checkpoint')
    parser.add_argument('--test_dir', type=str, required=True,
                       help='Directory containing test data')
    parser.add_argument('--model_type', type=str, default='cnn_lstm',
                       choices=['cnn_lstm', 'efficientnet', 'resnet3d'],
                       help='Model architecture')
    parser.add_argument('--num_classes', type=int, default=14,
                       help='Number of classes')
    parser.add_argument('--sequence_length', type=int, default=16,
                       help='Sequence length')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cuda, cpu)')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--save_plots', action='store_true',
                       help='Save plots to files')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup test dataset
    test_transform = get_default_transforms(augment=False)
    test_dataset = VideoFrameDataset(
        root_dir=args.test_dir,
        transform=test_transform,
        sequence_length=args.sequence_length
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    class_names = test_dataset.classes
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {class_names}")
    
    # Load model
    model = get_model(
        model_name=args.model_type,
        num_classes=args.num_classes,
        sequence_length=args.sequence_length
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Loaded model from: {args.model_path}")
    if 'best_accuracy' in checkpoint:
        print(f"Model's best training accuracy: {checkpoint['best_accuracy']:.4f}")
    
    # Evaluate model
    print("\nEvaluating model...")
    results = evaluate_model(model, test_loader, device, class_names)
    
    print(f"\nTest Accuracy: {results['accuracy']:.4f}")
    
    # Detailed analysis
    y_true = results['labels']
    y_pred = results['predictions']
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Save detailed results
    detailed_results = {
        'test_accuracy': results['accuracy'],
        'classification_report': report,
        'model_path': args.model_path,
        'test_dir': args.test_dir,
        'model_type': args.model_type,
        'num_classes': args.num_classes,
        'sequence_length': args.sequence_length
    }
    
    with open(os.path.join(args.output_dir, 'detailed_results.json'), 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    # Analysis
    analyze_predictions(y_true, y_pred, class_names)
    
    # Visualizations
    if args.save_plots:
        # Confusion matrix
        cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
        plot_confusion_matrix(y_true, y_pred, class_names, cm_path)
        
        # Class performance
        perf_path = os.path.join(args.output_dir, 'class_performance.png')
        plot_class_performance(report, perf_path)
        
        print(f"\nPlots saved to: {args.output_dir}")
    else:
        plot_confusion_matrix(y_true, y_pred, class_names)
        plot_class_performance(report)
    
    print(f"\nEvaluation complete. Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
