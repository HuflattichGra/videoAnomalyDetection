"""
Training utilities for video anomaly detection models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime


class Trainer:
    """
    Trainer class for video anomaly detection models.
    
    Args:
        model (torch.nn.Module): The model to train
        device (torch.device): Device to run training on
        config (dict): Training configuration
    """
    
    def __init__(self, model, device, config):
        self.model = model.to(device)
        self.device = device
        self.config = config
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Setup loss function
        self.criterion = self._setup_criterion()
        
        # Setup scheduler
        self.scheduler = self._setup_scheduler()
        
        # Training state
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.training_history = []
        
    def _setup_optimizer(self):
        """Setup optimizer based on config."""
        optimizer_name = self.config.get('optimizer', 'adamw').lower()
        lr = self.config.get('learning_rate', 1e-3)
        weight_decay = self.config.get('weight_decay', 1e-4)
        
        if optimizer_name == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'sgd':
            momentum = self.config.get('momentum', 0.9)
            return optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _setup_criterion(self):
        """Setup loss function based on config."""
        criterion_name = self.config.get('criterion', 'crossentropy').lower()
        label_smoothing = self.config.get('label_smoothing', 0.0)
        
        if criterion_name == 'crossentropy':
            return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        elif criterion_name == 'focal':
            # Implement focal loss if needed
            return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        else:
            raise ValueError(f"Unknown criterion: {criterion_name}")
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler based on config."""
        scheduler_name = self.config.get('scheduler', 'onecycle').lower()
        
        if scheduler_name == 'onecycle':
            max_lr = self.config.get('max_lr', 1e-3)
            epochs = self.config.get('num_epochs', 50)
            steps_per_epoch = self.config.get('steps_per_epoch', 100)
            
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=max_lr,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=0.3
            )
        elif scheduler_name == 'step':
            step_size = self.config.get('step_size', 30)
            gamma = self.config.get('gamma', 0.1)
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_name == 'cosine':
            T_max = self.config.get('num_epochs', 50)
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=T_max)
        else:
            return None
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {self.current_epoch + 1}')
        
        for batch_idx, (videos, labels) in enumerate(progress_bar):
            videos, labels = videos.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(videos)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    max_norm=self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            if self.scheduler and self.config.get('scheduler') == 'onecycle':
                self.scheduler.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate metrics
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'predictions': all_predictions,
            'labels': all_labels
        }
    
    def validate(self, val_loader):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for videos, labels in val_loader:
                videos, labels = videos.to(self.device), labels.to(self.device)
                
                outputs = self.model(videos)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'predictions': all_predictions,
            'labels': all_labels
        }
    
    def train(self, train_loader, val_loader=None, save_dir='models'):
        """
        Full training loop.
        
        Args:
            train_loader (DataLoader): Training data loader
            val_loader (DataLoader, optional): Validation data loader
            save_dir (str): Directory to save models
        """
        num_epochs = self.config.get('num_epochs', 50)
        patience = self.config.get('patience', 10)
        patience_counter = 0
        
        # Update scheduler config
        if self.scheduler and hasattr(self.scheduler, 'steps_per_epoch'):
            self.config['steps_per_epoch'] = len(train_loader)
            self.scheduler = self._setup_scheduler()
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Training
            train_results = self.train_epoch(train_loader)
            
            # Validation
            val_results = None
            if val_loader:
                val_results = self.validate(val_loader)
            
            # Scheduler step (for non-OneCycle schedulers)
            if self.scheduler and self.config.get('scheduler') != 'onecycle':
                self.scheduler.step()
            
            # Logging
            epoch_info = {
                'epoch': epoch + 1,
                'train_loss': train_results['loss'],
                'train_accuracy': train_results['accuracy'],
            }
            
            if val_results:
                epoch_info.update({
                    'val_loss': val_results['loss'],
                    'val_accuracy': val_results['accuracy']
                })
            
            self.training_history.append(epoch_info)
            
            # Print progress
            print(f"Epoch {epoch + 1}/{num_epochs}:")
            print(f"  Train Loss: {train_results['loss']:.4f}, Train Accuracy: {train_results['accuracy']:.4f}")
            if val_results:
                print(f"  Val Loss: {val_results['loss']:.4f}, Val Accuracy: {val_results['accuracy']:.4f}")
            
            # Save best model
            current_accuracy = val_results['accuracy'] if val_results else train_results['accuracy']
            if current_accuracy > self.best_accuracy:
                self.best_accuracy = current_accuracy
                self.save_model(os.path.join(save_dir, 'best_model.pth'))
                print(f"  New best accuracy: {self.best_accuracy:.4f} - Model saved.")
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"Early stopping after {patience} epochs without improvement")
                break
            
            print()
        
        # Save final model and training history
        self.save_model(os.path.join(save_dir, 'final_model.pth'))
        self.save_training_history(os.path.join(save_dir, 'training_history.json'))
    
    def save_model(self, path):
        """Save model state dict."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.current_epoch,
            'best_accuracy': self.best_accuracy,
            'config': self.config
        }, path)
    
    def load_model(self, path):
        """Load model state dict."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_accuracy = checkpoint.get('best_accuracy', 0.0)
        return checkpoint.get('config', {})
    
    def save_training_history(self, path):
        """Save training history to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.training_history, f, indent=2)


def evaluate_model(model, test_loader, device, class_names=None):
    """
    Evaluate model on test set.
    
    Args:
        model (torch.nn.Module): Model to evaluate
        test_loader (DataLoader): Test data loader
        device (torch.device): Device to run evaluation on
        class_names (list, optional): Names of classes
        
    Returns:
        dict: Evaluation results
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for videos, labels in tqdm(test_loader, desc="Evaluating"):
            videos, labels = videos.to(device), labels.to(device)
            
            outputs = model(videos)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    
    # Classification report
    target_names = class_names if class_names else [f"Class_{i}" for i in range(max(all_labels) + 1)]
    report = classification_report(
        all_labels, 
        all_predictions, 
        target_names=target_names,
        output_dict=True
    )
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'predictions': all_predictions,
        'labels': all_labels
    }
