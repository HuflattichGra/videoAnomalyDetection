"""
ResNet3D Model for Video Anomaly Detection

This module contains the 3D ResNet model for video anomaly detection.
"""

import torch
import torch.nn as nn
from torchvision.models.video import r3d_18


class ResNet3DModel(nn.Module):
    """
    3D ResNet model for video anomaly detection.
    
    Args:
        num_classes (int): Number of output classes
        dropout (float): Dropout rate for regularization
    """
    
    def __init__(self, num_classes=14, dropout=0.5):
        super(ResNet3DModel, self).__init__()
        
        # 3D ResNet backbone
        self.backbone = r3d_18(weights='DEFAULT')
        
        # Replace the final classifier
        self.backbone.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, C, H, W)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        # Rearrange dimensions for 3D ResNet: (batch_size, C, seq_len, H, W)
        x = x.transpose(1, 2)
        
        # Forward pass through 3D ResNet
        output = self.backbone(x)
        
        return output
