"""
EfficientNet Model for Video Anomaly Detection

This module contains the EfficientNet-based model for video anomaly detection.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


class EfficientNetModel(nn.Module):
    """
    EfficientNet-based model for video anomaly detection.
    
    Args:
        num_classes (int): Number of output classes
        sequence_length (int): Length of video sequences
        dropout (float): Dropout rate for regularization
    """
    
    def __init__(self, num_classes=14, sequence_length=16, dropout=0.5):
        super(EfficientNetModel, self).__init__()
        
        # EfficientNet backbone
        self.backbone = efficientnet_b0(weights='DEFAULT')
        self.backbone.classifier = nn.Identity()  # Remove final classifier
        
        # Feature dimension from EfficientNet-B0
        feature_dim = 1280
        
        # Temporal aggregation
        self.temporal_conv = nn.Conv1d(feature_dim, feature_dim, kernel_size=3, padding=1)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, C, H, W)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        batch_size, seq_len, c, h, w = x.size()
        
        # Extract features for each frame
        features = []
        for t in range(seq_len):
            feat = self.backbone(x[:, t, :, :, :])
            features.append(feat)
        
        # Stack features: (batch_size, seq_len, feature_dim)
        features = torch.stack(features, dim=1)
        
        # Temporal convolution: (batch_size, feature_dim, seq_len)
        features = features.transpose(1, 2)
        features = self.temporal_conv(features)
        
        # Global pooling: (batch_size, feature_dim, 1)
        features = self.global_pool(features)
        
        # Flatten and classify: (batch_size, feature_dim)
        features = features.squeeze(2)
        output = self.classifier(features)
        
        return output
