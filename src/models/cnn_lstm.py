"""
CNN-LSTM Model for Video Anomaly Detection

This module contains the CNN-LSTM model architecture combining ResNet34 
with bidirectional LSTM and attention mechanism for video anomaly detection.
"""

import torch
import torch.nn as nn
from torchvision import models


class CNNLSTM(nn.Module):
    """
    CNN-LSTM model for video anomaly detection.
    
    Architecture:
    - ResNet34 backbone for feature extraction
    - Bidirectional LSTM for temporal modeling
    - Attention mechanism for frame importance weighting
    - Fully connected layers for classification
    
    Args:
        hidden_size (int): LSTM hidden dimension size
        num_layers (int): Number of LSTM layers
        num_classes (int): Number of output classes
        dropout (float): Dropout rate for regularization
    """
    
    def __init__(self, hidden_size=256, num_layers=2, num_classes=14, dropout=0.5):
        super(CNNLSTM, self).__init__()
        
        # CNN backbone (ResNet34)
        resnet = models.resnet34(weights='DEFAULT')
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=512,  # ResNet34 output size
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # Classification head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 512),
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

        # Extract CNN features for each frame
        c_out = []
        for t in range(seq_len):
            cnn_out = self.cnn(x[:, t, :, :, :])
            c_out.append(cnn_out.view(batch_size, -1))
        c_out = torch.stack(c_out, dim=1)

        # Process through LSTM
        lstm_out, _ = self.lstm(c_out)

        # Apply attention mechanism
        attention_weights = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_weights, dim=1)
        attended_out = torch.sum(attention_weights * lstm_out, dim=1)

        # Final classification
        output = self.fc(attended_out)
        return output
