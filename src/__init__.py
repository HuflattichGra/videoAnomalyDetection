"""
Video Anomaly Detection Project

This package contains models and utilities for video anomaly detection
using deep learning approaches including CNN-LSTM, EfficientNet, and ResNet3D.
"""

__version__ = "1.0.0"
__author__ = "Stevens Institute of Technology - CS 595 Project"

from . import models
from . import data_processing
from . import training

__all__ = ['models', 'data_processing', 'training']
