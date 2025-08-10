"""
Model initialization and factory functions.
"""

from .cnn_lstm import CNNLSTM
from .efficientnet import EfficientNetModel
from .resnet3d import ResNet3DModel

__all__ = ['CNNLSTM', 'EfficientNetModel', 'ResNet3DModel', 'get_model']


def get_model(model_name, num_classes=14, **kwargs):
    """
    Factory function to get model by name.
    
    Args:
        model_name (str): Name of the model ('cnn_lstm', 'efficientnet', 'resnet3d')
        num_classes (int): Number of output classes
        **kwargs: Additional model-specific arguments
        
    Returns:
        torch.nn.Module: The requested model
    """
    models = {
        'cnn_lstm': CNNLSTM,
        'efficientnet': EfficientNetModel,
        'resnet3d': ResNet3DModel
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(models.keys())}")
    
    return models[model_name](num_classes=num_classes, **kwargs)
