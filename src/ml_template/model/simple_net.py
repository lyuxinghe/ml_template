"""
Simple CNN model for image classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SimpleCNN(nn.Module):
    """
    Simple CNN for image classification.
    
    Architecture:
        - Conv layers with batch norm and pooling
        - Fully connected layers with dropout
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: List[int] = [32, 64],
        num_classes: int = 10,
        dropout: float = 0.5
    ):
        """
        Initialize SimpleCNN.
        
        Args:
            input_channels: Number of input channels
            hidden_channels: List of hidden channel dimensions
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super(SimpleCNN, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.num_classes = num_classes
        self.dropout = dropout
        
        # Build convolutional layers
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        
        in_channels = input_channels
        for out_channels in hidden_channels:
            self.conv_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            )
            self.bn_layers.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels
        
        # Calculate feature size dynamically after convolutions and pooling
        # For MNIST (28x28): each pooling layer divides by 2
        # Example: 2 layers -> 28/4 = 7, 3 layers -> 28/8 = 3
        num_pooling = len(hidden_channels)
        feature_map_size = 28 // (2 ** num_pooling)
        feature_size = feature_map_size * feature_map_size * hidden_channels[-1]
        
        # Fully connected layers
        self.fc1 = nn.Linear(feature_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout_layer = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Convolutional layers
        for conv, bn in zip(self.conv_layers, self.bn_layers):
            x = conv(x)
            x = bn(x)
            x = F.relu(x)
            x = F.max_pool2d(x, 2)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout_layer(x)
        x = self.fc2(x)
        
        return x
    
    def get_num_params(self):
        """Get number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_num_trainable_params(self):
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    name: str = "SimpleCNN",
    input_channels: int = 1,
    hidden_channels: List[int] = [32, 64],
    num_classes: int = 10,
    dropout: float = 0.5
) -> nn.Module:
    """
    Create model from config.
    
    Args:
        name: Model name
        input_channels: Number of input channels
        hidden_channels: List of hidden channel dimensions
        num_classes: Number of output classes
        dropout: Dropout rate
    
    Returns:
        Model instance
    """
    if name == "SimpleCNN":
        model = SimpleCNN(
            input_channels=input_channels,
            hidden_channels=hidden_channels,
            num_classes=num_classes,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    
    return model
