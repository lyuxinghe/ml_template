"""
MNIST dataset module.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from typing import Tuple


def get_mnist_transforms(train: bool = True):
    """
    Get transforms for MNIST dataset.
    
    Args:
        train: Whether to get training transforms
    
    Returns:
        Composed transforms
    """
    if train:
        return transforms.Compose([
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])


def get_mnist_dataloaders(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    shuffle: bool = True,
    download: bool = True,
    train_split: float = 0.9
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get MNIST dataloaders for train, validation, and test.
    
    Args:
        root: Root directory for dataset
        batch_size: Batch size
        num_workers: Number of workers for data loading
        shuffle: Whether to shuffle training data
        download: Whether to download dataset if not present
        train_split: Ratio to split training data into train/val
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Training transforms with augmentation
    train_transform = get_mnist_transforms(train=True)
    
    # Test transforms without augmentation
    test_transform = get_mnist_transforms(train=False)
    
    # Download and load full training dataset
    full_train_dataset = datasets.MNIST(
        root=root,
        train=True,
        download=download,
        transform=train_transform
    )
    
    # Split training dataset into train and validation
    train_size = int(train_split * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Load test dataset
    test_dataset = datasets.MNIST(
        root=root,
        train=False,
        download=download,
        transform=test_transform
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
