"""
Training script.

Usage:
    python train.py --experiment mnist_basic_experiment
    python train.py --experiment mnist_basic_experiment training.device=1
    python train.py training.epochs=20 model.dropout=0.3
"""

import torch
import random
import numpy as np
import argparse

from ml_template.utils.config import load_config_from_args
from ml_template.utils.logger import create_logger
from ml_template.utils.trainer import Trainer
from ml_template.dataset.mnist_dataset import get_mnist_dataloaders
from ml_template.model.simple_net import create_model


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train a model with configurable parameters',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with experiment config
  python train.py --experiment mnist_basic_experiment
  
  # Train with experiment config and overrides
  python train.py --experiment mnist_basic_experiment training.device=1 training.epochs=20
  
  # Train with only defaults and overrides
  python train.py training.epochs=20 model.dropout=0.3
  
  # Use specific GPU
  python train.py --experiment mnist_basic_experiment training.device=1
  
  # Use CPU
  python train.py --experiment mnist_basic_experiment training.device=cpu

Config override format:
  section.key=value
  Examples: training.learning_rate=0.001, dataset.batch_size=128, training.device=1
        """
    )
    
    parser.add_argument(
        '--experiment',
        type=str,
        default=None,
        help='Name or path of experiment config file'
    )
    
    parser.add_argument(
        '--config-dir',
        type=str,
        default='./configs',
        help='Root directory for config files (default: ./configs)'
    )
    
    # Parse known args and unknown args (unknown = config overrides)
    args, unknown = parser.parse_known_args()
    
    return args, unknown


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    """Main training function."""
    # Parse arguments
    args, override_args = parse_args()
    
    # Load config
    config = load_config_from_args(
        experiment=args.experiment,
        config_dir=args.config_dir,
        override_args=override_args
    )
    
    # Create logger
    logger = create_logger(config)
    
    # Set random seed
    set_seed(config.training.seed)
    logger.info(f"Random seed set to {config.training.seed}")
    
    # Get dataloaders
    logger.info("Loading dataset...")
    train_loader, val_loader, test_loader = get_mnist_dataloaders(
        root=config.dataset.root,
        batch_size=config.dataset.batch_size,
        num_workers=config.dataset.num_workers,
        shuffle=config.dataset.shuffle,
        download=config.dataset.download,
        train_split=config.dataset.train_split
    )
    
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Val samples: {len(val_loader.dataset)}")
    logger.info(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    logger.info("Creating model...")
    model = create_model(
        name=config.model.name,
        input_channels=config.model.input_channels,
        hidden_channels=config.model.hidden_channels,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout
    )
    
    logger.info(f"Model: {config.model.name}")
    logger.info(f"Total parameters: {model.get_num_params():,}")
    logger.info(f"Trainable parameters: {model.get_num_trainable_params():,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        logger=logger
    )
    
    # Train
    trainer.train()
    
    logger.info("Training finished!")


if __name__ == "__main__":
    main()
