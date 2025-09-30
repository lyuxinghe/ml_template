"""
Evaluation script.

Usage:
    python eval.py --checkpoint path/to/checkpoint.pth
    python eval.py --checkpoint path/to/checkpoint.pth --split val
"""

import torch
import argparse

from ml_template.utils.config import load_yaml, Config
from ml_template.dataset.mnist_dataset import get_mnist_dataloaders
from ml_template.model.simple_net import create_model
from ml_template.utils.trainer import Trainer
from ml_template.utils.logger import ExperimentLogger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate a trained model on a dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate on test set
  python eval.py --checkpoint logs/exp_20250930_120000/checkpoints/best_model.pth
  
  # Evaluate on validation set
  python eval.py --checkpoint logs/exp_20250930_120000/checkpoints/best_model.pth --split val
  
  # Evaluate specific epoch checkpoint
  python eval.py --checkpoint logs/exp_20250930_120000/checkpoints/checkpoint_epoch_10.pth
        """
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to checkpoint file (.pth)'
    )
    
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        choices=['train', 'val', 'test'],
        help='Data split to evaluate on (default: test)'
    )
    
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    # Load config from checkpoint
    config = Config(checkpoint['config'])
    
    # Get dataloaders
    print("Loading dataset...")
    train_loader, val_loader, test_loader = get_mnist_dataloaders(
        root=config.dataset.root,
        batch_size=config.dataset.batch_size,
        num_workers=config.dataset.num_workers,
        shuffle=False,  # Don't shuffle for evaluation
        download=config.dataset.download,
        train_split=config.dataset.train_split
    )
    
    # Select data loader
    if args.split == 'train':
        data_loader = train_loader
    elif args.split == 'val':
        data_loader = val_loader
    else:
        data_loader = test_loader
    
    print(f"Evaluating on {args.split} split with {len(data_loader.dataset)} samples")
    
    # Create model
    print("Creating model...")
    model = create_model(
        name=config.model.name,
        input_channels=config.model.input_channels,
        hidden_channels=config.model.hidden_channels,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout
    )
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    print(f"Model: {config.model.name}")
    print(f"Device: {device}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    
    # Create dummy logger for evaluation
    logger = ExperimentLogger("evaluation")
    
    # Create trainer (just for evaluation functionality)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        logger=logger
    )
    
    # Evaluate
    print("\nEvaluating...")
    metrics = trainer.evaluate(data_loader, split=args.split)
    
    print("\n" + "=" * 60)
    print(f"Results on {args.split} split:")
    print(f"  Loss: {metrics['loss']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
