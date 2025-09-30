"""
Logging utilities for experiment tracking.
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any
from .config import save_yaml, save_json, Config


class ExperimentLogger:
    """
    Logger for experiment tracking.
    Handles console logging, file logging, and config saving.
    """
    
    def __init__(self, experiment_name: str, log_dir: str = "./logs"):
        """
        Initialize experiment logger.
        
        Args:
            experiment_name: Name of the experiment
            log_dir: Directory to save logs
        """
        self.experiment_name = experiment_name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = Path(log_dir) / f"{experiment_name}_{timestamp}"
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Metrics storage
        self.metrics = {
            'train': [],
            'val': [],
            'test': []
        }
    
    def _setup_logger(self) -> logging.Logger:
        """Setup Python logger."""
        logger = logging.getLogger(self.experiment_name)
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
        
        # File handler
        log_file = self.experiment_dir / "train.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        return logger
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)
    
    def save_config(self, config: Config):
        """
        Save the merged final config.
        This ensures reproducibility even if defaults change.
        
        Args:
            config: Config object to save
        """
        config_dict = config.to_dict()
        
        # Save as YAML (human-readable)
        yaml_path = self.experiment_dir / "config.yaml"
        save_yaml(config_dict, str(yaml_path))
        self.info(f"Config saved to {yaml_path}")
        
        # Save as JSON (machine-readable)
        json_path = self.experiment_dir / "config.json"
        save_json(config_dict, str(json_path))
        self.info(f"Config saved to {json_path}")
    
    def log_metrics(self, split: str, epoch: int, metrics: Dict[str, float]):
        """
        Log metrics for a split (train/val/test).
        
        Args:
            split: Data split ('train', 'val', or 'test')
            epoch: Current epoch
            metrics: Dictionary of metric names and values
        """
        metric_entry = {'epoch': epoch, **metrics}
        self.metrics[split].append(metric_entry)
        
        # Format metrics for display
        metric_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.info(f"Epoch {epoch} [{split}] - {metric_str}")
    
    def save_metrics(self):
        """Save all metrics to file."""
        metrics_path = self.experiment_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        self.info(f"Metrics saved to {metrics_path}")
    
    def get_checkpoint_dir(self) -> Path:
        """Get checkpoint directory for this experiment."""
        checkpoint_dir = self.experiment_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return checkpoint_dir
    
    def get_best_model_path(self) -> Path:
        """Get path for best model checkpoint."""
        return self.get_checkpoint_dir() / "best_model.pth"
    
    def get_checkpoint_path(self, epoch: int) -> Path:
        """Get path for epoch checkpoint."""
        return self.get_checkpoint_dir() / f"checkpoint_epoch_{epoch}.pth"


def create_logger(config: Config) -> ExperimentLogger:
    """
    Create experiment logger from config.
    
    Args:
        config: Config object
    
    Returns:
        ExperimentLogger instance
    """
    if 'experiment' in config and 'name' in config.experiment:
        experiment_name = config.experiment.name
    else:
        experiment_name = "default_experiment"
    
    logger = ExperimentLogger(experiment_name)
    
    # Log experiment info
    logger.info("=" * 60)
    logger.info(f"Experiment: {experiment_name}")
    if 'experiment' in config and 'description' in config.experiment:
        logger.info(f"Description: {config.experiment.description}")
    logger.info(f"Log directory: {logger.experiment_dir}")
    logger.info("=" * 60)
    
    # Save config
    logger.save_config(config)
    
    return logger
