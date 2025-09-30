"""
Trainer class for training and evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Tuple
from tqdm import tqdm
import os


class Trainer:
    """Trainer for model training and evaluation."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        config,
        logger
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            config: Config object
            logger: ExperimentLogger instance
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.logger = logger
        self.verbose = config.training.get('verbose', True)
        
        # Setup device
        self.device = self._setup_device(config.training.device)
        self.model.to(self.device)
        
        # Setup loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup scheduler
        self.scheduler = self._create_scheduler()
        
        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
    
    def _setup_device(self, device_config) -> torch.device:
        """
        Setup device from config.
        
        Args:
            device_config: GPU ID (int like 0, 1, 2) or "cpu"
        
        Returns:
            torch.device object
        """
        # Handle string "cpu"
        if isinstance(device_config, str) and device_config.lower() == "cpu":
            return torch.device("cpu")
        
        # Handle integer GPU ID
        device_id = int(device_config)
        
        if not torch.cuda.is_available():
            self.logger.warning(f"CUDA requested but not available. Using CPU.")
            return torch.device("cpu")
        
        if device_id >= torch.cuda.device_count():
            self.logger.warning(
                f"GPU {device_id} not available (found {torch.cuda.device_count()} GPUs). "
                f"Using GPU 0"
            )
            return torch.device("cuda:0")
        
        return torch.device(f"cuda:{device_id}")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer from config."""
        optimizer_name = self.config.training.optimizer.lower()
        lr = self.config.training.learning_rate
        weight_decay = self.config.training.weight_decay
        
        if optimizer_name == "adam":
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == "sgd":
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.9
            )
        elif optimizer_name == "adamw":
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        return optimizer
    
    def _create_scheduler(self):
        """Create learning rate scheduler from config."""
        scheduler_name = self.config.training.scheduler.lower()
        
        if scheduler_name == "step":
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.training.scheduler_step_size,
                gamma=self.config.training.scheduler_gamma
            )
        elif scheduler_name == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs
            )
        elif scheduler_name == "none":
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")
        
        return scheduler
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # Update progress bar
            if (batch_idx + 1) % self.config.training.log_interval == 0:
                avg_loss = running_loss / (batch_idx + 1)
                acc = 100. * correct / total
                pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{acc:.2f}%'})
        
        avg_loss = running_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader, split: str = "val") -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Args:
            data_loader: Data loader to evaluate on
            split: Split name for logging
        
        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(data_loader, desc=f"[{split.capitalize()}]")
        for data, target in pbar:
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        
        avg_loss = running_loss / len(data_loader)
        accuracy = 100. * correct / total
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'config': self.config.to_dict()
        }
        
        # Save regular checkpoint
        checkpoint_path = self.logger.get_checkpoint_path(epoch)
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.logger.get_best_model_path()
            torch.save(checkpoint, best_path)
            
            if self.verbose:
                self.logger.info(f"Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop."""
        if self.verbose:
            self.logger.info(f"Starting training on device: {self.device}")
            if self.device.type == "cuda":
                self.logger.info(f"GPU: {torch.cuda.get_device_name(self.device)}")
                self.logger.info(f"GPU Memory: {torch.cuda.get_device_properties(self.device).total_memory / 1e9:.2f} GB")
            self.logger.info(f"Model has {self.model.get_num_trainable_params():,} trainable parameters")
        
        # Resume from checkpoint if specified
        if self.config.training.resume:
            self.load_checkpoint(self.config.training.resume)
            start_epoch = self.current_epoch + 1
        else:
            start_epoch = 1
        
        for epoch in range(start_epoch, self.config.training.epochs + 1):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(epoch)
            self.logger.log_metrics('train', epoch, train_metrics)
            
            # Validate
            val_metrics = self.evaluate(self.val_loader, split='val')
            self.logger.log_metrics('val', epoch, val_metrics)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
                if self.verbose:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    self.logger.info(f"Learning rate: {current_lr:.6f}")
            
            # Check if best model
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
            
            # Save checkpoint
            if epoch % self.config.training.save_every == 0 or is_best:
                self.save_checkpoint(epoch, is_best=is_best)
        
        # Save final metrics
        self.logger.save_metrics()
        
        # Test on best model
        self.logger.info("\n" + "=" * 60)
        self.logger.info("Training completed! Evaluating best model on test set...")
        best_model_path = self.logger.get_best_model_path()
        if os.path.exists(best_model_path):
            self.load_checkpoint(str(best_model_path))
        
        test_metrics = self.evaluate(self.test_loader, split='test')
        self.logger.log_metrics('test', self.current_epoch, test_metrics)

        self.logger.info("=" * 60)
