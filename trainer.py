"""
Training pipeline for VRSS model.
Handles training loop, validation, and checkpointing.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Tuple, Optional

from models import VRSSRetrievalModel
from losses import VRSSLoss
from config import ModelConfig, TrainingConfig, ExperimentConfig


class VRSSTrainer:
    """
    Trainer class for VRSS model.
    Manages training, validation, and checkpointing.
    """
    
    def __init__(
        self,
        model: VRSSRetrievalModel,
        criterion: VRSSLoss,
        optimizer: torch.optim.Optimizer,
        config: TrainingConfig,
        experiment_config: ExperimentConfig,
        device: str = "cuda"
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.config = config
        self.experiment_config = experiment_config
        self.device = device
        
        # Create checkpoint directory
        os.makedirs(experiment_config.checkpoint_dir, exist_ok=True)
        os.makedirs(experiment_config.log_dir, exist_ok=True)
        
        self.best_val_loss = float('inf')
        self.step = 0
        
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: DataLoader for training data
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, batch in enumerate(progress_bar):
            text_sequences = batch['text_sequences'].to(self.device)
            segment_lengths = batch['segment_lengths'].to(self.device)
            gold_images = [img.to(self.device) for img in batch['gold_images']]
            negative_images = [imgs.to(self.device) for imgs in batch['negative_images']]
            
            # Forward pass
            self.optimizer.zero_grad()
            model_output = self.model(text_sequences, segment_lengths)
            loss = self.criterion(model_output, gold_images, negative_images)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            self.step += 1
            
            # Log
            if (batch_idx + 1) % self.config.log_interval == 0:
                avg_loss = total_loss / num_batches
                progress_bar.set_postfix({'loss': avg_loss:.4f})
        
        return {'train_loss': total_loss / num_batches}
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate on validation set.
        
        Args:
            val_loader: DataLoader for validation data
            
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc="Validation")
            
            for batch in progress_bar:
                text_sequences = batch['text_sequences'].to(self.device)
                segment_lengths = batch['segment_lengths'].to(self.device)
                gold_images = [img.to(self.device) for img in batch['gold_images']]
                negative_images = [imgs.to(self.device) for imgs in batch['negative_images']]
                
                # Forward pass
                model_output = self.model(text_sequences, segment_lengths)
                loss = self.criterion(model_output, gold_images, negative_images)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        return {'val_loss': avg_loss}
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: Optional[int] = None
    ) -> Dict[str, list]:
        """
        Full training loop.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data (optional)
            num_epochs: Number of epochs to train (uses config if None)
            
        Returns:
            Dictionary with training history
        """
        num_epochs = num_epochs or self.config.num_epochs
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(num_epochs):
            if self.experiment_config.verbose:
                print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            history['train_loss'].append(train_metrics['train_loss'])
            
            # Validate
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                history['val_loss'].append(val_metrics['val_loss'])
                
                if self.experiment_config.verbose:
                    print(f"Train Loss: {train_metrics['train_loss']:.4f} | "
                          f"Val Loss: {val_metrics['val_loss']:.4f}")
                
                # Save best model
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint(epoch, best=True)
            else:
                if self.experiment_config.verbose:
                    print(f"Train Loss: {train_metrics['train_loss']:.4f}")
            
            # Regular checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_checkpoint(epoch)
        
        return history
    
    def save_checkpoint(self, epoch: int, best: bool = False) -> None:
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'step': self.step,
        }
        
        if best:
            path = os.path.join(self.experiment_config.checkpoint_dir, 'best_model.pt')
        else:
            path = os.path.join(self.experiment_config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pt')
        
        torch.save(checkpoint, path)
        
        if self.experiment_config.verbose:
            print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Epoch number from checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.step = checkpoint['step']
        
        if self.experiment_config.verbose:
            print(f"Checkpoint loaded: {checkpoint_path}")
        
        return checkpoint['epoch']
