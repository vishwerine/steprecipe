"""
Main training script for VRSS model.
Example usage:
    python train.py --batch_size 16 --num_epochs 100 --device cuda
"""

import argparse
import torch
import os
import random
import numpy as np
from pathlib import Path

from models import VRSSRetrievalModel
from losses import VRSSLoss
from trainer import VRSSTrainer
from dataset import create_dummy_dataset, RecipeDataLoader
from config import (
    ModelConfig, TrainingConfig, ExperimentConfig,
    DEFAULT_MODEL_CONFIG, DEFAULT_TRAINING_CONFIG, DEFAULT_EXPERIMENT_CONFIG
)


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train VRSS model for recipe illustration'
    )
    
    # Model arguments
    parser.add_argument('--vocab_size', type=int, default=DEFAULT_MODEL_CONFIG.vocab_size)
    parser.add_argument('--embedding_dim', type=int, default=DEFAULT_MODEL_CONFIG.embedding_dim)
    parser.add_argument('--hidden_dim', type=int, default=DEFAULT_MODEL_CONFIG.hidden_dim)
    parser.add_argument('--latent_dim', type=int, default=DEFAULT_MODEL_CONFIG.latent_dim)
    parser.add_argument('--image_dim', type=int, default=DEFAULT_MODEL_CONFIG.image_dim)
    parser.add_argument('--dropout', type=float, default=DEFAULT_MODEL_CONFIG.dropout)
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=DEFAULT_TRAINING_CONFIG.batch_size)
    parser.add_argument('--num_epochs', type=int, default=DEFAULT_TRAINING_CONFIG.num_epochs)
    parser.add_argument('--learning_rate', type=float, default=DEFAULT_TRAINING_CONFIG.learning_rate)
    parser.add_argument('--margin', type=float, default=DEFAULT_TRAINING_CONFIG.margin)
    parser.add_argument('--beta', type=float, default=DEFAULT_TRAINING_CONFIG.beta)
    parser.add_argument('--gradient_clip', type=float, default=None)
    parser.add_argument('--device', type=str, default=DEFAULT_TRAINING_CONFIG.device, choices=['cuda', 'cpu'])
    
    # Experiment arguments
    parser.add_argument('--experiment_name', type=str, default=DEFAULT_EXPERIMENT_CONFIG.experiment_name)
    parser.add_argument('--seed', type=int, default=DEFAULT_EXPERIMENT_CONFIG.seed)
    parser.add_argument('--checkpoint_dir', type=str, default=DEFAULT_EXPERIMENT_CONFIG.checkpoint_dir)
    parser.add_argument('--log_dir', type=str, default=DEFAULT_EXPERIMENT_CONFIG.log_dir)
    
    # Data arguments
    parser.add_argument('--num_recipes', type=int, default=1000)
    parser.add_argument('--seq_len', type=int, default=5)
    parser.add_argument('--segment_len', type=int, default=20)
    parser.add_argument('--num_negatives', type=int, default=5)
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_arguments()
    
    # Set seed
    set_seed(args.seed)
    
    # Check device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    
    print(f"Using device: {args.device}")
    
    # Create configs
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        image_dim=args.image_dim,
        dropout=args.dropout,
    )
    
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        margin=args.margin,
        beta=args.beta,
        gradient_clip=args.gradient_clip,
        device=args.device,
    )
    
    experiment_config = ExperimentConfig(
        experiment_name=args.experiment_name,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
    )
    
    print("\n" + "="*60)
    print("VRSS Model Training")
    print("="*60)
    print(f"Experiment: {experiment_config.experiment_name}")
    print(f"Model Config: vocab_size={model_config.vocab_size}, "
          f"hidden_dim={model_config.hidden_dim}, latent_dim={model_config.latent_dim}")
    print(f"Training Config: batch_size={training_config.batch_size}, "
          f"num_epochs={training_config.num_epochs}, lr={training_config.learning_rate}")
    print("="*60 + "\n")
    
    # Create model
    model = VRSSRetrievalModel(
        vocab_size=model_config.vocab_size,
        embedding_dim=model_config.embedding_dim,
        hidden_dim=model_config.hidden_dim,
        latent_dim=model_config.latent_dim,
        image_dim=model_config.image_dim,
        dropout=model_config.dropout,
    ).to(args.device)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create loss function
    criterion = VRSSLoss(margin=training_config.margin, beta=training_config.beta)
    
    # Create optimizer
    optimizer = torch.optim.Adadelta(
        model.parameters(),
        lr=training_config.learning_rate
    )
    
    # Create dataset
    print("\nCreating dataset...")
    recipes = create_dummy_dataset(
        num_recipes=args.num_recipes,
        max_seq_len=args.seq_len,
        max_segment_len=args.segment_len,
        num_negatives=args.num_negatives,
        vocab_size=model_config.vocab_size,
        image_dim=model_config.image_dim,
    )
    print(f"Created {len(recipes)} dummy recipes")
    
    # Create data loaders
    train_loader, val_loader, test_loader = RecipeDataLoader.create_loaders(
        recipes,
        batch_size=training_config.batch_size,
        train_split=0.8,
        val_split=0.1,
        num_workers=0,  # Set to 0 for Windows compatibility
        max_seq_len=args.seq_len,
        max_segment_len=args.segment_len,
        num_negatives=args.num_negatives,
        vocab_size=model_config.vocab_size,
        image_dim=model_config.image_dim,
        seed=args.seed,
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"Val samples: {len(val_loader.dataset)}")
    if test_loader:
        print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create trainer
    trainer = VRSSTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        config=training_config,
        experiment_config=experiment_config,
        device=args.device,
    )
    
    # Train
    print("\nStarting training...\n")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=training_config.num_epochs,
    )
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    print(f"Best validation loss: {min(history['val_loss']):.4f}")
    print(f"Final training loss: {history['train_loss'][-1]:.4f}")
    print(f"Checkpoints saved to: {experiment_config.checkpoint_dir}")
    
    # Save final model
    final_model_path = os.path.join(experiment_config.checkpoint_dir, 'final_model.pt')
    torch.save(model.state_dict(), final_model_path)
    print(f"Final model saved to: {final_model_path}")


if __name__ == "__main__":
    main()
