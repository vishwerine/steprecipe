"""
Configuration settings for VRSS model training and inference.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""
    vocab_size: int = 10000
    embedding_dim: int = 500
    hidden_dim: int = 500
    latent_dim: int = 500
    image_dim: int = 2048
    dropout: float = 0.3


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    batch_size: int = 8
    num_epochs: int = 50
    learning_rate: float = 1.0
    optimizer: str = "Adadelta"  # As specified in paper
    
    # Loss function parameters
    margin: float = 0.2  # Margin for hinge loss
    beta: float = 1.7    # Weight for retrieval loss
    
    # Gradient clipping
    gradient_clip: Optional[float] = None
    
    # Device
    device: str = "cuda"  # "cuda" or "cpu"
    
    # Checkpointing
    save_interval: int = 5  # Save every N epochs
    log_interval: int = 10  # Log every N batches


@dataclass
class DataConfig:
    """Data loading and processing parameters."""
    seq_len: int = 5              # Sequence length (number of recipe steps)
    segment_len: int = 20         # Text segment length (words per step)
    num_negatives: int = 5        # Number of negative samples for hinge loss
    
    # Data splits
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    
    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    shuffle: bool = True


@dataclass
class ExperimentConfig:
    """Experiment-level configuration."""
    project_name: str = "VRSS"
    experiment_name: str = "recipe_illustration"
    seed: int = 42
    verbose: bool = True
    
    # Directories
    data_dir: str = "./data/"
    output_dir: str = "./outputs/"
    checkpoint_dir: str = "./checkpoints/"
    log_dir: str = "./logs/"


# Default configurations
DEFAULT_MODEL_CONFIG = ModelConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
DEFAULT_DATA_CONFIG = DataConfig()
DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig()


def get_config():
    """Get all configurations."""
    return {
        'model': DEFAULT_MODEL_CONFIG,
        'training': DEFAULT_TRAINING_CONFIG,
        'data': DEFAULT_DATA_CONFIG,
        'experiment': DEFAULT_EXPERIMENT_CONFIG,
    }
