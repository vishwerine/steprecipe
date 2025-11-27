"""
Dataset and DataLoader classes for VRSS model.
Handles loading and processing recipe data.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
import numpy as np


class RecipeDataset(Dataset):
    """
    PyTorch Dataset for recipe image-text pairs.
    
    Expects data in the format:
    - recipes: List of recipes, each containing steps
    - Each step: (text_tokens, image_embedding, negative_images)
    """
    
    def __init__(
        self,
        recipes: List[Dict],
        max_seq_len: int = 5,
        max_segment_len: int = 20,
        num_negatives: int = 5,
        vocab_size: int = 10000
    ):
        """
        Args:
            recipes: List of recipe dictionaries
            max_seq_len: Maximum sequence length (number of steps)
            max_segment_len: Maximum text segment length
            num_negatives: Number of negative samples per step
            vocab_size: Vocabulary size for token bounds checking
        """
        self.recipes = recipes
        self.max_seq_len = max_seq_len
        self.max_segment_len = max_segment_len
        self.num_negatives = num_negatives
        self.vocab_size = vocab_size
        
    def __len__(self) -> int:
        return len(self.recipes)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a recipe sample.
        
        Returns:
            Dictionary with:
            - text_sequences: (seq_len, segment_len)
            - segment_lengths: (seq_len,)
            - gold_images: List of (image_dim,) tensors
            - negative_images: List of (num_negatives, image_dim) tensors
        """
        recipe = self.recipes[idx]
        steps = recipe['steps']
        
        # Limit to max sequence length
        steps = steps[:self.max_seq_len]
        seq_len = len(steps)
        
        # Prepare text sequences
        text_sequences = []
        segment_lengths = []
        
        for step in steps:
            tokens = step['tokens']
            # Pad or truncate to max_segment_len
            if len(tokens) > self.max_segment_len:
                tokens = tokens[:self.max_segment_len]
            else:
                tokens = tokens + [0] * (self.max_segment_len - len(tokens))
            
            text_sequences.append(tokens)
            segment_lengths.append(min(len(step['tokens']), self.max_segment_len))
        
        # Pad sequences to max_seq_len
        while len(text_sequences) < self.max_seq_len:
            text_sequences.append([0] * self.max_segment_len)
            segment_lengths.append(0)
        
        text_sequences = torch.tensor(text_sequences, dtype=torch.long)
        segment_lengths = torch.tensor(segment_lengths, dtype=torch.long)
        
        # Prepare image embeddings
        gold_images = []
        negative_images = []
        
        for i, step in enumerate(steps):
            # Gold image
            gold_img = torch.tensor(step['gold_image'], dtype=torch.float32)
            gold_images.append(gold_img)
            
            # Negative images
            neg_imgs = step.get('negative_images', [])[:self.num_negatives]
            # Pad with zeros if not enough negatives
            while len(neg_imgs) < self.num_negatives:
                neg_imgs.append(np.zeros(gold_img.shape[0]))
            
            neg_imgs = torch.tensor(neg_imgs, dtype=torch.float32)
            negative_images.append(neg_imgs)
        
        return {
            'text_sequences': text_sequences[:seq_len],
            'segment_lengths': segment_lengths[:seq_len],
            'gold_images': gold_images,
            'negative_images': negative_images,
        }


def create_dummy_dataset(
    num_recipes: int = 100,
    max_seq_len: int = 5,
    max_segment_len: int = 20,
    num_negatives: int = 5,
    vocab_size: int = 10000,
    image_dim: int = 2048
) -> List[Dict]:
    """
    Create dummy dataset for testing.
    
    Args:
        num_recipes: Number of recipes to generate
        max_seq_len: Maximum sequence length
        max_segment_len: Maximum segment length
        num_negatives: Number of negative samples
        vocab_size: Vocabulary size
        image_dim: Image embedding dimension
        
    Returns:
        List of recipe dictionaries
    """
    recipes = []
    
    for _ in range(num_recipes):
        seq_len = np.random.randint(2, max_seq_len + 1)
        steps = []
        
        for _ in range(seq_len):
            segment_len = np.random.randint(5, max_segment_len + 1)
            tokens = np.random.randint(0, vocab_size, segment_len).tolist()
            
            gold_image = np.random.randn(image_dim).astype(np.float32)
            negative_images = [
                np.random.randn(image_dim).astype(np.float32)
                for _ in range(num_negatives)
            ]
            
            step = {
                'tokens': tokens,
                'gold_image': gold_image,
                'negative_images': negative_images,
            }
            steps.append(step)
        
        recipe = {'steps': steps}
        recipes.append(recipe)
    
    return recipes


class RecipeDataLoader:
    """
    Convenience class for creating DataLoaders.
    """
    
    @staticmethod
    def create_loaders(
        recipes: List[Dict],
        batch_size: int = 8,
        train_split: float = 0.8,
        val_split: float = 0.1,
        num_workers: int = 4,
        max_seq_len: int = 5,
        max_segment_len: int = 20,
        num_negatives: int = 5,
        vocab_size: int = 10000,
        image_dim: int = 2048,
        seed: int = 42,
    ) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
        """
        Create train/val/test DataLoaders.
        
        Args:
            recipes: List of recipe dictionaries
            batch_size: Batch size
            train_split: Proportion for training
            val_split: Proportion for validation
            num_workers: Number of data loading workers
            max_seq_len: Maximum sequence length
            max_segment_len: Maximum segment length
            num_negatives: Number of negative samples
            vocab_size: Vocabulary size
            image_dim: Image embedding dimension
            seed: Random seed
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Split data
        num_recipes = len(recipes)
        indices = np.random.permutation(num_recipes)
        
        train_idx = int(num_recipes * train_split)
        val_idx = int(num_recipes * (train_split + val_split))
        
        train_recipes = [recipes[i] for i in indices[:train_idx]]
        val_recipes = [recipes[i] for i in indices[train_idx:val_idx]]
        test_recipes = [recipes[i] for i in indices[val_idx:]]
        
        # Create datasets
        train_dataset = RecipeDataset(
            train_recipes,
            max_seq_len=max_seq_len,
            max_segment_len=max_segment_len,
            num_negatives=num_negatives,
            vocab_size=vocab_size,
        )
        
        val_dataset = RecipeDataset(
            val_recipes,
            max_seq_len=max_seq_len,
            max_segment_len=max_segment_len,
            num_negatives=num_negatives,
            vocab_size=vocab_size,
        ) if len(val_recipes) > 0 else None
        
        test_dataset = RecipeDataset(
            test_recipes,
            max_seq_len=max_seq_len,
            max_segment_len=max_segment_len,
            num_negatives=num_negatives,
            vocab_size=vocab_size,
        ) if len(test_recipes) > 0 else None
        
        # Create loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ) if val_dataset is not None else None
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ) if test_dataset is not None else None
        
        return train_loader, val_loader, test_loader
