"""
Inference script for VRSS model.
Retrieves images for a given sequence of recipe instruction text.

Usage:
    python inference.py --checkpoint path/to/model.pt --text "recipe text here"
"""

import argparse
import torch
import numpy as np
from typing import List, Dict, Tuple

from models import VRSSRetrievalModel
from config import ModelConfig


class VRSSInference:
    """Inference pipeline for VRSS model."""
    
    def __init__(
        self,
        model_path: str,
        model_config: ModelConfig,
        device: str = "cuda"
    ):
        """
        Initialize inference pipeline.
        
        Args:
            model_path: Path to trained model checkpoint
            model_config: Model configuration
            device: Device to use ("cuda" or "cpu")
        """
        self.device = device
        
        # Create model
        self.model = VRSSRetrievalModel(
            vocab_size=model_config.vocab_size,
            embedding_dim=model_config.embedding_dim,
            hidden_dim=model_config.hidden_dim,
            latent_dim=model_config.latent_dim,
            image_dim=model_config.image_dim,
            dropout=model_config.dropout,
        ).to(device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        print(f"Model loaded from {model_path}")
    
    def retrieve_images(
        self,
        text_sequences: torch.Tensor,
        image_bank: torch.Tensor,
        top_k: int = 1,
        segment_lengths: torch.Tensor = None,
    ) -> List[Dict]:
        """
        Retrieve images for given text sequences.
        
        Args:
            text_sequences: (batch_size, seq_len, segment_len) token indices
            image_bank: (num_images, image_dim) image embeddings
            top_k: Number of top images to retrieve
            segment_lengths: (batch_size, seq_len) lengths of each segment
            
        Returns:
            List of dictionaries with:
            - generated_image: Generated image embedding
            - top_k_indices: Indices of top-k similar images
            - top_k_similarities: Similarity scores
        """
        with torch.no_grad():
            # Forward pass
            model_output = self.model(text_sequences.to(self.device), segment_lengths)
            generated_images = model_output['generated_images']
            
            seq_len = len(generated_images)
            results = []
            
            for t in range(seq_len):
                gen_img = generated_images[t]  # (batch_size, image_dim)
                
                # Compute similarities with all images in bank
                similarities = torch.nn.functional.cosine_similarity(
                    gen_img.unsqueeze(1),  # (batch_size, 1, image_dim)
                    image_bank.unsqueeze(0),  # (1, num_images, image_dim)
                    dim=2
                )  # (batch_size, num_images)
                
                # Get top-k
                top_k_sims, top_k_idx = torch.topk(similarities, top_k, dim=1)
                
                results.append({
                    'generated_image': gen_img.cpu().numpy(),
                    'top_k_indices': top_k_idx.cpu().numpy(),
                    'top_k_similarities': top_k_sims.cpu().numpy(),
                })
        
        return results
    
    def get_generated_embeddings(
        self,
        text_sequences: torch.Tensor,
        segment_lengths: torch.Tensor = None,
    ) -> List[np.ndarray]:
        """
        Get generated image embeddings for text sequences.
        
        Args:
            text_sequences: (batch_size, seq_len, segment_len) token indices
            segment_lengths: (batch_size, seq_len) lengths of each segment
            
        Returns:
            List of (batch_size, image_dim) arrays for each time step
        """
        with torch.no_grad():
            model_output = self.model(text_sequences.to(self.device), segment_lengths)
            generated_images = model_output['generated_images']
            
            return [img.cpu().numpy() for img in generated_images]
    
    def get_latent_representations(
        self,
        text_sequences: torch.Tensor,
        segment_lengths: torch.Tensor = None,
    ) -> List[np.ndarray]:
        """
        Get latent topic representations for text sequences.
        
        Args:
            text_sequences: (batch_size, seq_len, segment_len) token indices
            segment_lengths: (batch_size, seq_len) lengths of each segment
            
        Returns:
            List of (batch_size, latent_dim) arrays for each time step
        """
        with torch.no_grad():
            model_output = self.model(text_sequences.to(self.device), segment_lengths)
            latent_samples = model_output['latent_samples']
            
            return [latent.cpu().numpy() for latent in latent_samples]


def create_dummy_recipe_data(
    vocab_size: int = 10000,
    image_dim: int = 2048,
    num_images: int = 1000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create dummy data for inference testing.
    
    Returns:
        text_sequences: (1, seq_len, segment_len)
        image_bank: (num_images, image_dim)
    """
    seq_len = 5
    segment_len = 20
    
    # Dummy text
    text_sequences = torch.randint(0, vocab_size, (1, seq_len, segment_len))
    
    # Dummy image bank
    image_bank = torch.randn(num_images, image_dim)
    
    return text_sequences, image_bank


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='VRSS Inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--vocab_size', type=int, default=10000)
    parser.add_argument('--embedding_dim', type=int, default=500)
    parser.add_argument('--hidden_dim', type=int, default=500)
    parser.add_argument('--latent_dim', type=int, default=500)
    parser.add_argument('--image_dim', type=int, default=2048)
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--top_k', type=int, default=1, help='Number of top images to retrieve')
    parser.add_argument('--num_test_images', type=int, default=1000, help='Number of images in bank')
    
    args = parser.parse_args()
    
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    
    # Create model config
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        image_dim=args.image_dim,
    )
    
    # Initialize inference
    print("Initializing inference pipeline...")
    inference = VRSSInference(
        model_path=args.checkpoint,
        model_config=model_config,
        device=args.device,
    )
    
    # Create dummy data
    print("Creating dummy recipe data...")
    text_sequences, image_bank = create_dummy_recipe_data(
        vocab_size=args.vocab_size,
        image_dim=args.image_dim,
        num_images=args.num_test_images,
    )
    
    image_bank = image_bank.to(args.device)
    
    # Retrieve images
    print("Retrieving images...")
    results = inference.retrieve_images(
        text_sequences=text_sequences,
        image_bank=image_bank,
        top_k=args.top_k,
    )
    
    print("\n" + "="*60)
    print("Retrieval Results")
    print("="*60)
    
    for t, result in enumerate(results):
        print(f"\nStep {t + 1}:")
        print(f"  Generated embedding shape: {result['generated_image'].shape}")
        print(f"  Top-{args.top_k} image indices: {result['top_k_indices'][0]}")
        print(f"  Top-{args.top_k} similarities: {result['top_k_similarities'][0]}")
    
    # Get latent representations
    print("\n" + "="*60)
    print("Latent Representations")
    print("="*60)
    
    latents = inference.get_latent_representations(text_sequences)
    for t, latent in enumerate(latents):
        print(f"Step {t + 1}: latent shape = {latent.shape}, "
              f"mean = {latent.mean():.4f}, std = {latent.std():.4f}")


if __name__ == "__main__":
    main()
