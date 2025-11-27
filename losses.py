"""
VRSS Loss Functions
Loss computation for training the VRSS retrieval model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VRSSLoss(nn.Module):
    """
    Combined loss function for VRSS model.
    Combines reconstruction loss (VAE) and retrieval loss (hinge loss).
    """
    def __init__(self, margin=0.2, beta=1.7):
        super(VRSSLoss, self).__init__()
        self.margin = margin
        self.beta = beta
        
    def vae_loss(self, generated_image, gold_image, mean, logvar, prior_mean, prior_logvar):
        """
        Variational Autoencoder loss (reconstruction + KL divergence).
        
        Args:
            generated_image: (batch_size, image_dim)
            gold_image: (batch_size, image_dim)
            mean: (batch_size, latent_dim) - inference mean
            logvar: (batch_size, latent_dim) - inference logvar
            prior_mean: (batch_size, latent_dim) - prior mean
            prior_logvar: (batch_size, latent_dim) - prior logvar
        Returns:
            vae_loss: scalar
        """
        # Reconstruction loss (MSE between generated and gold image)
        reconstruction_loss = F.mse_loss(generated_image, gold_image)
        
        # KL divergence between inference distribution and prior
        kl_loss = -0.5 * torch.mean(
            1 + logvar - prior_logvar - 
            (logvar.exp() + (mean - prior_mean).pow(2)) / prior_logvar.exp()
        )
        
        return reconstruction_loss + kl_loss
    
    def hinge_loss(self, generated_image, gold_image, negative_images):
        """
        Max-margin hinge loss for image retrieval.
        
        Args:
            generated_image: (batch_size, image_dim)
            gold_image: (batch_size, image_dim)
            negative_images: (batch_size, num_negatives, image_dim)
        Returns:
            hinge_loss: scalar
        """
        # Cosine similarity
        def cosine_similarity(x, y):
            return F.cosine_similarity(x, y)
        
        batch_size, num_negatives = negative_images.shape[0], negative_images.shape[1]
        
        # Similarity between generated and gold image
        pos_sim = cosine_similarity(generated_image, gold_image)  # (batch_size,)
        
        # Similarities with negative images
        neg_sims = []
        for i in range(num_negatives):
            neg_sim = cosine_similarity(generated_image, negative_images[:, i, :])
            neg_sims.append(neg_sim)
        neg_sims = torch.stack(neg_sims, dim=1)  # (batch_size, num_negatives)
        
        # Hinge loss
        loss = torch.mean(torch.clamp(self.margin - pos_sim.unsqueeze(1) + neg_sims, min=0))
        
        return loss
    
    def forward(self, model_output, gold_images, negative_images):
        """
        Compute total loss.
        
        Args:
            model_output: dict with model outputs
            gold_images: list of (batch_size, image_dim) gold image embeddings
            negative_images: list of (batch_size, num_negatives, image_dim)
        Returns:
            total_loss: scalar
        """
        seq_len = len(model_output['generated_images'])
        
        reconstruction_loss = 0
        retrieval_loss = 0
        
        for t in range(seq_len):
            # VAE loss
            vae_loss_t = self.vae_loss(
                model_output['generated_images'][t],
                gold_images[t],
                model_output['latent_means'][t],
                model_output['latent_logvars'][t],
                model_output['prior_means'][t],
                model_output['prior_logvars'][t]
            )
            reconstruction_loss += vae_loss_t
            
            # Hinge loss for retrieval
            hinge_loss_t = self.hinge_loss(
                model_output['generated_images'][t],
                gold_images[t],
                negative_images[t]
            )
            retrieval_loss += hinge_loss_t
        
        # Total loss
        total_loss = (reconstruction_loss + self.beta * retrieval_loss) / seq_len
        
        return total_loss
