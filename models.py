"""
VRSS Model Components
Core neural network modules for Variational Recurrent Sequence-to-Sequence retrieval.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class TextEncoder(nn.Module):
    """
    Bi-directional GRU text encoder for encoding recipe instruction steps.
    Uses hierarchical encoding: first encodes each text segment, then combines sequences.
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout=0.3):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.segment_gru = nn.GRU(
            embedding_dim, 
            hidden_dim, 
            batch_first=True, 
            bidirectional=True,
            dropout=dropout if hidden_dim > 1 else 0
        )
        self.sequence_gru = nn.GRU(
            hidden_dim * 2,  # concatenated bi-directional outputs
            hidden_dim,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if hidden_dim > 1 else 0
        )
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        
    def forward(self, text_sequences, segment_lengths=None):
        """
        Args:
            text_sequences: (batch_size, seq_len, segment_len) token indices
            segment_lengths: (batch_size, seq_len) lengths of each segment
        Returns:
            segment_encodings: (batch_size, seq_len, hidden_dim * 2)
            sequence_hidden: (batch_size, hidden_dim * 2)
        """
        batch_size, seq_len, segment_len = text_sequences.shape
        
        # Reshape for segment encoding
        text_flat = text_sequences.view(batch_size * seq_len, segment_len)
        
        # Embed tokens
        embedded = self.embedding(text_flat)  # (batch_size*seq_len, segment_len, embedding_dim)
        
        # Encode each segment with bi-GRU
        if segment_lengths is not None:
            segment_lengths_flat = segment_lengths.view(-1)
            packed = pack_padded_sequence(
                embedded, 
                segment_lengths_flat.cpu(), 
                batch_first=True, 
                enforce_sorted=False
            )
            packed_output, hidden = self.segment_gru(packed)
            segment_output, _ = pad_packed_sequence(packed_output, batch_first=True)
        else:
            segment_output, hidden = self.segment_gru(embedded)
        
        # Get final hidden states (forward + backward concatenated)
        # hidden shape: (2, batch_size*seq_len, hidden_dim)
        forward_hidden = hidden[0]  # (batch_size*seq_len, hidden_dim)
        backward_hidden = hidden[1]  # (batch_size*seq_len, hidden_dim)
        segment_encodings_flat = torch.cat([forward_hidden, backward_hidden], dim=1)
        
        # Reshape back
        segment_encodings = segment_encodings_flat.view(batch_size, seq_len, -1)
        
        # Encode sequence with bi-GRU
        sequence_output, sequence_hidden = self.sequence_gru(segment_encodings)
        
        forward_seq = sequence_hidden[0]  # (batch_size, hidden_dim)
        backward_seq = sequence_hidden[1]  # (batch_size, hidden_dim)
        sequence_context = torch.cat([forward_seq, backward_seq], dim=1)
        
        return segment_encodings, sequence_output


class AttentionModule(nn.Module):
    """
    Attention mechanism to capture global context.
    Computes attention weights between current text passage and all passages in sequence.
    """
    def __init__(self, hidden_dim):
        super(AttentionModule, self).__init__()
        self.attention_weight = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, current_hidden, all_hidden):
        """
        Args:
            current_hidden: (batch_size, hidden_dim) - hidden state of current passage
            all_hidden: (batch_size, seq_len, hidden_dim) - hidden states of all passages
        Returns:
            context: (batch_size, hidden_dim) - attention-weighted context
            attention_weights: (batch_size, seq_len)
        """
        batch_size, seq_len, hidden_dim = all_hidden.shape
        
        # Compute attention scores
        query = current_hidden.unsqueeze(1)  # (batch_size, 1, hidden_dim)
        scores = torch.bmm(query, all_hidden.transpose(1, 2))  # (batch_size, 1, seq_len)
        scores = scores.squeeze(1)  # (batch_size, seq_len)
        
        # Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=1)  # (batch_size, seq_len)
        
        # Compute context as weighted sum
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch_size, 1, seq_len)
            all_hidden  # (batch_size, seq_len, hidden_dim)
        ).squeeze(1)  # (batch_size, hidden_dim)
        
        return context, attention_weights


class LatentTopicVAE(nn.Module):
    """
    Variational Autoencoder for latent topic modeling.
    Maps text embeddings to latent topic space, conditioned on previous latent topic.
    """
    def __init__(self, hidden_dim, latent_dim):
        super(LatentTopicVAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # Prior networks: p(z_t | z_{t-1})
        self.prior_mean = nn.Linear(latent_dim, latent_dim)
        self.prior_logvar = nn.Linear(latent_dim, latent_dim)
        
        # Inference networks: q(z_t | z_{t-1}, h_t, c_t)
        self.inference_input = nn.Linear(hidden_dim * 2 + latent_dim, 512)
        self.inference_mean = nn.Linear(512, latent_dim)
        self.inference_logvar = nn.Linear(512, latent_dim)
        
        # Initialize prior with zero latent
        self.register_buffer('zero_latent', torch.zeros(1, latent_dim))
        
    def encode(self, current_hidden, context, prev_latent=None):
        """
        Encode to latent space using inference network.
        
        Args:
            current_hidden: (batch_size, hidden_dim * 2) - current text encoding
            context: (batch_size, hidden_dim) - attention context
            prev_latent: (batch_size, latent_dim) - previous time step latent
        Returns:
            z: (batch_size, latent_dim) - sampled latent
            mean: (batch_size, latent_dim)
            logvar: (batch_size, latent_dim)
        """
        if prev_latent is None:
            prev_latent = self.zero_latent.expand(current_hidden.shape[0], -1)
        
        # Inference network
        combined = torch.cat([prev_latent, current_hidden, context], dim=1)
        hidden = torch.relu(self.inference_input(combined))
        mean = self.inference_mean(hidden)
        logvar = self.inference_logvar(hidden)
        
        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mean + eps * std
        
        return z, mean, logvar
    
    def get_prior(self, prev_latent=None, batch_size=1):
        """
        Get prior distribution p(z_t | z_{t-1}).
        
        Args:
            prev_latent: (batch_size, latent_dim)
            batch_size: batch size if prev_latent is None
        Returns:
            prior_mean: (batch_size, latent_dim)
            prior_logvar: (batch_size, latent_dim)
        """
        if prev_latent is None:
            prev_latent = self.zero_latent.expand(batch_size, -1)
        
        prior_mean = self.prior_mean(prev_latent)
        prior_logvar = self.prior_logvar(prev_latent)
        
        return prior_mean, prior_logvar


class ImageGenerationNetwork(nn.Module):
    """
    Generates image embeddings from latent topics.
    Maps latent topic z_t to image embedding space.
    """
    def __init__(self, latent_dim, image_dim):
        super(ImageGenerationNetwork, self).__init__()
        self.mean_network = nn.Sequential(
            nn.Linear(latent_dim * 2, 1024),
            nn.ReLU(),
            nn.Linear(1024, image_dim)
        )
        self.logvar_network = nn.Sequential(
            nn.Linear(latent_dim * 2, 1024),
            nn.ReLU(),
            nn.Linear(1024, image_dim)
        )
        
    def forward(self, latent, prev_latent):
        """
        Generate image embedding from latent variables.
        
        Args:
            latent: (batch_size, latent_dim) - current latent topic
            prev_latent: (batch_size, latent_dim) - previous latent topic
        Returns:
            image_embedding: (batch_size, image_dim)
            mean: (batch_size, image_dim)
            logvar: (batch_size, image_dim)
        """
        combined = torch.cat([latent, prev_latent], dim=1)
        mean = self.mean_network(combined)
        logvar = self.logvar_network(combined)
        
        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        image_embedding = mean + eps * std
        
        return image_embedding, mean, logvar


class VRSSRetrievalModel(nn.Module):
    """
    Variational Recurrent Sequence-to-Sequence (VRSS) Retrieval Model.
    
    For stepwise recipe illustration, retrieves a sequence of images that best
    describe a sequence of text recipe instruction steps.
    """
    def __init__(
        self,
        vocab_size,
        embedding_dim=500,
        hidden_dim=500,
        latent_dim=500,
        image_dim=2048,
        dropout=0.3
    ):
        super(VRSSRetrievalModel, self).__init__()
        
        self.text_encoder = TextEncoder(vocab_size, embedding_dim, hidden_dim, dropout)
        self.attention = AttentionModule(hidden_dim * 2)
        self.vae = LatentTopicVAE(hidden_dim * 2, latent_dim)
        self.image_generator = ImageGenerationNetwork(latent_dim, image_dim)
        
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.image_dim = image_dim
        
    def forward(self, text_sequences, segment_lengths=None):
        """
        Forward pass for training and inference.
        
        Args:
            text_sequences: (batch_size, seq_len, segment_len) token indices
            segment_lengths: (batch_size, seq_len) lengths of each segment
        Returns:
            generated_images: list of (batch_size, image_dim) tensors
            latent_means: list of (batch_size, latent_dim) tensors
            latent_logvars: list of (batch_size, latent_dim) tensors
            prior_means: list of (batch_size, latent_dim) tensors
            prior_logvars: list of (batch_size, latent_dim) tensors
        """
        batch_size, seq_len, _ = text_sequences.shape
        
        # Encode text sequence
        segment_encodings, sequence_output = self.text_encoder(text_sequences, segment_lengths)
        
        # Store outputs
        generated_images = []
        latent_samples = []
        latent_means = []
        latent_logvars = []
        prior_means = []
        prior_logvars = []
        
        prev_latent = None
        
        # Process each time step
        for t in range(seq_len):
            current_hidden = segment_encodings[:, t, :]  # (batch_size, hidden_dim * 2)
            
            # Attention over all sequence hidden states
            context, attention_weights = self.attention(current_hidden, sequence_output)
            
            # Get prior from previous latent
            prior_mean, prior_logvar = self.vae.get_prior(prev_latent, batch_size)
            prior_means.append(prior_mean)
            prior_logvars.append(prior_logvar)
            
            # Encode to latent space (inference network)
            latent, mean, logvar = self.vae.encode(current_hidden, context, prev_latent)
            latent_samples.append(latent)
            latent_means.append(mean)
            latent_logvars.append(logvar)
            
            # Generate image from latent
            if prev_latent is None:
                prev_latent_for_gen = self.vae.zero_latent.expand(batch_size, -1)
            else:
                prev_latent_for_gen = prev_latent
            
            image_embedding, _, _ = self.image_generator(latent, prev_latent_for_gen)
            generated_images.append(image_embedding)
            
            # Update previous latent for next iteration
            prev_latent = latent.detach()
        
        return {
            'generated_images': generated_images,
            'latent_samples': latent_samples,
            'latent_means': latent_means,
            'latent_logvars': latent_logvars,
            'prior_means': prior_means,
            'prior_logvars': prior_logvars
        }
