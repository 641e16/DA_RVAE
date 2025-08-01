import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseVAE(nn.Module, ABC):
    """Base class for all VAE models"""
    
    def __init__(self, n_channels, latent_dim, seed=42):
        super().__init__()
        self.n_channels = n_channels
        self.latent_dim = latent_dim
        self.seed = seed
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
    @abstractmethod
    def encode(self, x, class_idx=None):
        """Encode input to latent space"""
        pass
    
    @abstractmethod
    def decode(self, z, class_idx=None):
        """Decode latent representation to input space"""
        pass
    
    @abstractmethod
    def reparameterize(self, mu, logvar):
        """Perform reparameterization trick"""
        pass
    
    @abstractmethod
    def forward(self, x, class_idx=None):
        """Forward pass through the model"""
        pass
    
    @abstractmethod
    def loss_function(self, *args, **kwargs):
        """Compute loss function"""
        pass
    
    def initialize_weights(m):
        """Initialize network weights determininistically"""
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
            if m.bias is not None: # for batch normalization
                nn.init.zeros_(m.bias) # set bias to zero

    def init_weights(self):
        """Initialize model weights"""
        def _initialize_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            
        # apply initialization function to all modules
        self.apply(_initialize_weights)

    def train_model(self):
        """Train model"""
        pass