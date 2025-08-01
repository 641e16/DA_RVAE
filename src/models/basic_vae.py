import torch
from torch import nn
import numpy as np
from .base_model import BaseVAE

class BasicVAE(BaseVAE):
    def __init__(self, n_channels, latent_dim, seed=11):
        """A standard VAE that flattens covariance matrices internally"""
        super().__init__(n_channels, latent_dim, seed)
        torch.manual_seed(seed)
        self.n_channels = n_channels
        self.input_dim = (self.n_channels * (self.n_channels + 1)) // 2
        
        
        # Encoder
        self.encoder = nn.Sequential(
            # Block 1: spd_dim -> 32
            nn.Linear(self.input_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            # Block 2: 32 -> 64
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),

            # Block 3: 64 -> 16 (Bottleneck)
            nn.Linear(64, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),

            # Block 4: 16 -> 32
            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU()
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),

            nn.Linear(16, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            nn.Linear(32, self.input_dim)
        )

    def vectorize(self, x_mat):
        """Convert symmetric matrices to vectors"""
        idx = torch.triu_indices(self.n_channels, self.n_channels, device=x_mat.device)
        return x_mat[:, idx[0], idx[1]]
    
    def unvectorize(self, v):
        """Convert vectors back to symmetric matrices"""
        batch_size = v.shape[0]
        matrix = torch.zeros(batch_size, self.n_channels, self.n_channels, device=v.device, dtype=v.dtype)
        idx = torch.triu_indices(self.n_channels, self.n_channels, device=v.device)
        matrix[:, idx[0], idx[1]] = v
        matrix[:, idx[1], idx[0]] = v
        return matrix

    def reparameterize(self, mu, logvar, diversity_scale=1):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x_mat):
        """forward pass"""
        mu, logvar, _ = self.encode(x_mat)
        z = self.reparameterize(mu, logvar)
        recon_mat, recon_vec  = self.decode(z)
        
        return recon_mat, z, mu, logvar, None, recon_vec

    def loss_function(self, recon_vec, x_mat, mu, logvar, beta, **kwargs):
        """
        Loss function now compares the reconstructed vector with the
        vectorized version of the original matrix.
        """
        target_vec = self.vectorize(x_mat)
        
        recon_loss = nn.functional.mse_loss(recon_vec, target_vec)
        
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss /= x_mat.size(0) # Average over batch

        total_loss = recon_loss + (beta * kl_loss)

        
        return total_loss, recon_loss, kl_loss, torch.tensor(0.0), torch.tensor(0.0)

    def encode(self, x_mat):
        """Encodes a batch of matrices into latent space parameters"""
        x_vec = self.vectorize(x_mat)
        h = self.encoder(x_vec)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        return mu, logvar, h

    def decode(self, z):
        """Decodes a latent vector z into a reconstructed vector"""
        recon_vec = self.decoder(z)
        recon_mat = self.unvectorize(recon_vec)
        return recon_mat, recon_vec

    def train_model(self, train_loader, epochs, device, beta_start, beta_end, **kwargs):
        """
        Adapted training loop. It now expects the data from the loader
        to be matrices, as the forward pass handles vectorization
        """
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        history = {'loss': [], 'recon_loss': [], 'kl_loss': []}

        for epoch in range(epochs):
            self.train()
            total_loss, total_recon, total_kl = 0, 0, 0
            
            for batch_idx, (data_mat_batch, _) in enumerate(train_loader):
                data_mat_batch = data_mat_batch.to(device) # This is a batch of matrices
                
                optimizer.zero_grad()
                
                recon_mat, z, mu, logvar, _, recon_vec  = self.forward(data_mat_batch)
                
                beta = beta_start + (beta_end - beta_start) * min(1.0, epoch / (epochs * 0.8))

                loss, recon_loss, kl_loss, _, _ = self.loss_function(recon_vec, data_mat_batch, mu, logvar, beta)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                total_recon += recon_loss.item()
                total_kl += kl_loss.item()

            avg_loss = total_loss / len(train_loader)
            history['loss'].append(avg_loss)
            history['recon_loss'].append(total_recon / len(train_loader))
            history['kl_loss'].append(total_kl / len(train_loader))
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Recon={history['recon_loss'][-1]:.4f}, KL={history['kl_loss'][-1]:.4f}")

        return self, history