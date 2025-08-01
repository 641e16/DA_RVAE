# OLD CODE: initial prototype of the RVAE

import torch
import torch.nn as nn
import numpy as np
from models.base_model import BaseVAE
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import logm, expm
from utils.spd_utils import ensure_spd, safe_distance_riemann
import copy

class RiemannianVAE(BaseVAE):
    """VAE model that operates on the SPD manifold using Riemannian geometry"""
    
    def __init__(self, n_channels, latent_dim, seed=11):
        super().__init__(n_channels, latent_dim, seed)
        
        # dimension of vectorized upper triangular part of SPD matrix
        self.spd_dim = (n_channels * (n_channels + 1)) // 2 # n(n+1)/2
        self.epsilon = 1e-6  # numerical stability term
        
        # Encoder network: SPD_dim -> 128 -> 64
        self.encoder = nn.Sequential(
            nn.Linear(self.spd_dim, 128),  # first dense layer
            nn.LeakyReLU(0.2),  # activation with negative slope
            nn.BatchNorm1d(128),  # normalize activations
            nn.Dropout(0.2),  # prevent overfitting
            nn.Linear(128, 64),  # second dense layer
            nn.LeakyReLU(0.2),  # activation
            nn.BatchNorm1d(64)  # final normalization
        )
        
        # Two parallel layers for mean and log-variance
        self.fc_mu = nn.Linear(64, latent_dim)  # maps to latent mean
        self.fc_logvar = nn.Linear(64, latent_dim)  # maps to latent log-variance
        
        # Decoder network: latent_dim -> 64 -> 128 -> SPD_dim
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),  # first dense layer
            nn.LeakyReLU(0.2),  # activation
            nn.BatchNorm1d(64),  # normalize
            nn.Dropout(0.2),  # regularize
            nn.Linear(64, 128),  # second dense layer
            nn.LeakyReLU(0.2),  # activation
            nn.BatchNorm1d(128),  # normalize
            nn.Linear(128, self.spd_dim)  # final layer to SPD dimension
        )

        self.reference = None  # reference point for tangent space

        self.init_weights()
    
    def set_reference_point(self, data):
        """Compute reference point as Riemannian mean of data"""
        ref = mean_riemann(data.cpu().numpy())
        #ref = ensure_spd(ref, self.epsilon)
        # convert to torch tensor
        self.reference = torch.tensor(
            ref,
            device=data.device,
            dtype=torch.float32
        )
        print("Reference point set")
    
    def to_tangent_space(self, x):
        """Map SPD matrices to tangent space with enhanced stability."""
        if self.reference is None:
            self.set_reference_point(x)
        
        batch_size = x.shape[0]
        tangent_vectors = []
        
        # convert to numpy for Riemannian operations 
        # TODO: maybe make a function for to convert to numpy for riem op
        x_np = x.cpu().numpy().astype(np.float64)
        ref_np = self.reference.cpu().numpy().astype(np.float64)
        
        # prepare reference matrix more carefully
        ref_np = ensure_spd(ref_np, self.epsilon)
        
        # compute eigendecomposition of reference for stability
        ref_evals, ref_evecs = np.linalg.eigh(ref_np)
        ref_evals = np.maximum(ref_evals, self.epsilon)
        ref_isqrt = ref_evecs @ np.diag(1.0 / np.sqrt(ref_evals)) @ ref_evecs.T
        
        for i in range(batch_size):
            x_i = ensure_spd(x_np[i], self.epsilon)
            
            # use whitened matrix approach for stability???
            whitened = ref_isqrt @ x_i @ ref_isqrt
            
            # compute logarithm via eigendecomposition
            w_evals, w_evecs = np.linalg.eigh(whitened)
            w_evals = np.maximum(w_evals,self.epsilon)
            log_whitened = w_evecs @ np.diag(np.log(w_evals)) @ w_evecs.T
            
            tangent_vectors.append(log_whitened)
        
        # convert back to torch tensors
        tangent_vectors = torch.tensor(
            np.stack(tangent_vectors),
            device=x.device,
            dtype=torch.float32
        )
        
        return self.vectorize(tangent_vectors)

    
    def from_tangent_space(self, h):
        """Map from tangent space back to SPD manifold with more numerical stability."""
        # check if input is a flattened vector
        h_mat = self.unvectorize(h)
        
        batch_size = h_mat.shape[0]
        result = np.zeros((batch_size, self.n_channels, self.n_channels))
        
        # convert to numpy for Riemannian operations
        v_np = h_mat.cpu().detach().numpy().astype(np.float64)
        ref_np = self.reference.cpu().numpy().astype(np.float64)
        
        for i in range(batch_size):
            # ensure symmetry of tangent vector (stability fix)
            tangent_vector = (v_np[i] + v_np[i].T) / 2
            
            # use eigendecomposition for stable matrix exponential instead of scipy's expm
            evals, evecs = np.linalg.eigh(tangent_vector)
            
            # clip extreme eigenvalues (stability fix againn)
            max_abs_eval = np.max(np.abs(evals))
            if max_abs_eval > 20:
                evals = evals * (20 / max_abs_eval)
                print(f"Scaled eigenvalues to prevent overflow: {max_abs_eval:.2e} -> 20")
            
            # compute exponential map via stable eigendecomposition
            exp_evals = np.exp(evals)
            exp_mat = evecs @ np.diag(exp_evals) @ evecs.T
            
            # map through reference point
            result[i] = ref_np @ exp_mat
            
            # use stronger regularization for larger matrices
            result[i] = ensure_spd(result[i], self.epsilon)

            # explicitly enforce symmetry after mapping (additional fix that maybe might help?)
            result[i] = (result[i] + result[i].T) / 2
    
        # convert back to torch tensor
        return torch.tensor(result, dtype=h.dtype, device=h.device)
    
    '''
    def to_tangent_space(self, x):
        """Map SPD matrices to tangent space"""
        if self.reference is None:
            self.set_reference_point(x)  # compute reference if needed
            print('Reference point set: ', self.reference)
            
        batch_size = x.shape[0]
        tangent_vectors = []
        
        # convert to numpy for riemannian ops
        x_np = x.cpu().numpy().astype(np.float64)
        ref_np = self.reference.cpu().numpy().astype(np.float64)
        
        for i in range(batch_size):
            x_i = ensure_spd(x_np[i], self.epsilon)  # ensure SPD
            # compute inverse of reference point
            ref_inv = np.linalg.inv(ref_np + self.epsilon * np.eye(self.n_channels))
            # compute logarithmic map
            tang = logm(np.matmul(ref_inv, x_i))
            tangent_vectors.append(tang)
            
        # convert back to torch tensors
        tangent_vectors = torch.tensor(
            np.stack(tangent_vectors), 
            device=x.device,
            dtype=torch.float32
        )
        return self.vectorize(tangent_vectors)  # vectorize upper triangular part
    
    def from_tangent_space(self, v):
        """Map vectors back to SPD manifold"""
        v_mat = self.unvectorize(v)  # convert vector to matrix
        batch_size = v_mat.shape[0]
        spd_matrices = []
        
        # convert to numpy
        v_np = v_mat.cpu().detach().numpy().astype(np.float64)
        ref_np = self.reference.cpu().numpy().astype(np.float64)
        
        for i in range(batch_size):
            # compute exponential map
            spd = np.matmul(ref_np, expm(v_np[i] + self.epsilon * np.eye(self.n_channels))
            )
            spd = ensure_spd(spd, self.epsilon)  # ensure SPD
            spd_matrices.append(spd)
            
        # convert back to torch tensors
        return torch.tensor(
            np.stack(spd_matrices), 
            device=v.device,
            dtype=torch.float32
        )
    '''
    
    def vectorize(self, x):
        """Convert matrices to vectors (upper triangular part)"""
        idx = torch.triu_indices(self.n_channels, self.n_channels)
        return x[:, idx[0], idx[1]]
    
    def unvectorize(self, v):
        """Convert vectors back to symmetric matrices"""
        batch_size = v.shape[0]
        # create empty matrices
        matrix = torch.zeros(
            batch_size, 
            self.n_channels, 
            self.n_channels, 
            device=v.device,
            dtype=v.dtype
        )
        # get indices for upper triangular part
        idx = torch.triu_indices(self.n_channels, self.n_channels)
        # fill upper and lower triangular parts
        matrix[:, idx[0], idx[1]] = v
        matrix[:, idx[1], idx[0]] = v  # ensure symmetry
        return matrix
    
    def encode(self, x):
        """Encode input SPD matrices to latent space"""
        h = self.to_tangent_space(x)  # map to tangent space
        h = self.encoder(h)  # encode
        return self.fc_mu(h), self.fc_logvar(h)  # return mean and log-variance
    
    def decode(self, z):
        """Decode latent vectors back to SPD matrices"""
        h = self.decoder(z)  # decode
        return self.from_tangent_space(h)  # map back to SPD manifold
    
    def reparameterize(self, mu, logvar, diversity_scale = None):
        """Wrapped normal sampling in latent space kinda"""
        # maintain latent space dimensionality
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std  # stay in latent space
        
        # add manifold-aware perturbation
        h = self.decoder[:-1](z)  # decode to 128D
        tangent_vecs = self.decoder[-1](h)  # 128D -> 6D (SPD tangent)
        
        # symmetric noise in tangent space
        tangent_mats = self.unvectorize(tangent_vecs) # 6D -> 3x3 SPD so i convert them to matrix to add noise
        noise = 0.5*(torch.randn_like(tangent_mats) + torch.randn_like(tangent_mats).transpose(-1,-2))
        perturbed = tangent_mats + noise * 0.001  # add small scaled noise -> noise is symmetric (done by averaging with its transpose)
        
        # map back to latent space via encoder
        perturbed_vecs = self.vectorize(perturbed)
        with torch.no_grad():
            new_mu, _ = self.encode(self.from_tangent_space(perturbed_vecs))
            
        return new_mu  #instead of returning the original sampled vector, return this "manifold-aware" latent vector


    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        # decode from modified latent vector
        return self.from_tangent_space(self.decoder(z)), mu, logvar

    def loss_function(self, recon_x, x, mu, logvar, beta=0.0001):
        """Compute loss with metric learning and return individual components!"""
        batch_size = x.size(0)
        
        # reconstruction loss (using Riemannian distance)
        riem_dist = []
        recon_np = recon_x.detach().cpu().numpy().astype(np.float64)
        x_np = x.detach().cpu().numpy().astype(np.float64)
        
        for i in range(batch_size):
            dist = safe_distance_riemann(recon_np[i], x_np[i], self.epsilon)
            riem_dist.append(dist)
        
        riem_dist = torch.tensor(riem_dist, device=x.device, dtype=torch.float32)
        recon_loss = riem_dist.mean()
        
        # KL divergence
        raw_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        min_kl = 0.25 * self.latent_dim #0.03 before -> 0.15
        kl_loss = torch.max(raw_kl, torch.tensor(min_kl, device=x.device))

        # L2 regularization
        l2_reg = 0.0
        for param in self.parameters():
            l2_reg += torch.norm(param)
        
        # total loss
        total_loss = recon_loss + beta * kl_loss + 1e-6 * l2_reg
        
        # Return all components
        return total_loss, recon_loss, kl_loss, l2_reg


    def train_model(self, train_loader, epochs, device='cpu', beta_start=0.0001, beta_end=0.01, early_stopping_patience=100, seed=11):
        """Train the VAE and return the best model with complete training history"""
        self.train()
        
        # initialize history tracking
        history = {
            'loss': [],
            'recon_loss': [],
            'kl_loss': [],
            'learning_rate': [],
            'epoch': []
        }
        
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min',
            factor=0.5,
            patience=20,
            verbose=True
        )
        
        # early stopping setup
        best_loss = float('inf')
        best_state_dict = None
        patience_counter = 0
        max_patience = early_stopping_patience
        
        # reference point calculation (ensure it's set)
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device).float()
            if self.reference is None:
                self.set_reference_point(data)
            break
        
        for epoch in range(epochs):
            total_loss = 0
            recon_loss_total = 0
            kl_loss_total = 0
            n_batches = 0
            
            for batch_idx, (data, _) in enumerate(train_loader):
                data = data.to(device).float()
                optimizer.zero_grad()
                
                # forward pass
                recon_batch, mu, logvar = self(data)
                
                # calculate beta for this epoch
                beta = beta_start + (beta_end - beta_start) * min(1.0, epoch/50)
                
                # calculate total loss
                loss, recon_loss, kl_loss, l2_reg = self.loss_function(
                    recon_batch, 
                    data, 
                    mu, 
                    logvar,
                    beta=beta
                )
                
                
                if not torch.isnan(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                    optimizer.step()
                    
                    total_loss += loss.item()
                    recon_loss_total += recon_loss
                    kl_loss_total += kl_loss
                    n_batches += 1
            
            if n_batches > 0:
                avg_loss = total_loss / n_batches
                avg_recon_loss = recon_loss_total / n_batches
                avg_kl_loss = kl_loss_total / n_batches
                current_lr = optimizer.param_groups[0]['lr']
                
                # Store in history
                history['loss'].append(avg_loss)
                history['recon_loss'].append(avg_recon_loss)
                history['kl_loss'].append(avg_kl_loss)
                history['learning_rate'].append(current_lr)
                history['epoch'].append(epoch)
                
                scheduler.step(avg_loss)
                
                # save best model
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_state_dict = copy.deepcopy(self.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= max_patience:
                    print(f'Early stopping at epoch {epoch}')
                    print(f'Loading best model with loss: {best_loss:.4f}')
                    self.load_state_dict(best_state_dict)
                    break
                
                if epoch % 10 == 0:
                    print(f'Epoch {epoch}: Loss = {avg_loss:.4f}, Recon = {avg_recon_loss:.4f}, '
                        f'KL = {avg_kl_loss:.4f}, LR = {current_lr:.6f}, Patience = {patience_counter}')
        
        # ensure to return the best model even if we don't trigger early stopping
        if best_state_dict is not None and not patience_counter >= max_patience:
            self.load_state_dict(best_state_dict)
        
        # add best loss to history
        history['best_loss'] = best_loss
        
        return self, history