import torch  
import torch.nn as nn  
import torch.nn.functional as F
import numpy as np  
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.distance import distance_riemann
import copy
from models.base_model import BaseVAE
from utils.spd_utils import ensure_spd
import gc
import scipy
import torch.linalg

class RVAE(BaseVAE):
    """needs modifications"""

    def __init__(self, n_channels, latent_dim, seed=11):
        super().__init__(n_channels, latent_dim, seed)
        
        torch.manual_seed(seed)
        self.spd_dim = (n_channels * (n_channels + 1)) // 2
        
        if n_channels <= 5:
            self.epsilon = 1e-6
        else:
            self.epsilon = 1e-5  # increased value for larger matrices
            print(f"Using {self.epsilon} as epsilon")
        
        # store reference point for the manifold
        self.reference = None
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # encoder network
        self.encoder = nn.Sequential(
            # Block 1: spd_dim -> 32
            nn.Linear(self.spd_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),
            #nn.Dropout(p=0.2),

            # Block 2: 32 -> 64
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            #nn.Dropout(p=0.2),

            # Block 3: 64 -> 16 (Bottleneck)
            nn.Linear(64, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),
            #nn.Dropout(p=0.2),

            # Block 4: 16 -> 32
            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),
            #nn.Dropout(p=0.2),

            # Block 5: 32 -> 64
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU()
        )

        # latent space parameters
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        
        self.decoder = nn.Sequential(
            # Block 1: latent_dim -> 32 
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            # Block 2: 32 -> 16
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),

            # Block 3: 16 -> 64
            nn.Linear(16, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),

            # Block 4: 64 -> 32
            nn.Linear(64, 32), # or nn.Linear(64, 64)
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            # Block 5: 32 -> self.spd_dim 
            nn.Linear(32, self.spd_dim)
        )

        self.init_weights()

    def _matrix_sqrt_pytorch(self, matrix_batch): # expects a batch of tensors
        """Computes batch-wise matrix square root: M = V @ diag(sqrt(L)) @ V.T"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0
        L, Q = torch.linalg.eigh(matrix_batch_sym)
        # clamp eigenvalues to be non-negative before sqrt
        L_clamped_for_sqrt = torch.clamp(L, min=0.0)
        L_sqrt = torch.sqrt(L_clamped_for_sqrt)
        return Q @ torch.diag_embed(L_sqrt) @ Q.transpose(-2, -1)

    def _matrix_inv_sqrt_pytorch(self, matrix_batch):
        """Computes batch-wise inverse matrix square root: M = V @ diag(1/sqrt(L)) @ V.T"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0
        L, Q = torch.linalg.eigh(matrix_batch_sym)
        L_inv_sqrt = L.pow(-0.5)
        return Q @ torch.diag_embed(L_inv_sqrt) @ Q.transpose(-2, -1)

    def _matrix_exp_pytorch(self, matrix_batch, max_abs_eig_clip=20.0):
        """Computes batch-wise matrix exponential: expm(M) = V @ diag(exp(L)) @ V.T"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0
        L, Q = torch.linalg.eigh(matrix_batch_sym)
        
        if max_abs_eig_clip is not None:
            max_abs_L_per_matrix = torch.max(torch.abs(L), dim=-1, keepdim=True)[0]
            scale_factor = torch.ones_like(max_abs_L_per_matrix)
            condition_to_clip = max_abs_L_per_matrix > max_abs_eig_clip
            # Avoid division by zero if max_abs_L_per_matrix is zero
            safe_max_abs_L = torch.where(condition_to_clip, 
                                        max_abs_L_per_matrix, 
                                        torch.ones_like(max_abs_L_per_matrix))
            scale_factor = torch.where(condition_to_clip, 
                                       max_abs_eig_clip / safe_max_abs_L, 
                                       scale_factor)
            L_scaled = L * scale_factor
        else:
            L_scaled = L
            
        exp_L = torch.exp(L_scaled)
        return Q @ torch.diag_embed(exp_L) @ Q.transpose(-2, -1)

    def _ensure_spd_pytorch(self, matrix_batch):
        """Ensures matrices in the batch are SPD by adding (epsilon - min_eig) * I"""
        matrix_batch_sym = (matrix_batch + matrix_batch.transpose(-2, -1)) / 2.0

        L_batch = torch.linalg.eigvalsh(matrix_batch_sym)
        min_L_batch = torch.min(L_batch, dim=-1, keepdim=True)[0]
        
        additive_factor = torch.clamp(1e-12 - min_L_batch, min=0.0)
        
        identity = torch.eye(matrix_batch_sym.shape[-1], 
                             device=matrix_batch_sym.device, 
                             dtype=matrix_batch_sym.dtype).unsqueeze(0)
                             
        matrix_batch_corrected = matrix_batch_sym + additive_factor.unsqueeze(-1) * identity
        matrix_batch_final = (matrix_batch_corrected + matrix_batch_corrected.transpose(-2, -1)) / 2.0
        return matrix_batch_final

    def set_reference_point(self, X_for_ref_tensor):
        """Compute global reference point as Riemannian mean and store as tensor."""
        # mean_riemann operates on CPU numpy arrays
        X_np_cpu = X_for_ref_tensor.detach().cpu().numpy().astype(np.float64)
        global_mean_np = mean_riemann(X_np_cpu)

        global_mean_np_spd = ensure_spd(global_mean_np, self.epsilon)
        
        self.reference = torch.tensor(global_mean_np_spd, 
                                      device=X_for_ref_tensor.device, 
                                      dtype=X_for_ref_tensor.dtype)
        print(f"Reference point set on device {self.reference.device} with shape {self.reference.shape}")

    def from_tangent_space(self, h): # h is output of decoder -> pytorch tensor
        """Map from tangent space back to SPD manifold"""
        h_mat = self.unvectorize(h) # shape (batch_size, n, n)
        
        if self.reference is None:
            print("Warning: Reference point is None in from_tangent_space. Using Identity as P_ref_sqrt.")
            # P_ref_sqrt will be a batch of identity matrices
            P_ref_sqrt_tensor_b = torch.eye(h_mat.shape[-1], device=h_mat.device, dtype=h_mat.dtype).unsqueeze(0).expand_as(h_mat)
        else:
            # self.reference is (n,n), _matrix_sqrt_pytorch handles single matrix by unsqueezing/squeezing if need
            # or make it explicitly (1,n,n) for broadcasting
            current_ref = self.reference
            if current_ref.ndim == 2: # If it's a single (n,n) matrix
                current_ref = current_ref.unsqueeze(0) # Make it (1,n,n) for batch ops
            P_ref_sqrt_tensor_b = self._matrix_sqrt_pytorch(current_ref)

        # batch operations from here
        tangent_vectors_batch = (h_mat + h_mat.transpose(-2, -1)) / 2.0 # symmetrize
        
        exp_mat_batch = self._matrix_exp_pytorch(tangent_vectors_batch)
        
        # result = P_ref_sqrt @ expm(tangent_vector) @ P_ref_sqrt
        # P_ref_sqrt_tensor_b is (1,n,n) or (batch_size,n,n), exp_mat_batch is (batch_size,n,n)
        result_batch = P_ref_sqrt_tensor_b @ exp_mat_batch @ P_ref_sqrt_tensor_b #
        
        result_batch_spd = self._ensure_spd_pytorch(result_batch) # not needed !!!
        
        # final symmetrization needed for floating point errors
        #result_batch_sym = (result_batch + result_batch.transpose(-2, -1)) / 2.0

        return result_batch_spd

    def to_tangent_space(self, x_batch): # x_batch is input SPD batch -> tensor
        """Map SPD matrices to tangent space"""
        if self.reference is None:
            self.set_reference_point(x_batch)
        
        
        current_ref = self.reference
        if current_ref.ndim == 2: # convert single 2D matrix
            current_ref = current_ref.unsqueeze(0) # make it (1,n,n) for batch ops
        P_ref_inv_sqrt_tensor_b = self._matrix_inv_sqrt_pytorch(current_ref)
        
        x_batch_sym = (x_batch + x_batch.transpose(-2, -1)) / 2.0 # ensure input is symmetric
        
        # whiten: C = P_ref^{-1/2} @ X @ P_ref^{-1/2}
        whitened_batch_intermediate = P_ref_inv_sqrt_tensor_b @ x_batch_sym
        whitened_batch = whitened_batch_intermediate @ P_ref_inv_sqrt_tensor_b
        
        whitened_batch_sym = (whitened_batch + whitened_batch.transpose(-2, -1)) / 2.0 # symmetrize
        
        # matrix logarithm: logm(C) = Q_C @ diag(log(L_C)) @ Q_C^T
        L_w, Q_w = torch.linalg.eigh(whitened_batch_sym)
        log_L_w = torch.log(L_w)
        
        log_whitened_batch = Q_w @ torch.diag_embed(log_L_w) @ Q_w.transpose(-2, -1)
        
        return self.vectorize(log_whitened_batch)   

    def vectorize(self, x):
        """Convert symmetric matrices to vectors (extracts the upper triangular part)"""
        idx = torch.triu_indices(self.n_channels, self.n_channels)
        return x[:, idx[0], idx[1]]
    
    def unvectorize(self, v):
        """Convert vectors back to symmetric matrices"""
        batch_size = v.shape[0]
        matrix = torch.zeros(
            batch_size,
            self.n_channels,
            self.n_channels,
            device=v.device,
            dtype=v.dtype
        )
        idx = torch.triu_indices(self.n_channels, self.n_channels)
        matrix[:, idx[0], idx[1]] = v
        matrix[:, idx[1], idx[0]] = v
        return matrix
    
        
    def encode(self, x):
        """Encode input SPD matrices to latent space"""
        h_tangent = self.to_tangent_space(x)
        h_encoded = self.encoder(h_tangent)
        return self.fc_mu(h_encoded), self.fc_logvar(h_encoded), h_tangent

    def decode(self, z):
        """Decode latent vectors back to SPD matrices"""
        h_decoded = self.decoder(z)
        return self.from_tangent_space(h_decoded), h_decoded
    

    def reparameterize(self, mu, logvar, diversity_scale=2.0):
        """Reparameterization with enforced Hamiltonian dynamics"""

        '''
        if self.training:
            # During training - use mu directly for perfect reconstruction
            return mu
        '''
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std) * diversity_scale
        
        # standard VAE sampling
        z = mu + eps * std
        
        return z

    def forward(self, x):
        """Forward pass through the RVAE"""
        # encode input to latent distribution
        mu, logvar, h_encoded_tangent = self.encode(x)
        
        # sample latent vector
        z = self.reparameterize(mu, logvar)

        # decode latent vector
        recon_x, h_decoded_tangent = self.decode(z)
        
        return recon_x, z, mu, logvar, h_encoded_tangent, h_decoded_tangent
    

    def distance_riemann_pytorch(self, A_batch, B_batch, epsilon=1e-7):
        """
        Computes the batch-wise affine-invariant Riemannian distance 
        d_R(A, B) = || logm(A^{-1/2} B A^{-1/2}) ||_F = sqrt(sum(log(eigvals(A^{-1/2} B A^{-1/2}))^2)) using PyTorch!!

        Args:
            A_batch (torch.Tensor): Batch of SPD matrices, shape (batch_size, n, n).
                                    Typically the reference or target matrices.
            B_batch (torch.Tensor): Batch of SPD matrices, shape (batch_size, n, n).
                                    Typically the matrices to compare against the reference.
            epsilon (float): Small value for numerical stability.

        Returns:
            torch.Tensor: Batch of Riemannian distances, shape (batch_size,).
        """
        # ensure matrices are symmetric (numerical precision cause slight asymmetry)
        A_sym = (A_batch + A_batch.transpose(-2, -1)) / 2.0
        B_sym = (B_batch + B_batch.transpose(-2, -1)) / 2.0

        # compute A^{-1/2}
        # eigen-decomposition of A (L_A: eigenvalues, Q_A: eigenvectors)
        L_A, Q_A = torch.linalg.eigh(A_sym)
        
        #clamp eigenvalues for numerical stability
        L_A_clamped = torch.clamp(L_A, min=epsilon)
        
        # compute L_A^{-1/2}
        L_A_inv_sqrt = L_A_clamped.pow(-0.5)
        
        # reconstruct A^{-1/2} = Q_A @ diag(L_A^{-1/2}) @ Q_A^T
        A_inv_sqrt = Q_A @ torch.diag_embed(L_A_inv_sqrt) @ Q_A.transpose(-2, -1)



        # compute C = A^{-1/2} @ B @ A^{-1/2}
        C_intermediate = A_inv_sqrt @ B_sym 
        C = C_intermediate @ A_inv_sqrt
        
        # Ensure C symmetric before eigh
        C_sym = (C + C.transpose(-2, -1)) / 2.0

        # compute logarithms of eigenvalues of C_sym
        L_C, _ = torch.linalg.eigh(C_sym) # eigenvalues of C
        
        # clamp eigenvalues for numerical stability (before log)
        L_C_clamped = torch.clamp(L_C, min=epsilon)
        
        # logarithms of eigenvalues
        log_L_C = torch.log(L_C_clamped)



        # compute the final distance
        # squared logarithms of eigenvalues
        log_L_C_sq = log_L_C.pow(2)
        
        # sum of squared logarithms for each matrix in the batch
        sum_log_L_C_sq = torch.sum(log_L_C_sq, dim=-1)
        
        # square root of the sum. clamp to prevent sqrt of tiny negative numbers from precision errors!!
        distances = torch.sqrt(torch.clamp(sum_log_L_C_sq, min=0.0))

        return distances
        
    def loss_function(self, recon_x, x, mu, logvar, epoch, h_encoded_tangent, h_decoded_tangent, beta, gamma):
        """Loss combining Riemannian distance reconstruction, KL divergence, tangent loss and diversity loss"""
        batch_size = x.size(0)
             
        recon_loss = torch.tensor(0.0, device=x.device)
        diversity_loss = torch.tensor(0.0, device=x.device)
        kl_loss = torch.tensor(0.0, device=x.device)
        l2_reg = torch.tensor(0.0, device=x.device)
        
        # between upper triangular tangent vectors
        error_squared = torch.sum((h_decoded_tangent - h_encoded_tangent)**2, dim=1)
        target_squared = torch.sum(h_encoded_tangent**2, dim=1)
        tangent_loss = error_squared / (target_squared + self.epsilon)
        tangent_loss = tangent_loss.mean()
        
        
        try:
            batch_distances_torch = self.distance_riemann_pytorch(x, recon_x, self.epsilon)
            
            if torch.isnan(batch_distances_torch).any():
                print("Warning: NaN found in PyTorch Riemannian distances!")
                riem_loss = torch.tensor(0.0, device=x.device)
            else:
                riem_loss = batch_distances_torch.mean()
        except Exception as e_riem:
            print(f"ERROR calculating PyTorch Riemannian loss: {e_riem}")
            print(f"Shapes: x={x.shape}, recon_x={recon_x.shape}") # for debugging
            riem_loss = torch.tensor(0.0, device=x.device)
        

        recon_loss = riem_loss + tangent_loss
        
        try:
            raw_kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
            kl_loss_per_sample = torch.mean(raw_kl)
            kl_loss = kl_loss_per_sample
            if torch.isnan(kl_loss):
                print("Warning: NaN found in raw KL loss!")
                kl_loss = torch.tensor(0.0, device=x.device)
        except Exception as e_kl:
            print(f"ERROR calculating KL loss: {e_kl}")
            kl_loss = torch.tensor(0.0, device=x.device)
        
        if batch_size > self.spd_dim:
            if h_decoded_tangent.shape[1] > 0 : # ensure tangent vector dimension is positive
                try:
                    # h_decoded_tangent shape (batch_size, self.spd_dim)
                    # torch.cov expects variables as rows, so transpose!!
                    cov_h_decoded = torch.cov(h_decoded_tangent.T)
                    
                    # add a small epsilon_eye for numerical stability before logdet
                    epsilon_div = 1e-6
                    eps_eye_tangent = torch.eye(cov_h_decoded.shape[0], device=cov_h_decoded.device) * epsilon_div
                    
                    # maximize the determinant (volume), so minimize its NEGATIVE log
                    log_det_cov = torch.logdet(cov_h_decoded + eps_eye_tangent)
                    
                    if torch.isnan(log_det_cov) or torch.isinf(log_det_cov):
                        print(f"Warning: NaN/Inf in tangent diversity loss (logdet). Setting to 0 for this batch.")
                        # print(f"Cov eigenvalues: {torch.linalg.eigvalsh(cov_h_decoded + eps_eye_tangent)}") # For debugging
                        diversity_loss = torch.tensor(0.0, device=x.device)
                    else:
                        diversity_loss = -log_det_cov # minimize negative log determinant
                except Exception as e_div:
                    print(f"ERROR calculating tangent diversity loss: {e_div}. Setting to 0 for this batch.")
                    diversity_loss = torch.tensor(0.0, device=x.device)
            else:
                # print("Skipping tangent diversity loss: spd_dim is 0 or less.") # Should not happen
                diversity_loss = torch.tensor(0.0, device=x.device)
        else:
            # print(f"Skipping tangent diversity loss: batch_size ({batch_size}) not large enough for spd_dim ({h_decoded_tangent.shape[1]}).")
            diversity_loss = torch.tensor(0.0, device=x.device)
        
        total_loss = recon_loss + (beta * kl_loss) + (gamma * diversity_loss)


        return total_loss, recon_loss, kl_loss, gamma * diversity_loss
    
    

    def train_model(self, train_loader, epochs, device, beta_start, beta_end, gamma, early_stopping_patience, seed=11):
        """Train the RVAE model"""
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.train()
        
        history = {
            'loss': [],
            'recon_loss': [],
            'kl_loss': [],
            'learning_rate': [],
            'epoch': []
        }
        
        # optimizer
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=1e-6)
        
        # learning rate scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )
        
        # compute reference point using all training data
        ref_data = []
        for data, _ in train_loader:
            ref_data.append(data)
        
        # set reference point if available
        if ref_data:
            all_data = torch.cat(ref_data, dim=0).to(device).float()
            self.set_reference_point(all_data)
        
        # early stopping setup
        best_loss = float('inf')
        best_state_dict = None
        patience_counter = 0
        
        # training loop
        for epoch in range(epochs):
            # reset epoch metrics
            total_loss = 0
            recon_loss_total = 0
            kl_loss_total = 0
            n_batches = 0
            
            # process each batch
            for batch_idx, (data, _) in enumerate(train_loader):
                # move data to device
                data = data.to(device).float()
                
                # forward pass
                optimizer.zero_grad()
                recon_batch, z, mu, logvar, h_encoded_tangent, h_decoded_tangent  = self(data)
                
                # calculate beta for this epoch -> linear
                beta = beta_start + (beta_end - beta_start) * min(1.0, epoch/300)

                # compute loss
                loss, recon_loss, kl_loss, diversity_loss = self.loss_function(recon_batch, data, mu, logvar, epoch, h_encoded_tangent, h_decoded_tangent, beta=beta, gamma=gamma)
                
                # backward pass and optimization
                if not torch.isnan(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                    optimizer.step()
                    
                    # Track metrics
                    total_loss += loss.item()
                    recon_loss_total += recon_loss
                    kl_loss_total += kl_loss
                    
                    n_batches += 1
            
            # calculate epoch metrics
            if n_batches > 0:
                avg_loss = total_loss / n_batches
                avg_recon_loss = recon_loss_total / n_batches
                avg_kl_loss = kl_loss_total / n_batches
                current_lr = optimizer.param_groups[0]['lr']
                
                # store in history
                history['loss'].append(float(avg_loss))
                history['recon_loss'].append(float(avg_recon_loss))
                history['kl_loss'].append(float(avg_kl_loss))
                history['learning_rate'].append(current_lr)
                history['epoch'].append(epoch)
                
                # update learning rate
                scheduler.step(avg_loss)
                
                # save best model
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_state_dict = copy.deepcopy(self.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                # early stopping check
                if patience_counter >= early_stopping_patience:
                    print(f'Early stopping at epoch {epoch}')
                    print(f'Loading best model with loss: {best_loss:.4f}')
                    self.load_state_dict(best_state_dict)
                    break
                
                # print progress
                if epoch % 10 == 0:
                    print(f'Epoch {epoch}: Loss = {avg_loss:.4f}, Recon = {avg_recon_loss:.4f}, Beta = {beta:.4f},'
                        f'KL = {avg_kl_loss:.4f}, LR = {current_lr:.6f}, Patience = {patience_counter}, DL = {diversity_loss:.9f}')
        
        # load best model
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
        
        # add best loss to history
        history['best_loss'] = best_loss
        
        return self, history