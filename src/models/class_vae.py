# OLD CODE : doesn't have good numerical stability and not end-to-end differentiable as it breaks the computational graph  

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.base_model import BaseVAE
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import logm, expm
from utils.spd_utils import ensure_spd, safe_distance_riemann
import copy

class ClassVAE(BaseVAE):
    """Class-aware VAE model for SPD matrices"""
    
    def __init__(self, n_channels, latent_dim, n_classes=2, seed=42):
        super().__init__(n_channels, latent_dim, seed)
        self.n_classes = n_classes  # number of classes (e.g., 2 for binary classification)
        self.spd_dim = (n_channels * (n_channels + 1)) // 2  # dimension of vectorized SPD matrices (upper triangular)
        self.epsilon = 1e-6  # small constant for numerical stability
        
        # store reference points for each class and a global reference just incase
        self.class_references = [None] * n_classes  # list of class-specific reference points
        self.global_reference = None
        
        # Encoder network: SPD_dim -> 128 -> 64
        self.encoder = nn.Sequential(
            nn.Linear(self.spd_dim, 128),
            nn.LeakyReLU(0.2),  # leaky ReLU activation with negative slope 0.2
            nn.BatchNorm1d(128),  # batch normalization to stabilize training
            nn.Dropout(0.2),  # dropout for regularization (20% probability)
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(64)  # final batch normalization
        )
        
        # Two parallel layers for mean and log-variance of the latent space
        self.fc_mu = nn.Linear(64, latent_dim)  # maps to latent mean
        self.fc_logvar = nn.Linear(64, latent_dim)  # mps to latent log-variance
        
        # Decoder network: latent_dim -> 64 -> 128 -> SPD_dim
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(0.2), 
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.Linear(128, self.spd_dim)
        )
        
        # Classifier network: latent_dim -> 32 -> n_classes
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 32),  # dense layer with 32 neurons
            nn.LeakyReLU(0.2),  
            nn.Dropout(0.3),  # dropout for regularization (30% probability)
            nn.Linear(32, n_classes)  # output layer with one neuron per class
        )
        
        # Initialize all network weights
        self.init_weights()
    
    def set_class_reference_points(self, X, y):
        """Compute class-specific reference points as Riemannian means"""
        # for each class, compute the Riemannian mean as reference point
        for class_idx in range(self.n_classes):
            # get samples belonging to this class
            class_samples = X[y == class_idx]
            if len(class_samples) > 0:
                # compute Riemannian mean of samples
                class_mean = mean_riemann(class_samples.cpu().numpy())
                # ensure it's SPD !!!
                class_mean = ensure_spd(class_mean, self.epsilon)
                # then store as tensor
                self.class_references[class_idx] = torch.tensor(
                    class_mean, device=X.device, dtype=torch.float32
                )
                print(f"Reference point for class {class_idx} set")
        
        # compute global reference point as Riemannian mean of all samples
        global_mean = mean_riemann(X.cpu().numpy())
        global_mean = ensure_spd(global_mean, self.epsilon)
        self.global_reference = torch.tensor(global_mean, device=X.device, dtype=torch.float32)
        print("Global reference point set")
    
    def get_reference_point(self, class_idx=None):
        """Get appropriate reference point based on class index"""
        # if class index provided and reference exists, return class-specific reference
        if class_idx is not None and self.class_references[class_idx] is not None:
            return self.class_references[class_idx]
        # otherwise return global reference
        return self.global_reference
    
    def to_tangent_space(self, x, class_idx=None):
        """Map SPD matrices to tangent space using logarithmic map"""
        # get appropriate reference point
        reference = self.get_reference_point(class_idx)
        # If no reference point exists, compute one now
        if reference is None:
            reference = mean_riemann(x.cpu().numpy())
            reference = ensure_spd(reference, self.epsilon)
            reference = torch.tensor(reference, device=x.device, dtype=torch.float32)
            self.global_reference = reference
            print("reference point set on the fly!")
        
        batch_size = x.shape[0]  # get batch size
        tangent_vectors = []  # for storing tangent vectors
        
        # convert to numpy for Riemannian operations
        x_np = x.cpu().numpy().astype(np.float64) 
        ref_np = reference.cpu().numpy().astype(np.float64)
        
        # process each sample in batch for faster computation
        for i in range(batch_size):
            x_i = ensure_spd(x_np[i], self.epsilon)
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
        
        return self.vectorize(tangent_vectors) # vectorize upper triangular part
    
    def from_tangent_space(self, v, class_idx=None):
        """Map vectors back to SPD manifold using exponential map"""
        # get appropriate reference point
        reference = self.get_reference_point(class_idx)
        # if no reference exists, raise error (it should exist)
        if reference is None:
            raise ValueError("Reference point not set")
        
        # convert vectors to matrices
        v_mat = self.unvectorize(v)
        batch_size = v_mat.shape[0]  # get batch size
        spd_matrices = []  # will store SPD matrices
        
        # convert to numpy for Riemannian operations
        v_np = v_mat.cpu().detach().numpy().astype(np.float64)
        ref_np = reference.cpu().numpy().astype(np.float64)
        
        # process each sample in batch
        for i in range(batch_size):
            # compute exponential map
            spd = np.matmul(
                ref_np,
                expm(v_np[i] + self.epsilon * np.eye(self.n_channels))
            )
            spd = ensure_spd(spd, self.epsilon)
            spd_matrices.append(spd)
        
        # convert back to torch tensors
        return torch.tensor(
            np.stack(spd_matrices),
            device=v.device,
            dtype=torch.float32
        )
    
    def vectorize(self, x):
        """Convert symmetric matrices to vectors (upper triangular part)"""
        # get indices for upper triangular part
        idx = torch.triu_indices(self.n_channels, self.n_channels) 
        # return only upper triangular elements
        return x[:, idx[0], idx[1]]
    
    def unvectorize(self, v):
        """Convert vectors back to symmetric matrices"""
        batch_size = v.shape[0]  # get batch size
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
        # fill upper triangular part
        matrix[:, idx[0], idx[1]] = v
        # fill lower triangular part (transpose) to ensure symmetry
        matrix[:, idx[1], idx[0]] = v
        return matrix
    
    def encode(self, x, class_idx=None):
        """Encode input SPD matrices to latent space"""
        # map to tangent space
        h = self.to_tangent_space(x, class_idx)
        # pass through encoder
        h = self.encoder(h)
        # return mean and log-variance
        return self.fc_mu(h), self.fc_logvar(h)
    
    def decode(self, z, class_idx=None):
        """Decode latent vectors back to SPD matrices"""
        '''
        # DEBUG : log which reference is being used for debugging
        if class_idx is not None:
            print(f"Decoding with class {class_idx} reference")
        else:
            print("Decoding with global reference")
        '''
        # pass through decoder
        h = self.decoder(z)
        # map back to SPD manifold
        return self.from_tangent_space(h, class_idx)
    
    def reparameterize(self, mu, logvar):
        """Standard reparameterization trick for sampling from distribution"""
        std = torch.exp(logvar)  
        eps = torch.randn_like(std)  
        return mu + eps * std  

    
    def forward(self, x, class_labels=None):
        """Forward pass through the network"""
        # if no class labels provided, use global reference
        if class_labels is None:
            h = self.to_tangent_space(x, None)  # Use global reference
            print("using global reference") # DEBUG statemnt
            h_encoded = self.encoder(h)
            mu = self.fc_mu(h_encoded)  # get mean
            logvar = self.fc_logvar(h_encoded)  # get log-variance
            z = self.reparameterize(mu, logvar)  # sample from distribution
            decoded = self.decoder(z) 
            recon_x = self.from_tangent_space(decoded, None)  # map back to SPD
        else:
            # if class labels provided, process using class-specific references
            batch_size = x.shape[0]
            tangent_vecs = []
            
            # map each sample to tangent space using its class reference
            for i in range(batch_size):
                class_idx = class_labels[i].item()  # get class index
                x_i = x[i:i+1]  # get sample (keeping batch dimension)
                tang_i = self.to_tangent_space(x_i, class_idx)  # map to tangent space
                tangent_vecs.append(tang_i)  # store tangent vector
            
            # combine tangent vectors
            tangent_batch = torch.cat(tangent_vecs, dim=0)
            
            # process through encoder as a batch
            h_encoded = self.encoder(tangent_batch)
            mu = self.fc_mu(h_encoded)  # get mean
            logvar = self.fc_logvar(h_encoded)  # get log-variance
            z = self.reparameterize(mu, logvar)
            
            # decode and map back to SPD using class-specific references
            decoded = self.decoder(z)
            recon_parts = []
            
            # Map each decoded vector back to SPD using its class reference
            for i in range(batch_size):
                class_idx = class_labels[i].item()  # get class index
                recon_i = self.from_tangent_space(decoded[i:i+1], class_idx)  # map to SPD
                recon_parts.append(recon_i)  # store reconstructed SPD
            
            # combine reconstructions
            recon_x = torch.cat(recon_parts, dim=0)
        
        # classification always uses latent representation z
        pred = self.classifier(z)  # Predict class
        
        # Return reconstruction, mean, log-variance, prediction, and latent representation
        return recon_x, mu, logvar, pred, z
    
    def loss_function(self, recon_x, x, mu, logvar, pred, y, beta=0.0001, gamma=1):
        """Compute VAE loss with reconstruction, KL divergence, and classification"""
        batch_size = x.size(0)  # get batch size
        
        # reconstruction loss using Riemannian distance
        riem_dist = []

        # convert to numpy for Riemannian operations
        recon_np = recon_x.detach().cpu().numpy().astype(np.float64)
        x_np = x.detach().cpu().numpy().astype(np.float64)
        
        # compute Riemannian distance for each sample
        for i in range(batch_size):
            dist = safe_distance_riemann(recon_np[i], x_np[i], self.epsilon)
            riem_dist.append(dist)
        
        # convert to tensor and compute mean
        riem_dist = torch.tensor(riem_dist, device=x.device, dtype=torch.float32)
        recon_loss = riem_dist.mean()
        
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        
        # classification loss (cross entropy)
        class_loss = F.cross_entropy(pred, y)
        
        # L2 regularization
        l2_reg = 0.0
        for param in self.parameters():
            l2_reg += torch.norm(param)
        
        # total loss - weighted sum of components
        total_loss = recon_loss + beta * kl_loss + gamma * class_loss + 1e-6 * l2_reg

        # Rrturn total loss and individual components
        return total_loss, recon_loss, kl_loss, class_loss


    def train_model(self, train_loader, epochs, device, beta_start=0.0001, beta_end=0.01, gamma=1,early_stopping_patience=100, seed=11):
        """Train the model with class-aware approach and return comprehensive training history"""
        self.train()
        
        # initialize history tracking lists
        history = {
            'loss': [],
            'recon_loss': [],
            'kl_loss': [],
            'class_loss': [],
            'accuracy': [],
            'learning_rate': [],
            'epoch': []
        }
        
        # optimizer for updating model parameters
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-4, weight_decay=1e-5)
        # learning rate scheduler to reduce learning rate when progress stalls
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )
        
        # compute reference points using training data
        ref_data = []
        ref_labels = []
        for data, labels in train_loader:
            ref_data.append(data)
            ref_labels.append(labels)
            #if len(ref_data) >= 10:  # Use first 10 batches for reference computation
            #    break
        
        # set class reference points if data is available
        if ref_data:
            all_data = torch.cat(ref_data, dim=0).to(device).float()  # combine data
            all_labels = torch.cat(ref_labels, dim=0).to(device).long()  # combine labels
            self.set_class_reference_points(all_data, all_labels)  # set references
        
        # early stopping setup to prevent overfitting
        best_loss = float('inf')
        best_state_dict = None
        patience_counter = 0
        max_patience = early_stopping_patience
        
        # Training loop
        for epoch in range(epochs):
            # initialize tracking variables
            total_loss = 0
            recon_loss_total = 0
            kl_loss_total = 0
            class_loss_total = 0
            correct = 0  # for classification accuracy
            total = 0  # total number of samples
            n_batches = 0  # Number of batches processed
            
            # process each batch
            for batch_idx, (data, labels) in enumerate(train_loader):
                # move data to device
                data = data.to(device).float()
                labels = labels.to(device).long()
                
                # forward pass
                optimizer.zero_grad()  # reset gradients
                recon_batch, mu, logvar, pred, z = self(data, labels)  # forward pass
            
                # compute dynamic beta value for this epoch
                beta = beta_start + (beta_end - beta_start) * min(1.0, epoch/50) # linear annealing from beta_start to beta_end
                
                # compute loss
                loss, recon_loss, kl_loss, class_loss = self.loss_function(
                    recon_batch, data, mu, logvar, pred, labels,
                    beta=beta,
                    gamma=gamma  # use the parameter
                )
                
                # backward pass and optimization
                if not torch.isnan(loss):  # check for numerical issues
                    loss.backward()  # compute gradients
                    #torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)  # prevent exploding gradients?
                    optimizer.step()  # update parameters
                    
                    # track metrics
                    total_loss += loss.item()
                    recon_loss_total += recon_loss.item() 
                    kl_loss_total += kl_loss.item()
                    class_loss_total += class_loss.item()
                    
                    # track classification accuracy
                    _, predicted = torch.max(pred.data, 1)  # get predicted class
                    total += labels.size(0)  # count total samples
                    correct += (predicted == labels).sum().item()  # count correct predictions
                    
                    n_batches += 1
            
            # end of epoch processing
            if n_batches > 0:
                # calculate average metrics
                avg_loss = total_loss / n_batches
                avg_recon_loss = recon_loss_total / n_batches
                avg_kl_loss = kl_loss_total / n_batches
                avg_class_loss = class_loss_total / n_batches
                avg_acc = 100 * correct / total  # Accuracy as percentage
                current_lr = optimizer.param_groups[0]['lr']  # Current learning rate
                
                # Store metrics in history
                history['loss'].append(avg_loss)
                history['recon_loss'].append(avg_recon_loss)
                history['kl_loss'].append(avg_kl_loss)
                history['class_loss'].append(avg_class_loss)
                history['accuracy'].append(avg_acc)
                history['learning_rate'].append(current_lr)
                history['epoch'].append(epoch)
                
                # update learning rate based on validation performance
                scheduler.step(avg_loss)
                
                # save best model
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_state_dict = copy.deepcopy(self.state_dict())
                    patience_counter = 0  
                else:
                    patience_counter += 1

                # early stopping check
                if patience_counter >= max_patience:
                    print(f'Early stopping at epoch {epoch}')
                    print(f'Loading best model with loss: {best_loss:.4f}')
                    self.load_state_dict(best_state_dict)
                    break
                
                # print progress every 10 epochs
                if epoch % 10 == 0:
                    print(f'Epoch {epoch}: Loss = {avg_loss:.4f}, Recon = {avg_recon_loss:.4f}, '
                        f'KL = {avg_kl_loss:.4f}, Class = {avg_class_loss:.4f}, Acc = {avg_acc:.2f}%, '
                        f'LR = {current_lr:.6f}, Patience = {patience_counter}')
        
        # load best model before returning
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
        
        # add best loss to history
        history['best_loss'] = best_loss
        
        # return trained model and training history
        return self, history
