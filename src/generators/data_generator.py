import torch
import numpy as np
from pyriemann.utils.mean import mean_riemann
from abc import ABC, abstractmethod
import gc
import sys
from sklearn.neighbors import NearestNeighbors
from utils.spd_utils import verify_spd_properties


class BaseGenerator(ABC):
    """Base class for all synthetic data generators"""

    def __init__(self, model, device, config, seed=11):
        self.model = model
        self.device = device
        self.seed = seed
        self.config = config
        torch.manual_seed(seed)
        np.random.seed(seed)

    @abstractmethod
    def generate(self, n_samples_to_generate: int, diversity_scale=1.0):
        pass

    def _decode_latent_vectors(self, z_vectors: torch.Tensor) -> torch.Tensor:
        """Helper function to decode latent vectors"""
        decoded_output = self.model.decode(z_vectors)
        samples = decoded_output[0]

        return samples


class PriorGenerator(BaseGenerator):
    """
    Generates novel synthetic data by sampling directly from the 
    VAE's latent prior distribution N(0, I).
    """

    def generate(self, n_samples_per_class: int, diversity_scale: float):
        """Generate a specified number of novel synthetic samples per class from the prior"""
        
        print(f"\n\nPriorGenerator: Generating {n_samples_per_class} novel samples per class...")
        
        self.model.eval()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        all_samples = []
        all_labels = []

        with torch.no_grad():
            z_prior = torch.randn(n_samples_per_class, self.model.latent_dim, device=self.device)
            z_scaled_prior = z_prior * diversity_scale
            
            samples = self._decode_latent_vectors(z_scaled_prior)
            
        if samples is not None:
            ''' DEBUG FOR SYM. CONSTRAINT DUE TO FLOATING POINT ERRORS
            a_single_matrix = samples[0]

            # check for symmetry numerically
            is_symmetric_strict = torch.all(a_single_matrix == a_single_matrix.T)
            is_symmetric_close = torch.allclose(a_single_matrix, a_single_matrix.T, atol=1e-6)

            print("--- Matrix Symmetry Inspection ---")
            print(f"Is matrix strictly symmetric? {is_symmetric_strict}")
            print(f"Is matrix numerically symmetric (allclose)? {is_symmetric_close}")

            # print the difference to see the tiny errors
            difference = a_single_matrix - a_single_matrix.T
            print("\nDifference (Matrix - Matrix.T):")
            print(difference)
            print(f"\nMaximum absolute difference: {torch.max(torch.abs(difference))}")
            print("---------------------------------")

            # stop the program
            sys.exit("Debug complete!!")
            '''
            verify_spd_properties(samples.cpu().numpy(), verbose=True)

        return samples

class PosteriorGenerator(BaseGenerator):
    """
    Generates synthetic data by encoding real samples, applying reparameterization
    to introduce noise in the latent space, and then decoding. This creates variations
    of the input real samples.
    """

    def generate(self, n_synthetic_per_real_sample: int, 
                    X_real_input_data: np.ndarray, 
                    y_real_input_data: np.ndarray,
                    diversity_scale: float = 1.0):        
        """
        Generate synthetic variations for each provided real sample.

        Args:
            n_synthetic_per_real_sample: How many synthetic versions to create for each real input sample.
            X_real_input_data:
            diversity_scale: Scaling factor for the noise in reparameterization.
        """
        self.model.eval()

        if X_real_input_data is None:
            raise ValueError("X_real_input_data is required for PosteriorGenerator.")

        print(f"\n\nPosteriorGenerator: Generating {n_synthetic_per_real_sample} synthetic samples per real sample (diversity: {diversity_scale})...")
        
        X_real_tensor = torch.tensor(X_real_input_data, dtype=torch.float32, device=self.device)
        
        class_specific_synthetic_samples = []
        with torch.no_grad():
            for i, real_sample in enumerate(X_real_tensor):
                real_sample_batch = real_sample.unsqueeze(0)
                
                encode_output = self.model.encode(real_sample_batch)
                mu, logvar = encode_output[0], encode_output[1]

                for j in range(n_synthetic_per_real_sample):
                    synthetic_sample_seed = self.seed * 1000 + i * 100 + j 
                    torch.manual_seed(synthetic_sample_seed)
                    np.random.seed(synthetic_sample_seed)

                    z = self.model.reparameterize(mu, logvar, diversity_scale=diversity_scale)
                    
                    synthetic_sample = self._decode_latent_vectors(z)
                    class_specific_synthetic_samples.append(synthetic_sample)

        if not class_specific_synthetic_samples:
            raise ValueError("ERROR creating synthetic samples.")

        synthetic_data = torch.cat(class_specific_synthetic_samples, dim=0)
        
        if synthetic_data is not None:
            verify_spd_properties(synthetic_data.cpu().numpy(), verbose=True)
        return synthetic_data


class LatentSpaceInterpolator(BaseGenerator):
    """
    Generates synthetic data by finding the nearest neighbor of a sample
    in the latent space and linearly interpolating between them.
    """

    def generate(self, n_samples_to_generate: int,
                 X_real_input_data: np.ndarray,
                 y_real_input_data: np.ndarray, # y_real is not used but kept for a consistent interface
                 diversity_scale: float = 1.0):
        """
        Generate synthetic samples by interpolating between nearest neighbors in the latent space.

        Args:
            n_samples_to_generate: The total number of synthetic samples to create.
            X_real_input_data: The real data samples of a single class to use as anchors.
            y_real_input_data: The labels for the real data.
            diversity_scale: Not used in this generator, kept for interface consistency.
        """
        pass