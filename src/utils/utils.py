import torch
import numpy as np
import random
import os
from typing import Dict, List, Optional, Any


from config.config import load_config, save_config
from models.rvae import RVAE
from models.basic_vae import BasicVAE
from generators.data_generator import PriorGenerator, PosteriorGenerator, LatentSpaceInterpolator
from utils.spd_utils import verify_spd_properties

def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device(device_name):
    """Get device (CPU or GPU)"""
    if device_name.lower() == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def get_model_class(model_type):
    """Get RVAE model class by name"""
    normalized_model_type = model_type.lower().replace('_', '').replace('-', '')

    if normalized_model_type == 'rvae':
        return RVAE
    elif normalized_model_type == 'basicvae':
        return BasicVAE
    else:
        raise ValueError(f"Unsupported model type: {model_type}. This setup is only for RVAE.")

def generate_with_class_specific_models(models_dict: dict, device: torch.device, generator_type: str,
                                        n_samples_to_generate: int, config, seed: int = 11, 
                                        X_train_real: Optional[np.ndarray] = None,
                                        y_train_real: Optional[np.ndarray] = None
                                        ):
    """
    Generate synthetic data using class-specific RVAE models. 
    X_train_real and y_train_real are only used for 'posterior' generator_type.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    all_synthetic_samples = []
    all_synthetic_labels = []

    for class_idx, model_instance in models_dict.items():
        print(f"Generating for Class {class_idx} (Model: {model_instance.__class__.__name__})")
        
        generator = None
        current_samples_for_class = None
        diversity_scale_from_config = config.generator.diversity_scale

        if generator_type.lower() == 'prior':
            generator = PriorGenerator(model_instance, device, config=config.model, seed=seed + int(class_idx))
            current_samples_for_class = generator.generate(
                n_samples_to_generate, 
                diversity_scale=diversity_scale_from_config
            )
        elif generator_type.lower() == 'posterior':
            if X_train_real is None or y_train_real is None:
                print(f"Error: X_train_real and y_train_real are required for posterior generator (Class {class_idx})")
                raise
            
            # filter X_train_real and y_train_real for the current class_idx
            class_mask = (y_train_real == class_idx)
            X_class_specific_real = X_train_real[class_mask]
            y_class_specific_real = y_train_real[class_mask]

            if len(X_class_specific_real) == 0:
                print(f"No real samples provided for class {class_idx} for posterior generation.")
                raise
                
            generator = PosteriorGenerator(model_instance, device, config=config.model, seed=seed + int(class_idx))
            current_samples_for_class = generator.generate(
                n_samples_to_generate, 
                X_class_specific_real, 
                y_class_specific_real, # passing y for completeness, though generator uses X only
                diversity_scale=diversity_scale_from_config
            )
        elif generator_type.lower() == 'interpolation':
            if X_train_real is None or y_train_real is None:
                raise ValueError("X_train_real and y_train_real are required for interpolation generator.")

            class_mask = (y_train_real == class_idx)
            X_class_specific_real = X_train_real[class_mask]
            y_class_specific_real = y_train_real[class_mask]

            if len(X_class_specific_real) < 2:
                print(f"Skipping interpolation for class {class_idx}: not enough real samples.")
                continue

            # use n_samples_per_class from the config for this generator
            n_to_generate = config.generator.n_samples_per_class
            
            generator = LatentSpaceInterpolator(model_instance, device, config=config.model, seed=seed + int(class_idx))
            current_samples_for_class = generator.generate(
                n_to_generate,
                X_class_specific_real,
                y_class_specific_real
            )
        else:
            print(f"ERROR: Unknown generator type '{generator_type}' for class {class_idx}.")
            raise
        
        if current_samples_for_class is not None and len(current_samples_for_class) > 0:
            samples_np = current_samples_for_class.cpu().numpy()
            verify_spd_properties(samples_np, verbose=False)

            generated_labels_for_class = torch.full((len(current_samples_for_class),), int(class_idx), device=device, dtype=torch.long)
            all_synthetic_samples.append(current_samples_for_class)
            all_synthetic_labels.append(generated_labels_for_class)
        else:
            print(f"ERROR: No samples generated for Class {class_idx}.")
            raise

    if all_synthetic_samples:
        final_synthetic_data = torch.cat(all_synthetic_samples, dim=0)
        final_synthetic_labels = torch.cat(all_synthetic_labels, dim=0)
        
        shuffle_indices = torch.randperm(len(final_synthetic_data), device=device)
        final_synthetic_data = final_synthetic_data[shuffle_indices]
        final_synthetic_labels = final_synthetic_labels[shuffle_indices]
        
        print(f"Total synthetic samples generated across all classes: {len(final_synthetic_data)}")
        return final_synthetic_data, final_synthetic_labels
    else:
        print("No synthetic samples generated in total.")
        raise