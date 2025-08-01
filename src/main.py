import os
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
import pickle
import argparse
import torch
import numpy as np
from copy import deepcopy
from pyriemann.estimation import Covariances
from torch.utils.data import DataLoader, TensorDataset
from config.config import load_config, save_config
from visualization.visualizer import EvaluationVisualizer 
from evaluation.evaluator import WithinSubjectEvaluator, LeaveOneSubjectOutEvaluator
from data.data_utils import load_mi_dataset, MicrovoltsScaler, EMSTransformer, preprocessing_pipeline
from pyriemann.estimation import Covariances
from visualization.visualizer import EegVisualizer
from utils.utils import (
    set_seed, get_device, get_model_class,
    generate_with_class_specific_models
)

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="MI-BCI Data Augmentation Framework using RVAE")
    parser.add_argument(
        "--config", type=str, default="./config/default_config.yaml",
        help="Path to the configuration file."
    )
    return parser.parse_args()


def run_evaluation_pipeline(config):
    """Run the evaluation pipeline based on the configuration"""
    print(f"\n--- Starting Evaluation: {config.evaluation.eval_type} for Experiment: {config.name} ---")
    print(f"Generator types to be evaluated: {config.generator.generator_types}")
    device = get_device(config.device)
    model_class_constructor = get_model_class(config.model.model_type)
    
    eval_results = None
    eval_viz = EvaluationVisualizer(output_dir=config.paths._visualizations_dir, config=config)
    eval_type = config.evaluation.eval_type.lower()

    if eval_type == 'loso':
        evaluator = LeaveOneSubjectOutEvaluator(
            classifiers=config.evaluation.classifiers,
            seed=config.data.seed,
            config=config
        )
        eval_results = evaluator.evaluate(
            model_class=model_class_constructor,
            experiment_name_prefix=config.name
        )
        if eval_results: 
            results_save_path = os.path.join(config.paths.results_base_dir, f"{config.name}_full_results.pkl")
            
            # save the dictionary to the file
            with open(results_save_path, 'wb') as f:
                pickle.dump(eval_results, f)
            print(f"\nFull evaluation results dictionary saved as a pickle object to: {results_save_path}")


    elif eval_type == 'within_subject':
        print("\n--- Preparing for Within-Subject Train/Test Split ---")

        # check for target subject in config
        if len(config.data.subjects) != 1:
            raise ValueError("ERROR: For 'within_subject' evaluation, please specify only one subject in the config file.")

        if config.alignment.enabled == True:
            raise ValueError("ERROR: For within subject evaluation, disable alignment as only one subject is used!")
        target_subject_id = config.data.subjects
        print(f"Target Subject ID: {target_subject_id}")

        # call the preprocessing pipeline -> since exclude_subject is None, perform a random train/test split on the loaded subject's data
        pipeline_data = preprocessing_pipeline(config, exclude_subject=None, visualize_first_trial=True)
        
        X_train, y_train = pipeline_data['X_train'], pipeline_data['y_train']
        X_test, y_test = pipeline_data['X_test'], pipeline_data['y_test']
        print(f"Data split for subject {target_subject_id}: Train={len(X_train)}, Test={len(X_test)}")

        evaluator = WithinSubjectEvaluator(config=config)

        eval_results = evaluator.evaluate(
            model_class=model_class_constructor,
            X_train=X_train, y_train=y_train, 
            X_test=X_test, y_test=y_test,
            subject_id=target_subject_id
        )
        
        if eval_results:
            eval_viz.visualize_within_subject_performance(results_data=eval_results, experiment_name=config.name, subject_id=target_subject_id)

    else:
        print(f"Evaluation type '{eval_type}' is not recognized or implemented in main.py.")


def create_latent_space_comparison_plot(config):
    """
    Trains a model for a specific class and generates a 3-panel plot showing
    the UMAP of raw, aligned, and synthetic covariance matrices.
    """
    print("\n--- Generating Latent Space Stages Visualization ---")
    device = get_device(config.device)
    target_class_label = 0 
    model_constructor = get_model_class(config.model.model_type)

    # get unaligned and aligned Data
    # to get both -> run the pipeline twice with different alignment settings
    print("Getting original unaligned data...")
    config_no_align = deepcopy(config)
    config_no_align.alignment.enabled = False
    data_unaligned = preprocessing_pipeline(config_no_align)
    X_train_unaligned = data_unaligned['X_train'][data_unaligned['y_train'] == target_class_label]
    subjects_unaligned = data_unaligned['subjects_train'][data_unaligned['y_train'] == target_class_label]

    print("Getting original aligned data...")
    config_align = deepcopy(config)
    config_align.alignment.enabled = True
    data_aligned = preprocessing_pipeline(config_align)
    X_train_aligned = data_aligned['X_train'][data_aligned['y_train'] == target_class_label]
    subjects_aligned = data_aligned['subjects_train'][data_aligned['y_train'] == target_class_label]

    # train a model on the aligned data
    print(f"Training a temporary model for Class {target_class_label} to encode all data...")
    temp_model = model_constructor(n_channels=config.model.n_channels, latent_dim=config.model.latent_dim).to(device)
    temp_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_aligned, dtype=torch.float32), torch.tensor(subjects_aligned, dtype=torch.long)),
        batch_size=config.training.batch_size, shuffle=True
    )
    train_params = { 'train_loader': temp_loader, 'epochs': config.training.epochs, 'device': device,
                 'beta_start': config.training.beta_start, 'beta_end': config.training.beta_end, 
                 'gamma': config.training.gamma, 'early_stopping_patience': config.training.early_stopping_patience, 
                 'seed': config.model.seed }

    temp_model.train_model(**train_params)
    
    # generate synthetic data from the prior
    print("Generating synthetic data from the prior...")
    synthetic_data, _ = generate_with_class_specific_models(
        {target_class_label: temp_model}, device, 'prior', config.generator.n_samples_per_class, config
    )
    subjects_synthetic = np.array(['Synthetic'] * len(synthetic_data))

    # call the visualizer
    data_dict = {
        'original_unaligned_cov': {'X': X_train_unaligned, 'subjects': subjects_unaligned},
        'original_aligned_cov': {'X': X_train_aligned, 'subjects': subjects_aligned},
        'synthetic_cov': {'X': synthetic_data.cpu().numpy(), 'subjects': subjects_synthetic}
    }
    
    visualizer = EvaluationVisualizer(output_dir=config.paths._visualizations_dir, config=config)
    visualizer.visualize_latent_space_stages(
        model_to_encode_with=temp_model,
        data_dict=data_dict,
        device=device,
        experiment_name=config.name
    )


def main():
    """Main function to run the RVAE MI-BCI framework based on config"""
    args = parse_args()
    config = load_config(args.config)

    set_seed(config.data.seed)
    print(f"Experiment: {config.name}")
    print(f"Evaluation type: {config.evaluation.eval_type}")

    experiment_config_save_path = os.path.join(config.paths._experiment_dir, f"{config.name}_config.yaml")
    try:
        save_config(config, experiment_config_save_path)
        print(f"Configuration for this run saved to: {experiment_config_save_path}")
    except Exception as e:
        print(f"Error saving configuration: {e}")

    #create_latent_space_comparison_plot(config)
    
    run_evaluation_pipeline(config)

    print(f"\nExperiment {config.name} finished. Results are in {config.paths._results_dir}")

if __name__ == "__main__":
    main()