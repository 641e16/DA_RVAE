from datetime import datetime
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import json
import time
import os
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report
from torch.utils.data import TensorDataset, DataLoader
from pyriemann.classification import MDM, KNearestNeighbor as Riemann_KNN, SVC as Riemann_SVC

from pyriemann.utils.distance import distance_riemann
from data.data_utils import preprocessing_pipeline, load_mi_dataset
from utils.spd_utils import verify_spd_properties, filter_spd_matrices
from utils.utils import generate_with_class_specific_models, get_device
from visualization.visualizer import EvaluationVisualizer, ModelVisualizer

class BaseEvaluator(ABC):
    """Base class for evaluators"""

    def __init__(self, classifiers=None, seed=11, config=None, aligner=None):
        self.classifiers = classifiers if classifiers is not None else ["mdm", "knn", "svc"]
        self.seed = seed
        self.config = config
        self.output_dir = config.paths._results_dir

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    @abstractmethod
    def evaluate(self, *args, **kwargs):
        """Run the evaluation"""
        pass

    def _perform_statistical_test(self, scores1, scores2):
        """Performs a Wilcoxon signed-rank test if there are enough samples."""
        if len(scores1) < 10 or len(scores2) < 10: # wilcoxon is less reliable on small samples
            return "n/a"
        try:
            stat, p_value = wilcoxon(scores1, scores2)
            return f"{p_value:.4f}"
        except ValueError:
            return "n/a"

    def set_classifier(self, classifier_name):
        """Create a classifier by name with parameters from config if available"""
        if classifier_name.lower() == "mdm":
            return MDM(metric='riemann')
        elif classifier_name.lower() == "knn":
            return Riemann_KNN(metric='riemann', n_neighbors=5)
        elif classifier_name.lower() == "svc":
            return Riemann_SVC(metric='riemann', C=1.0)
        else:
            raise ValueError(f"Unknown classifier: {classifier_name}")

    def _train_class_specific_models(self, X_train: np.ndarray, y_train: np.ndarray, subjects_train: np.ndarray, model_class: type, device: torch.device, fold_identifier: str) -> Dict[int, torch.nn.Module]:
        """Trains class-specific models for a given fold"""
        print(f"\n  Training class-specific models for {fold_identifier}...")
        models_dict = {}

        is_rvae = model_class.__name__ == 'RVAE'

        for class_idx in np.unique(y_train):
            class_mask = (y_train == class_idx)
            X_class, y_class = X_train[class_mask], y_train[class_mask]

            if len(X_class) < 2:
                raise  ValueError(f"Error: class {class_idx} for fold {fold_id}, has not enough samples.")
                

            model_inst = model_class(
                n_channels=self.config.model.n_channels,
                latent_dim=self.config.model.latent_dim,
                seed=self.config.model.seed
            ).to(device)
            
            loader = DataLoader(
                        torch.utils.data.TensorDataset(
                            torch.tensor(X_class, dtype=torch.float32),
                            torch.tensor(y_class, dtype=torch.long)
                        ),
                        batch_size=self.config.training.batch_size, shuffle=True, drop_last=True
                    )

            train_params = {
                'train_loader': loader, 'epochs': self.config.training.epochs, 'device': device,
                'beta_start': self.config.training.beta_start, 'beta_end': self.config.training.beta_end,
                'gamma': self.config.training.gamma,
                'early_stopping_patience': self.config.training.early_stopping_patience,
                'seed': self.config.model.seed
            }

            model_inst, history = model_inst.train_model(**train_params)
            models_dict[class_idx] = model_inst
            ''' UNCOMMENT FOR VISUALIZATION PLOTS !!!!!
            if fold_identifier == str(self.config.evaluation.visualize_fold):
                print(f"\n  >> Generating model characterization plots for Fold {fold_identifier}, Class {class_idx}.")

                model_viz = ModelVisualizer(output_dir=self.config.paths._visualizations_dir, config=self.config)
                plot_name_prefix = f"{self.config.name}_{fold_identifier}_class{class_idx}"

                # plot training curves
                model_viz.visualize_training_history(history, name_prefix=plot_name_prefix)

                # plot latent space
                model_viz.visualize_latent_space(model_inst, X_class, y_class, device, name_prefix=plot_name_prefix)

                plot_name_prefix = f"{self.config.name}_{fold_identifier}"
                model_viz.visualize_latent_space_with_subjects(
                    model=model_inst,
                    X_data=X_train,
                    y_class_labels=y_train,
                    subject_ids_array=subjects_train,
                    device=device,
                    name_prefix=plot_name_prefix,
                    filter_class_display=class_idx
                )
            '''
        return models_dict


    def _get_n_samples(self, gen_type: str) -> int:
        """Gets the number of samples to generate from config"""
        if gen_type == 'posterior':
            return self.config.generator.n_synthetic_per_real
        return self.config.generator.n_samples_per_class

    def _evaluate_single_condition(self, X_train, y_train, X_test, y_test, condition) -> Dict[str, float]:
        """Helper functionn to evaluate all classifiers for a single training data condition"""
        accuracies = {}

        # removes non-spd matrices to prevent errors
        X_train_clean, y_train_clean = filter_spd_matrices(X_train, y_train)

        print(f"\n  - classifier performance on {condition} ")
        for clf_name in self.classifiers:
            if len(X_train_clean) == 0 or len(np.unique(y_train_clean)) < 2:
                raise ValueError("ERROR: cannot train classifer!")
            clf = self.set_classifier(clf_name)
            clf.fit(X_train_clean, y_train_clean)
            y_pred = clf.predict(X_test)

            acc = balanced_accuracy_score(y_test, y_pred)
            accuracies[clf_name] = acc
            print(f"    - {clf_name.upper():<4}: {acc:.4f}")
        return accuracies

    def _run_quality_and_integrity_analysis(self, X_train, y_train, synthetic_data, synthetic_labels):
        """Runs a comprehensive analysis of synthetic data quality"""
        print("\n\n--- Running Quality and Integrity Analysis ---")
        results = {}

        # SPD property check
        results['spd_properties'] = dict(zip(['not_symmetric', 'not_positive_definite'], verify_spd_properties(synthetic_data, verbose=False)))

        # statistical variance analysis
        stat_variance = {}
        if len(X_train) > 0 and len(synthetic_data) > 0:
            # global
            orig_var = np.var(X_train.reshape(len(X_train), -1))
            synth_var = np.var(synthetic_data.reshape(len(synthetic_data), -1))
            stat_variance['global'] = {'original': orig_var, 'synthetic': synth_var, 'ratio': synth_var / orig_var if orig_var else 0}
            
            # per-class
            stat_variance['per_class'] = {}
            for c in np.unique(y_train):
                orig_c_data = X_train[y_train == c]
                synth_c_data = synthetic_data[synthetic_labels == c]
                orig_c_var = np.var(orig_c_data.reshape(len(orig_c_data), -1)) if len(orig_c_data) > 0 else 0
                synth_c_var = np.var(synth_c_data.reshape(len(synth_c_data), -1)) if len(synth_c_data) > 0 else 0
                stat_variance['per_class'][str(c)] = {'original': orig_c_var, 'synthetic': synth_c_var, 'ratio': synth_c_var / orig_c_var if orig_c_var else 0}

            # element-wise
            elem_orig_var = np.var(X_train, axis=0)
            elem_synth_var = np.var(synthetic_data, axis=0)
            elem_var_ratio = np.nan_to_num(elem_synth_var / (elem_orig_var + 1e-9))
            stat_variance['element_wise'] = {'mean_ratio': np.mean(elem_var_ratio), 'median_ratio': np.median(elem_var_ratio)}
        results['statistical_variance'] = stat_variance

        # geometric diversity (intra-class riemannian distance)
        def get_intra_dist_stats(X, y):
            distances = []
            for c in np.unique(y):
                class_data_unfiltered = X[y == c]
                data, _ = filter_spd_matrices(class_data_unfiltered, np.zeros(len(class_data_unfiltered)), verbose=False)

                if len(data) < 2: continue # Need at least 2 points to form a pair
                # sample up to 30 points to calculate a representative set of pairwise distances
                idx = np.random.choice(len(data), size=min(len(data), 30), replace=False)
                for i in range(len(idx)):
                    for j in range(i + 1, len(idx)):
                        distances.append(distance_riemann(data[idx[i]], data[idx[j]]))
            return {
                'mean': float(np.mean(distances)) if distances else 0,
                'std': float(np.std(distances)) if distances else 0
            }
        
        results['geometric_diversity'] = {
            'original_intra_distance': get_intra_dist_stats(X_train, y_train),
            'synthetic_intra_distance': get_intra_dist_stats(synthetic_data, synthetic_labels)
        }

        # print results to terminal
        print("\n  --- Analysis Results ---")
        spd_props = results.get('spd_properties', {})
        print(f"  - SPD Properties Check: Non-Symmetric={spd_props.get('not_symmetric', 'N/A')}, Non-Positive-Definite={spd_props.get('not_positive_definite', 'N/A')}")
        
        stat_var = results.get('statistical_variance', {})
        if stat_var:
            global_var = stat_var.get('global', {})
            print(f"  - Global Variance (Original / Synthetic): {global_var.get('original', 0):.4f} / {global_var.get('synthetic', 0):.4f} (Ratio: {global_var.get('ratio', 0):.4f})")
            
            print("  - Per-Class Variance Ratio (Synthetic/Original):")
            for c, v in stat_var.get('per_class', {}).items():
                print(f"    - Class {c}: {v.get('ratio', 0):.4f}")

        geo_div = results.get('geometric_diversity', {})
        if geo_div:
            orig_dist = geo_div.get('original_intra_distance', {})
            synth_dist = geo_div.get('synthetic_intra_distance', {})
            print("  - Geometric Diversity (Mean Intra-Class Distance):")
            print(f"    - Original: {orig_dist.get('mean', 0):.4f}")
            print(f"    - Synthetic: {synth_dist.get('mean', 0):.4f}")
            
        return results

    def _evaluate_with_scrambled_labels(self, X_train, y_train, X_test, y_test, synthetic_data, synthetic_labels):
        """Performs a sanity check by scrambling labels"""
        print("\n\n--- Running Scrambled Label Sanity Check ---")
        results = {}
        results['real_scrambled'] = self._evaluate_single_condition(X_train, np.random.permutation(y_train), X_test, y_test, condition="real scrambled data")
        if len(synthetic_data) > 0:
            results['synthetic_scrambled'] = self._evaluate_single_condition(synthetic_data, np.random.permutation(synthetic_labels), X_test, y_test, condition="synthetic scrambled data")

        # --- print results in the terminal --- 
        print("Scrambled Label Test Results (should be near chance level):")
        
        # print results for real data with scrambled labels
        if 'real_scrambled' in results:
            print("  - Real Data with Scrambled Labels:")
            for clf, acc in results['real_scrambled'].items():
                print(f"    - {clf.upper():<4}: {acc:.4f}")

        # print results for synthetic data with scrambled labels
        if 'synthetic_scrambled' in results:
            print("  - Synthetic Data with Scrambled Labels:")
            for clf, acc in results['synthetic_scrambled'].items():
                print(f"    - {clf.upper():<4}: {acc:.4f}")
        return results

    
    def _compile_summary_text(self, results: dict, experiment_name: str) -> str:
        """Generates a detailed, readable text summary of the evaluation results"""
        info = results['experiment_info']
        is_loso = 'loso' in info.get('type', '')
        
        # --- Header ---
        summary_text = f"Evaluation Summary for {experiment_name}\n"
        summary_text += "=" * 60 + "\n"
        summary_text += f"Experiment Type: {info.get('type', 'N/A')}\n"
        if is_loso:
            summary_text += f"Number of Subjects (Folds): {len(results.get('subject_performance', {}).get('baseline', {}))}\n"
        else:
            summary_text += f"Subject ID: {info.get('subject_id', 'N/A')}\n"

        # --- Main Performance Table ---
        summary_text += "\n--- Average Performance (Balanced Accuracy) ---\n"
        summary_df = self._create_summary_df(results)
        summary_text += summary_df.to_string(index=False, col_space=18)
        
        # --- Data Quality and Integrity Analysis Section ---
        summary_text += f"\n\n--- Data Quality & Integrity Analysis ---\n"

        for gen_type in self.config.generator.generator_types:
            summary_text += f"\nGenerator: {gen_type.upper()}\n"
            analysis_results = results['per_generator_results'][gen_type]['quality_and_integrity_analysis']
            
            if is_loso:
                # Print per-fold details for LOSO
                for fold_id, fold_data in analysis_results.items():
                    ratio = fold_data.get('statistical_variance', {}).get('global', {}).get('ratio', 0)
                    orig_dist = fold_data.get('geometric_diversity', {}).get('original_intra_distance', {}).get('mean', 0)
                    synth_dist = fold_data.get('geometric_diversity', {}).get('synthetic_intra_distance', {}).get('mean', 0)
                    summary_text += f"  - Fold {fold_id}: Var Ratio={ratio:.4f}, Geo. Dist (O/S)={orig_dist:.4f}/{synth_dist:.4f}\n"
                
                # Print average of metrics across all folds
                summary_text += "  " + "-"*30 + "\n"
                all_folds_analysis = list(analysis_results.values())
                avg_global_ratio = np.mean([r['statistical_variance']['global']['ratio'] for r in all_folds_analysis if r])
                avg_orig_dist = np.mean([r['geometric_diversity']['original_intra_distance']['mean'] for r in all_folds_analysis if r])
                avg_synth_dist = np.mean([r['geometric_diversity']['synthetic_intra_distance']['mean'] for r in all_folds_analysis if r])
                summary_text += f"  - AVERAGE: Var Ratio={avg_global_ratio:.4f}, Geo. Dist (O/S)={avg_orig_dist:.4f}/{avg_synth_dist:.4f}\n"
            else:
                # Display the single result for within-subject
                ratio = analysis_results.get('statistical_variance', {}).get('global', {}).get('ratio', 0)
                orig_dist = analysis_results.get('geometric_diversity', {}).get('original_intra_distance', {}).get('mean', 0)
                synth_dist = analysis_results.get('geometric_diversity', {}).get('synthetic_intra_distance', {}).get('mean', 0)
                summary_text += f"  - Global Variance Ratio (Synthetic/Original): {ratio:.4f}\n"
                summary_text += f"  - Intra-Class Distance (Original / Synthetic): {orig_dist:.4f} / {synth_dist:.4f}\n"

        # --- Scrambled Label Test Section ---
        summary_text += f"\n--- Diagnostic: Scrambled Label Test ---\n"
        
        for gen_type in self.config.generator.generator_types:
            summary_text += f"\nGenerator: {gen_type.upper()}\n"
            scrambled_results = results['per_generator_results'][gen_type]['scrambled_label_test']

            if is_loso:
                all_folds_scrambled = list(scrambled_results.values())
                summary_text += "  - Average Scrambled Accuracy:\n"
                for clf in self.classifiers:
                    avg_real_scrambled = np.mean([r['real_scrambled'][clf] for r in all_folds_scrambled if r and 'real_scrambled' in r])
                    avg_synth_scrambled = np.mean([r['synthetic_scrambled'][clf] for r in all_folds_scrambled if r and 'synthetic_scrambled' in r])
                    summary_text += f"    - {clf.upper():<4} (Real / Synthetic): {avg_real_scrambled:.4f} / {avg_synth_scrambled:.4f}\n"
            else:
                # Display the single result for within-subject
                summary_text += "  - Real Data with Scrambled Labels:\n"
                for clf, acc in scrambled_results.get('real_scrambled', {}).items():
                     summary_text += f"    - {clf.upper():<4}: {acc:.4f}\n"
                if 'synthetic_scrambled' in scrambled_results:
                    summary_text += "  - Synthetic Data with Scrambled Labels:\n"
                    for clf, acc in scrambled_results.get('synthetic_scrambled', {}).items():
                         summary_text += f"    - {clf.upper():<4}: {acc:.4f}\n"

        return summary_text

    def _create_summary_df(self, results: dict) -> pd.DataFrame:
        """Creates a clean DataFrame for summarizing results"""
        summary_data = []
        baseline_results = results.get('baseline_results', {})

        baseline_avg = results['baseline_results'].get('average_metrics', {})
        baseline_std = results['baseline_results'].get('std_metrics', {})

        for gen_type in self.config.generator.generator_types:
            gen_results = results['per_generator_results'].get(gen_type, {})
            gen_avg = gen_results.get('average_metrics', {})
            gen_std = gen_results.get('std_metrics', {})
            
            if not baseline_avg or not gen_avg: continue

            for clf in self.classifiers:

                # get scores for statistical tests
                base_scores = baseline_results.get('fold_scores', {}).get(clf, [])
                aug_scores = gen_results.get('fold_scores', {}).get('aug', {}).get(clf, [])
                synth_scores = gen_results.get('fold_scores', {}).get('synthetic', {}).get(clf, [])
                
                # perform tests only if we have fold scores (i.e., for LOSO)
                p_value_aug_str = "n/a"
                p_value_synth_str = "n/a"
                if base_scores and aug_scores:
                    p_value_aug_str = self._perform_statistical_test(base_scores, aug_scores)
                if base_scores and synth_scores:
                    p_value_synth_str = self._perform_statistical_test(base_scores, synth_scores)

                base_acc = baseline_avg.get(clf)
                aug_acc = gen_avg.get('aug', {}).get(clf)
                synth_acc = gen_avg.get('synthetic', {}).get(clf)
                
                base_std_val = baseline_std.get(clf)
                aug_std_val = gen_std.get('aug', {}).get(clf)
                
                row = {
                    'Generator': gen_type,
                    'Classifier': clf.upper(),
                    'Baseline': f"{base_acc:.4f} ± {base_std_val:.4f}",
                    'Augmented': f"{aug_acc:.4f} ± {aug_std_val:.4f}",
                    'Improvement (augmented)': f"{aug_acc - base_acc:+.4f}",
                    'p-value (vs. Aug)': p_value_aug_str,
                    'Synthetic-Only': f"{synth_acc:.4f}",
                    'Improvement (synthetic) ': f"{synth_acc - base_acc:+.4f}",
                    'p-value (vs. Synth)': p_value_synth_str
                }
                summary_data.append(row)
        return pd.DataFrame(summary_data)

    def save_results(self, results: dict, experiment_name: str):
        """Saves evaluation results to CSV, TXT, and JSON"""
        # create and save summary DataFrame
        summary_df = self._create_summary_df(results)
        csv_path = os.path.join(self.output_dir, f"{experiment_name}_summary.csv")
        summary_df.to_csv(csv_path, index=False)
        print(f"\nSummary results saved to {csv_path}")
        print(summary_df.to_string(index=False, col_space=18))

        # create and save text summary
        summary_text = self._compile_summary_text(results, experiment_name)
        txt_path = os.path.join(self.output_dir, f"{experiment_name}_summary.txt")
        with open(txt_path, 'w') as f:
            f.write(summary_text)
        print(f"Readable summary saved to {txt_path}")

        # save all details to JSON
        def json_converter(o):
            if isinstance(o, (np.ndarray, np.number)): return o.tolist()
            if isinstance(o, (datetime, pd.Timestamp)): return o.isoformat()
            return str(o)
        json_path = os.path.join(self.output_dir, f"{experiment_name}_details.json")
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=4, default=json_converter)
        print(f"Detailed results saved to {json_path}")





# ------- Evaluator Implementations --------

class WithinSubjectEvaluator(BaseEvaluator):
    """Performs a simple train/test evaluation for a single subject"""
    def evaluate(self, model_class, X_train, y_train, X_test, y_test, subject_id) -> dict:
        device = get_device(self.config.device)
        results = {'experiment_info': {'type': 'within_subject_simple', 'subject_id': subject_id}}

        # baseline
        print("\n--- Classifier Performance ---")
        results['baseline_results'] = {'average_metrics': self._evaluate_single_condition(X_train, y_train, X_test, y_test, condition="baseline (no augmentation) data"), 'std_metrics': {c: 0.0 for c in self.classifiers}}

        # train models
        models_dict = self._train_class_specific_models(X_train, y_train, subject_id, model_class, device, f"subject_{subject_id}")
        
        results['per_generator_results'] = {}
        for gen_type in self.config.generator.generator_types:
            # generate data
            synth_data, synth_labels = generate_with_class_specific_models(models_dict, device, gen_type, self._get_n_samples(gen_type), self.config, self.seed, X_train, y_train)
            
            synth_data = synth_data.cpu().numpy()
            synth_labels = synth_labels.cpu().numpy()

            print("\n--- Classifier Performance AUGMENTED ---")
            aug_accs = self._evaluate_single_condition(np.concatenate([X_train, synth_data]), np.concatenate([y_train, synth_labels]), X_test, y_test, condition="augmented data")
            synth_accs = self._evaluate_single_condition(synth_data, synth_labels, X_test, y_test, condition="synthetic data")

            results['per_generator_results'][gen_type] = {
                'average_metrics': {'aug': aug_accs, 'synthetic': synth_accs},
                'std_metrics': {'aug': {c: 0.0 for c in self.classifiers}, 'synthetic': {c: 0.0 for c in self.classifiers}}, # since only performs one train/test split evaluation
                'quality_and_integrity_analysis': self._run_quality_and_integrity_analysis(X_train, y_train, synth_data, synth_labels),
                'scrambled_label_test': self._evaluate_with_scrambled_labels(X_train, y_train, X_test, y_test, synth_data, synth_labels)
            }
        
        self.save_results(results, f"{self.config.name}_subject_{subject_id}")
        return results


class LeaveOneSubjectOutEvaluator(BaseEvaluator):
    """Performs Leave-One-Subject-Out (LOSO) cross-validation"""
    def evaluate(self, model_class, experiment_name_prefix: str) -> dict:
        device = get_device(self.config.device)
        results = {
            'experiment_info': {'type': 'loso', 'dataset': self.config.data.dataset},
            'baseline_results': {'fold_scores': {clf: [] for clf in self.classifiers}},
            'per_generator_results': {gen: {'fold_scores': {'aug': {clf: [] for clf in self.classifiers}, 'synthetic': {clf: [] for clf in self.classifiers}}, 'quality_and_integrity_analysis': {}, 'scrambled_label_test': {}} for gen in self.config.generator.generator_types},
            'subject_performance': {'baseline': {}}
        }
        for gen in self.config.generator.generator_types: results['subject_performance'][gen] = {}
        
        _, _, meta = load_mi_dataset(dataset_name=self.config.data.dataset, subjects=self.config.data.subjects)
        all_subjects = np.unique(meta['subject'])
        
        for i, subject_id in enumerate(all_subjects):
            fold_id = f"test_subject_{subject_id}"
            print(f"\n{'='*70}\nProcessing LOSO Fold {i+1}/{len(all_subjects)} ({fold_id})\n{'='*70}")
            
            data = preprocessing_pipeline(self.config, exclude_subject=subject_id, visualize_first_trial=True)
            X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']
            
            # baseline evaluation for the fold
            print("\n--- Classifier Performance ---")
            baseline_accs = self._evaluate_single_condition(X_train, y_train, X_test, y_test, condition="baseline (no augmentation) data")
            results['subject_performance']['baseline'][str(subject_id)] = baseline_accs
            for clf, acc in baseline_accs.items(): results['baseline_results']['fold_scores'][clf].append(acc)

            models_dict = self._train_class_specific_models(X_train, y_train, data['subjects_train'], model_class, device, fold_id)
            
            for gen_type in self.config.generator.generator_types:
                synth_data, synth_labels = generate_with_class_specific_models(models_dict, device, gen_type, self._get_n_samples(gen_type), self.config, self.seed, X_train, y_train)

                synth_data = synth_data.cpu().numpy()
                synth_labels = synth_labels.cpu().numpy()
                ''' UNCOMMENT FOR VISUALIZATION PLOTS !!!
                if str(subject_id) == str(self.config.evaluation.visualize_fold):
                    first_class_idx = sorted(models_dict.keys())[0]
                    model_for_viz = models_dict[first_class_idx]
                    model_viz = EvaluationVisualizer(output_dir=self.config.paths._visualizations_dir, config=self.config)

                    model_viz.visualize_loso_generalization_space(
                        model_to_encode_with=model_for_viz,
                        X_train=X_train,
                        subjects_train=data['subjects_train'],
                        X_test=X_test,
                        subjects_test=data['subjects_test'],
                        synthetic_data=synth_data,
                        device=device,
                        experiment_name=experiment_name_prefix,
                        fold_id=fold_id
                    )

                    target_class_to_plot = 0
                    if target_class_to_plot in models_dict:
                        class_mask = (y_train == target_class_to_plot)
                        model_viz.visualize_matrix_examples(
                            model=models_dict[target_class_to_plot],
                            real_data=X_train[class_mask],
                            device=device,
                            name_prefix=f"{experiment_name_prefix}_{fold_id}_{gen_type}",
                            fold_id=f"Fold {fold_id} ({gen_type.capitalize()})"
                        )

                    print(f"\n  >> Generating cross-class separability plot for Fold {fold_id}...")
    
                    # We'll use the model for class 0 to test against data from class 1
                    class_0_idx = 0
                    class_1_idx = 1
                    
                    if class_0_idx in models_dict and class_1_idx in np.unique(y_train):
                        model_to_test = models_dict[class_0_idx]
                        
                        # Get the data for each class
                        X_class_0 = X_train[y_train == class_0_idx]
                        X_class_1 = X_train[y_train == class_1_idx]
                        
                        # Instantiate the visualizer if you haven't already
                        viz = EvaluationVisualizer(output_dir=self.config.paths._visualizations_dir, config=self.config)
                        
                        viz_model = ModelVisualizer(output_dir=self.config.paths._visualizations_dir, config=self.config)
                        viz_model.visualize_cross_class_separability(
                            model_to_test_with=model_to_test,
                            X_in_dist=X_class_0,
                            X_out_dist=X_class_1,
                            class_labels=(class_0_idx, class_1_idx),
                            device=device,
                            name_prefix=f"{experiment_name_prefix}_{fold_id}_separability_test"
                        )
                '''
                # evaluation
                print("\n--- Classifier Performance AUGMENTED ---")
                aug_accs = self._evaluate_single_condition(np.concatenate([X_train, synth_data]), np.concatenate([y_train, synth_labels]), X_test, y_test, condition="augmented data")
                synth_accs = self._evaluate_single_condition(synth_data, synth_labels, X_test, y_test, condition="synthetic data")
                
                results['subject_performance'][gen_type][str(subject_id)] = aug_accs
                for clf in self.classifiers:
                    results['per_generator_results'][gen_type]['fold_scores']['aug'][clf].append(aug_accs[clf])
                    results['per_generator_results'][gen_type]['fold_scores']['synthetic'][clf].append(synth_accs[clf])

                # analysis for the fold
                gen_results = results['per_generator_results'][gen_type]
                gen_results['quality_and_integrity_analysis'][fold_id] = self._run_quality_and_integrity_analysis(X_train, y_train, synth_data, synth_labels)
                gen_results['scrambled_label_test'][fold_id] = self._evaluate_with_scrambled_labels(X_train, y_train, X_test, y_test, synth_data, synth_labels)

        # calculate overall averages and std deviations
        results['baseline_results']['average_metrics'] = {c: np.mean(s) for c, s in results['baseline_results']['fold_scores'].items()}
        results['baseline_results']['std_metrics'] = {c: np.std(s) for c, s in results['baseline_results']['fold_scores'].items()}

        for gen_type in self.config.generator.generator_types:
            gen_res = results['per_generator_results'][gen_type]
            gen_res['average_metrics'] = { 'aug': {c: np.mean(s) for c, s in gen_res['fold_scores']['aug'].items()}, 'synthetic': {c: np.mean(s) for c, s in gen_res['fold_scores']['synthetic'].items()} }
            gen_res['std_metrics'] = { 'aug': {c: np.std(s) for c, s in gen_res['fold_scores']['aug'].items()}, 'synthetic': {c: np.std(s) for c, s in gen_res['fold_scores']['synthetic'].items()} }
            
        self.save_results(results, f"{experiment_name_prefix}_loso")
        return results