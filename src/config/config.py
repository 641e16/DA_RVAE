import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

@dataclass
class ModelConfig:
    """Model configuration parameters"""
    model_type: str
    n_channels: int
    latent_dim: int
    seed: int = 11
    class_specific: bool = False

@dataclass
class TrainingConfig:
    """Training configuration parameters"""
    epochs: int
    batch_size: int
    early_stopping_patience: int
    beta_start: float
    beta_end: float
    gamma: float

@dataclass
class DataConfig:
    """Data configuration parameters"""
    dataset: str  # BNCI2014_004 or BNCI2015_001
    test_size: float
    n_splits: int
    fmin: float
    fmax: float
    tmin: float 
    tmax: float
    subjects: List[int] # empty list means all subjects
    paradigm: str = "MI"
    n_classes: int = 2
    seed: int = 11
    

@dataclass
class GeneratorConfig:
    """Generator configuration parameters"""
    generator_types: List[str]
    n_samples_per_class: int
    n_synthetic_per_real: int
    diversity_scale: float


@dataclass
class EvaluationConfig:
    """Evaluation configuration parameters"""
    eval_type: str
    test_size: float
    n_splits: int
    visualize_fold: int
    classifiers: List[str] = field(default_factory=lambda: ["mdm", "knn", "svc"])
    save_results: bool = True

@dataclass
class AlignmentConfig:
    """Alignment configuration parameters"""
    enabled: bool
    epsilon: float = 1e-6  # numerical stability for SPD matrices


@dataclass
class PathConfig:
    """Path configuration parameters"""
    data_dir: str = "./data"
    results_base_dir: str = "./results" # base directory for all experiment outputs
    
    _experiment_dir: str = None
    _results_dir: str = None      # for detailed numerical results, CSVs, etc...
    _visualizations_dir: str = None # for plots and figures
    _models_dir: str = None         # for saved model files (.pth)


@dataclass
class ExperimentConfig:
    """Experiment configuration parameters"""
    name: str
    description: str
    device: str
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathConfig = field(default_factory=PathConfig)


    def initialize_paths(self):
        """Initialize experiment-specific paths and create directories"""
        # define the root directory for the current experiment
        self.paths._experiment_dir = os.path.join(self.paths.results_base_dir, self.name)
        
        # define specific subdirectories within the experiment directory
        self.paths._results_dir = os.path.join(self.paths._experiment_dir, "results_data")
        self.paths._visualizations_dir = os.path.join(self.paths._experiment_dir, "visualizations")
        self.paths._models_dir = os.path.join(self.paths._experiment_dir, "models")
        
        # create all these directories
        os.makedirs(self.paths._experiment_dir, exist_ok=True)
        os.makedirs(self.paths._results_dir, exist_ok=True)
        os.makedirs(self.paths._visualizations_dir, exist_ok=True)
        os.makedirs(self.paths._models_dir, exist_ok=True) 
        #os.makedirs(self.paths.data_dir, exist_ok=True)
        
        return self

def load_config(config_path: str) -> ExperimentConfig:
    """Load configuration from YAML file"""
    # check if config file exists, if not create a default one
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")
    
    # load existing config
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # create configuration objects
    model_config = ModelConfig(**config_dict.get('model', {}))
    training_config = TrainingConfig(**config_dict.get('training', {}))
    data_config = DataConfig(**config_dict.get('data', {}))
    generator_config = GeneratorConfig(**config_dict.get('generator', {}))
    evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))
    paths_config = PathConfig(**config_dict.get('paths', {}))
    alignment_config = AlignmentConfig(**config_dict.get('alignment', {}))
    
    # create experiment configuration
    experiment_config = ExperimentConfig(
        name=config_dict.get('name'),
        description=config_dict.get('description'),
        device=config_dict.get('device'),
        model=model_config,
        training=training_config,
        data=data_config,
        generator=generator_config,
        evaluation=evaluation_config,
        paths=paths_config,
        alignment=alignment_config
    )

    # initialize paths for experiment
    experiment_config.initialize_paths()
    
    return experiment_config

def save_config(config, config_path):
    """Save configuration to YAML file"""
    # convert dataclass to dictionary
    config_dict = {
        'name': config.name,
        'description': config.description,
        'device': config.device,
        'model': config.__dict__['model'].__dict__,
        'training': config.__dict__['training'].__dict__,
        'data': config.__dict__['data'].__dict__,
        'generator': config.__dict__['generator'].__dict__,
        'evaluation': config.__dict__['evaluation'].__dict__,
        'paths': config.__dict__['paths'].__dict__,
        'alignment': config.__dict__['alignment'].__dict__
    }
    
    # create directory if it doesn't exist
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    # save to YAML file
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)