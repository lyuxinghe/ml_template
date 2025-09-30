"""
Config system for loading and merging configurations.
Supports loading default configs and overriding with experiment configs.
"""

import yaml
import json
import os
import argparse
from typing import Dict, Any
from pathlib import Path
from copy import deepcopy


class Config:
    """Configuration class that handles loading and merging configs."""
    
    def __init__(self, config_dict: Dict[str, Any] = None):
        """Initialize config from dictionary."""
        self._config = config_dict or {}
    
    def __getattr__(self, key: str):
        """Allow attribute-style access to config."""
        if key.startswith('_'):
            return super().__getattribute__(key)
        if key in self._config:
            value = self._config[key]
            if isinstance(value, dict):
                return Config(value)
            return value
        raise AttributeError(f"Config has no attribute '{key}'")
    
    def __getitem__(self, key: str):
        """Allow dictionary-style access to config."""
        return self._config[key]
    
    def __contains__(self, key: str):
        """Check if key exists in config."""
        return key in self._config
    
    def get(self, key: str, default=None):
        """Get value with default."""
        return self._config.get(key, default)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return deepcopy(self._config)
    
    def __repr__(self):
        """String representation."""
        return f"Config({self._config})"


def load_yaml(file_path: str) -> Dict[str, Any]:
    """Load a YAML file."""
    with open(file_path, 'r') as f:
        return yaml.safe_load(f) or {}


def save_yaml(config: Dict[str, Any], file_path: str):
    """Save config to YAML file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def save_json(config: Dict[str, Any], file_path: str):
    """Save config to JSON file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(config, f, indent=2)


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge two dictionaries. Override values take precedence.
    
    Args:
        base: Base dictionary
        override: Override dictionary
    
    Returns:
        Merged dictionary
    """
    result = deepcopy(base)
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    
    return result


def parse_override_args(args: list) -> Dict[str, Any]:
    """
    Parse command line override arguments.
    Format: key=value or nested.key=value
    
    Example:
        training.learning_rate=0.01
        dataset.batch_size=32
    
    Args:
        args: List of override arguments
    
    Returns:
        Dictionary with override values
    """
    overrides = {}
    
    for arg in args:
        if '=' not in arg:
            continue
            
        key_path, value = arg.split('=', 1)
        keys = key_path.split('.')
        
        # Try to parse value as int, float, bool, or keep as string
        try:
            if value.lower() in ['true', 'false']:
                value = value.lower() == 'true'
            elif '.' in value:
                value = float(value)
            else:
                value = int(value)
        except ValueError:
            # Keep as string
            pass
        
        # Build nested dictionary
        current = overrides
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[keys[-1]] = value
    
    return overrides


def load_config(experiment_config: str = None, 
                config_dir: str = "./configs",
                override_args: list = None) -> Config:
    """
    Load configuration by merging defaults and experiment configs.
    
    The priority order (lowest to highest):
    1. Default configs (dataset, model, training)
    2. Experiment config
    3. Command line overrides
    
    Args:
        experiment_config: Path or name of experiment config
        config_dir: Root config directory
        override_args: List of command line override arguments
    
    Returns:
        Merged Config object
    """
    config_dir = Path(config_dir)
    defaults_dir = config_dir / "defaults"
    experiments_dir = config_dir / "experiments"
    
    # Load default configs
    merged_config = {}
    default_files = ['dataset.yaml', 'model.yaml', 'training.yaml']
    
    for default_file in default_files:
        default_path = defaults_dir / default_file
        if default_path.exists():
            default_config = load_yaml(str(default_path))
            merged_config = deep_merge(merged_config, default_config)
    
    # Load experiment config if provided
    if experiment_config:
        # Check if it's a full path or just a name
        if os.path.exists(experiment_config):
            exp_path = Path(experiment_config)
        else:
            # Try to find it in experiments directory
            if not experiment_config.endswith('.yaml'):
                experiment_config += '.yaml'
            exp_path = experiments_dir / experiment_config
        
        if exp_path.exists():
            exp_config = load_yaml(str(exp_path))
            merged_config = deep_merge(merged_config, exp_config)
        else:
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
    
    # Apply command line overrides
    if override_args:
        override_dict = parse_override_args(override_args)
        merged_config = deep_merge(merged_config, override_dict)
    
    return Config(merged_config)


def load_config_from_args(experiment: str = None, 
                          config_dir: str = './configs',
                          override_args: list = None) -> Config:
    """
    Load configuration from parsed arguments.
    
    Args:
        experiment: Name or path of experiment config
        config_dir: Root directory for configs
        override_args: List of override arguments (key=value format)
    
    Returns:
        Config object
    """
    config = load_config(
        experiment_config=experiment,
        config_dir=config_dir,
        override_args=override_args
    )
    
    return config
