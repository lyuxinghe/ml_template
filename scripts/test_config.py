"""
Simple script to test the configuration system.
"""

from ml_template.utils.config import load_config


def test_config_loading():
    """Test config loading."""
    print("Testing configuration system...\n")
    
    # Test 1: Load defaults only
    print("=" * 60)
    print("Test 1: Loading default configs")
    print("=" * 60)
    config = load_config()
    print(f"Dataset name: {config.dataset.name}")
    print(f"Batch size: {config.dataset.batch_size}")
    print(f"Model name: {config.model.name}")
    print(f"Hidden channels: {config.model.hidden_channels}")
    print(f"Training epochs: {config.training.epochs}")
    print(f"Learning rate: {config.training.learning_rate}")
    print()
    
    # Test 2: Load with experiment config
    print("=" * 60)
    print("Test 2: Loading experiment config (mnist_basic_experiment)")
    print("=" * 60)
    config = load_config(experiment_config='mnist_basic_experiment')
    print(f"Experiment name: {config.experiment.name}")
    print(f"Batch size (overridden): {config.dataset.batch_size}")
    print(f"Hidden channels (overridden): {config.model.hidden_channels}")
    print(f"Training epochs (overridden): {config.training.epochs}")
    print()
    
    # Test 3: Load with command-line overrides
    print("=" * 60)
    print("Test 3: Loading with command-line overrides")
    print("=" * 60)
    override_args = [
        'training.learning_rate=0.01',
        'dataset.batch_size=256',
        'model.dropout=0.1'
    ]
    config = load_config(
        experiment_config='mnist_basic_experiment',
        override_args=override_args
    )
    print(f"Learning rate (overridden): {config.training.learning_rate}")
    print(f"Batch size (overridden): {config.dataset.batch_size}")
    print(f"Dropout (overridden): {config.model.dropout}")
    print()
    
    # Test 4: Convert to dict
    print("=" * 60)
    print("Test 4: Convert config to dictionary")
    print("=" * 60)
    config_dict = config.to_dict()
    print(f"Config dict keys: {list(config_dict.keys())}")
    print()
    
    print("✅ All tests passed!")


if __name__ == "__main__":
    test_config_loading()
