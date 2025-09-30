# PyTorch ML Project Template

A clean, flexible PyTorch machine learning project template with a powerful configuration system and organized structure. **Use this as a template for all your ML projects!**

## Features

- 🔧 **Flexible Config System**: Hierarchical configs (defaults → experiment → CLI overrides)
- 📊 **Comprehensive Logging**: Automatic experiment tracking with saved configs and metrics
- 🎯 **Reproducible**: Merged configs saved with each run
- 📦 **Editable Package**: No sys.path hacks, clean imports
- 🚀 **Ready to Run**: Working MNIST example included
- 🎨 **Easy Customization**: One command to rename for your project

## Using This Template for a New Project

### Option 1: Quick Setup (Recommended)

```bash
# 1. Clone or download this template
git clone <this-repo-url> my_project
cd my_project

# 2. Run setup script to customize project name
python setup_project.py my_project

# 3. Install
pip install -e .

# 4. Start training!
./scripts/train.sh mnist_basic_experiment
```

The `setup_project.py` script will:
- Rename the package from `ml_template` to your project name
- Update all imports throughout the codebase
- Update setup.py, pyproject.toml, and README
- Make your project ready to use

### Option 2: Manual Setup

If you prefer to keep the `ml_template` name initially:

```bash
# Install directly
pip install -e .

# Rename later if needed
python setup_project.py my_project_name
```

## Quick Start

### 1. Installation

```bash
# Install package in editable mode
pip install -e .
```

This installs all dependencies and makes the package importable from anywhere.

### 2. Run Training

```bash
# Train with experiment config
./scripts/train.sh mnist_basic_experiment

# Use specific GPU
./scripts/train.sh mnist_basic_experiment training.device=0
./scripts/train.sh mnist_basic_experiment training.device=1
./scripts/train.sh mnist_basic_experiment training.device=2

# Use CPU
./scripts/train.sh mnist_basic_experiment training.device=cpu

# Quick test (2 epochs)
./scripts/train.sh mnist_basic_experiment training.epochs=2

# Override parameters
./scripts/train.sh mnist_basic_experiment training.learning_rate=0.001 dataset.batch_size=256
```

### 3. Evaluate

```bash
./scripts/eval.sh logs/mnist_basic_experiment_*/checkpoints/best_model.pth
```

## Project Structure

```
.
├── src/ml_template/           # Main package (rename with setup_project.py)
│   ├── dataset/               # Dataset loaders
│   ├── model/                 # Model architectures
│   └── utils/                 # Config, logger, trainer
├── configs/
│   ├── defaults/              # Default configurations
│   │   ├── dataset.yaml
│   │   ├── model.yaml
│   │   └── training.yaml
│   └── experiments/           # Experiment-specific configs
│       └── mnist_basic_experiment.yaml
├── scripts/
│   ├── train.py, eval.py      # Training/evaluation scripts
│   └── train.sh, eval.sh      # Shell wrappers
├── third_party/               # External dependencies
├── setup_project.py           # Project customization script
├── setup.py, pyproject.toml   # Package configuration
└── requirements.txt
```

## Configuration System

### Hierarchical Config Merging

Configs merge in priority order (lowest to highest):
1. **Defaults** (`configs/defaults/*.yaml`)
2. **Experiment config** (`configs/experiments/*.yaml`)
3. **Command-line arguments**

### Example: Default Config

`configs/defaults/training.yaml`:
```yaml
training:
  epochs: 10
  learning_rate: 0.001
  optimizer: "adam"
  device: 0
  seed: 42
```

### Example: Experiment Config

`configs/experiments/mnist_basic_experiment.yaml`:
```yaml
experiment:
  name: "mnist_basic_experiment"
  description: "Basic MNIST classification"

# Override defaults
dataset:
  batch_size: 128

model:
  hidden_channels: [32, 64, 128]

training:
  epochs: 15
  learning_rate: 0.0005
```

### Command-Line Overrides

```bash
# Override any parameter
./scripts/train.sh mnist_basic_experiment \
    training.epochs=20 \
    dataset.batch_size=256 \
    model.dropout=0.3

# Clean output (only progress bars, no logger messages in trainer)
./scripts/train.sh mnist_basic_experiment training.verbose=false
```

### Reproducibility

**Key Feature**: The complete merged config is saved with each experiment in `logs/<experiment>_<timestamp>/config.yaml`. This ensures you can reproduce results even if default configs change later.

## Usage Examples

### Basic Training

```bash
# Use experiment config
./scripts/train.sh mnist_basic_experiment

# Use defaults only
./scripts/train.sh

# With overrides
./scripts/train.sh mnist_basic_experiment training.epochs=5
```

### Hyperparameter Search

```bash
for lr in 0.0001 0.001 0.01; do
    ./scripts/train.sh mnist_basic_experiment training.learning_rate=$lr
done
```

### Resume Training

```bash
./scripts/train.sh mnist_basic_experiment \
    training.resume=logs/mnist_basic_experiment_20250930_120000/checkpoints/checkpoint_epoch_10.pth
```

### Python API

```python
from ml_template.utils.config import load_config
from ml_template.utils.logger import create_logger
from ml_template.utils.trainer import Trainer
from ml_template.dataset import get_mnist_dataloaders
from ml_template.model import create_model

# Load config with overrides
config = load_config(
    experiment_config='mnist_basic_experiment',
    override_args=['training.epochs=5']
)

# Create logger (saves config automatically)
logger = create_logger(config)

# Load data
train_loader, val_loader, test_loader = get_mnist_dataloaders(
    root=config.dataset.root,
    batch_size=config.dataset.batch_size,
    num_workers=config.dataset.num_workers,
    shuffle=config.dataset.shuffle,
    download=config.dataset.download,
    train_split=config.dataset.train_split
)

# Create model
model = create_model(
    name=config.model.name,
    input_channels=config.model.input_channels,
    hidden_channels=config.model.hidden_channels,
    num_classes=config.model.num_classes,
    dropout=config.model.dropout
)

# Train
trainer = Trainer(model, train_loader, val_loader, test_loader, config, logger)
trainer.train()
```

## Experiment Logs

Each training run creates a timestamped directory:

```
logs/mnist_basic_experiment_20250930_120000/
├── config.yaml            # Complete merged config
├── config.json            # Same in JSON format
├── train.log              # Training logs
├── metrics.json           # All metrics (train/val/test)
└── checkpoints/
    ├── best_model.pth     # Best model (highest val accuracy)
    └── checkpoint_epoch_*.pth
```

## Third Party Dependencies

Place external libraries in the `third_party/` directory:

```bash
# Clone external repos
cd third_party
git clone https://github.com/external/repo.git

# Install if needed
cd repo
pip install -e .
```

Or use git submodules:
```bash
git submodule add https://github.com/external/repo.git third_party/repo
```

## Creating New Experiments

### 1. Create Experiment Config

`configs/experiments/my_experiment.yaml`:
```yaml
experiment:
  name: "my_experiment"
  description: "My custom experiment"

dataset:
  batch_size: 256

model:
  hidden_channels: [64, 128, 256]
  dropout: 0.2

training:
  epochs: 30
  learning_rate: 0.0001
```

### 2. Run Experiment

```bash
./scripts/train.sh my_experiment
```

## Extending the Template

### Add a New Dataset

1. Create `src/ml_template/dataset/my_dataset.py`:
```python
def get_my_dataloaders(root, batch_size, ...):
    # Implementation
    return train_loader, val_loader, test_loader
```

2. Update `src/ml_template/dataset/__init__.py`:
```python
from .my_dataset import get_my_dataloaders
```

3. Create/update `configs/defaults/dataset.yaml`:
```yaml
dataset:
  name: "my_dataset"
  # ... dataset-specific params
```

### Add a New Model

1. Create `src/ml_template/model/my_model.py`:
```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # Implementation
```

2. Update `src/ml_template/model/simple_net.py` in `create_model()`:
```python
def create_model(name, ...):
    if name == "SimpleCNN":
        return SimpleCNN(...)
    elif name == "MyModel":
        return MyModel(...)
```

3. Create/update `configs/defaults/model.yaml`:
```yaml
model:
  name: "MyModel"
  # ... model-specific params
```

## Configuration API

### Load Config

```python
from ml_template.utils.config import load_config, load_config_from_args

# From file
config = load_config(experiment_config='my_experiment')

# From command-line args
config = load_config_from_args()

# With overrides
config = load_config(
    experiment_config='my_experiment',
    override_args=['training.epochs=20', 'dataset.batch_size=256']
)
```

### Access Config Values

```python
# Attribute style
epochs = config.training.epochs
lr = config.training.learning_rate

# Dictionary style
epochs = config['training']['epochs']

# Get with default
val = config.training.get('optional_param', default_value)

# Convert to dict
config_dict = config.to_dict()
```

## Training Features

- **Automatic checkpointing**: Best model + periodic saves
- **Learning rate scheduling**: StepLR, CosineAnnealingLR
- **Progress bars**: Real-time training progress (tqdm)
- **Metrics logging**: Train/val/test metrics
- **Resume training**: Continue from checkpoint
- **Seed setting**: Reproducible results

## Tips

1. **Project Setup**: Run `python setup_project.py <name>` for new projects
2. **Experiment Organization**: Always use experiment configs for actual experiments
3. **Quick Tests**: Use command-line overrides for quick parameter tests
4. **Hyperparameter Sweeps**: Use bash loops with command-line overrides
5. **Reproducibility**: The saved `config.yaml` in logs contains everything needed to reproduce


## Common Commands

```bash
# Setup new project
python setup_project.py my_project_name

# Install
pip install -e .

# Test installation
python -c "import ml_template; print(ml_template.__version__)"

# Test config system
python scripts/test_config.py

# Train
./scripts/train.sh mnist_basic_experiment

# Train with overrides
./scripts/train.sh mnist_basic_experiment training.epochs=2 dataset.batch_size=128

# Train on specific GPU
./scripts/train.sh mnist_basic_experiment training.device=1

# Clean mode (only progress bars)
./scripts/train.sh mnist_basic_experiment training.verbose=false

# Evaluate
./scripts/eval.sh logs/mnist_basic_experiment_*/checkpoints/best_model.pth

# Evaluate on validation set
./scripts/eval.sh logs/mnist_basic_experiment_*/checkpoints/best_model.pth val

# View logs
cat logs/mnist_basic_experiment_*/train.log
tail -f logs/mnist_basic_experiment_*/train.log  # Follow real-time

# View metrics
cat logs/mnist_basic_experiment_*/metrics.json | python -m json.tool
```

## Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- numpy >= 1.24.0
- pyyaml >= 6.0
- tqdm >= 4.65.0

## Expected Results (MNIST)

With default `mnist_basic_experiment`:
- Training accuracy: ~99%
- Validation accuracy: ~98-99%
- Test accuracy: ~98-99%
- Training time: ~5-10 min (GPU) / ~20-30 min (CPU)

## Troubleshooting

**Import Error: No module named 'ml_template' (or your project name)**
```bash
pip install -e .
```

**CUDA out of memory**
```bash
./scripts/train.sh mnist_basic_experiment dataset.batch_size=32
```

**Permission denied (shell scripts)**
```bash
chmod +x scripts/*.sh
```

## License

MIT