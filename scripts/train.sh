#!/bin/bash

# Training script for ML experiments
# Usage:
#   ./train.sh                                    # Train with defaults
#   ./train.sh mnist_basic_experiment             # Train with specific experiment
#   ./train.sh mnist_basic_experiment training.epochs=20  # Train with overrides

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Change to project directory
cd "$PROJECT_DIR"

# Parse arguments
EXPERIMENT_NAME=""
OVERRIDE_ARGS=()

if [ $# -gt 0 ]; then
    EXPERIMENT_NAME="$1"
    shift
    OVERRIDE_ARGS=("$@")
fi

# Build command
CMD="python scripts/train.py"

if [ -n "$EXPERIMENT_NAME" ]; then
    CMD="$CMD --experiment $EXPERIMENT_NAME"
fi

if [ ${#OVERRIDE_ARGS[@]} -gt 0 ]; then
    CMD="$CMD ${OVERRIDE_ARGS[@]}"
fi

# Print command
echo "Running: $CMD"
echo ""

# Run training
$CMD
