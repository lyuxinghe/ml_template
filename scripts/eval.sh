#!/bin/bash

# Evaluation script for ML experiments
# Usage:
#   ./eval.sh /path/to/checkpoint.pth             # Evaluate on test set
#   ./eval.sh /path/to/checkpoint.pth val         # Evaluate on val set

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Change to project directory
cd "$PROJECT_DIR"

# Check arguments
if [ $# -lt 1 ]; then
    echo "Usage: $0 <checkpoint_path> [split]"
    echo "  checkpoint_path: Path to model checkpoint"
    echo "  split: train, val, or test (default: test)"
    exit 1
fi

CHECKPOINT="$1"
SPLIT="${2:-test}"

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint not found: $CHECKPOINT"
    exit 1
fi

# Build command
CMD="python scripts/eval.py --checkpoint $CHECKPOINT --split $SPLIT"

# Print command
echo "Running: $CMD"
echo ""

# Run evaluation
$CMD
