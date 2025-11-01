#!/bin/bash

# Test the inference pipeline locally (without Docker)

set -e  # Exit on error

echo "Testing inference pipeline locally..."

# Check if python3-venv is installed
if ! dpkg -l | grep -q python3-venv; then
    echo "python3-venv not found. Installing..."
    echo "You may need to run: sudo apt install python3-venv python3-full"
    echo "Or use Docker instead: make build && make run"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
. venv/bin/activate

# Upgrade pip first
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -e .
pip install -r inferencePipeline/requirements.txt

# Set environment variables for offline mode (optional for local testing)
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export TF_ENABLE_ONEDNN_OPTS=0
export DEV="1"
export MODEL_CACHE_DIR="models"
MODEL_NAME=$1

# Run the script
echo "Running inference pipeline..."
python run.py \
    --config-name $MODEL_NAME \
    wandb.mode=offline

# Deactivate virtual environment
deactivate

echo "Test completed!"


# tar czf submission.tar.gz inferencePipeline
