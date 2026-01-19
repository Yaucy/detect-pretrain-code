#!/bin/bash

# 1. Load system modules (Standard 2023 software stack on Snellius)
echo "Loading system modules..."
module load 2023
module load Python/3.11.3-GCCcore-12.3.0

# 2. Create Virtual Environment
if [ -d "venv" ]; then
    echo "Virtual environment 'venv' already exists."
else
    echo "Creating virtual environment..."
    python -m venv venv
fi

# 3. Activate Environment
echo "Activating virtual environment..."
source venv/bin/activate

# 4. Upgrade pip and install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install numpy torch transformers==4.40.0 datasets tqdm matplotlib scikit-learn accelerate einops transformers_stream_generator==0.0.4 tiktoken sentencepiece protobuf

echo "Setup complete! You can now run 'source venv/bin/activate' to start working."
