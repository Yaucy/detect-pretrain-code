#!/bin/bash
#SBATCH --job-name=mink_repro        # Name of the job
#SBATCH --output=logs/%x_%j.out      # Standard output log (%x = job name, %j = job ID)
#SBATCH --error=logs/%x_%j.err       # Error log
#SBATCH --time=04:00:00              # Time limit (4 hours)
#SBATCH --partition=gpu_a100         # a100 gpu
#SBATCH --gpus=1                     # Request 1 GPU
#SBATCH --ntasks=1                   # Run a single task
#SBATCH --cpus-per-task=18           # Request 18 CPU cores (standard 1/4 node ratio)

# 1. Load modules
echo "Loading modules..."
module load 2023
module load Python/3.11.3-GCCcore-12.3.0

# 2. Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# 2b. Ensure log directory exists (matches #SBATCH paths above)
mkdir -p logs

# 3. Run the Python Script
echo "Starting reproduction run..."
python src/run.py \
  --target_model meta-llama/Llama-2-7b-hf \
  --ref_model TinyLlama/TinyLlama-1.1b-intermediate-step-1431k-3T \
  --data data/temporal_optimal/summarization_len128.jsonl  \
  --output_dir out_clean \
  #--length 256
   
  

echo "Job finished!"
