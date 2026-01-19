#!/usr/bin/env python3
"""
Run Min-K% Prob evaluation on temporal datasets for multiple models.

This script:
1. Builds temporal datasets for all task types (if not already built)
2. Runs Min-K% Prob detection on specified models
3. Generates evaluation metrics and plots

Target models:
- meta-llama/Llama-2-7b-hf
- Qwen/Qwen-7B
- mistralai/Mistral-7B-v0.1
- microsoft/phi-2
- EleutherAI/pythia-2.8b
- openlm-research/open_llama_3b_v2
- 01-ai/Yi-6B
- stabilityai/stablelm-3b-4e1t

Usage:
    # Run all evaluations
    python scripts/run_temporal_evaluation.py --data_dir data/temporal --output_dir results

    # Run for specific models
    python scripts/run_temporal_evaluation.py --data_dir data/temporal --output_dir results \\
        --models meta-llama/Llama-2-7b-hf mistralai/Mistral-7B-v0.1

    # Run for specific tasks
    python scripts/run_temporal_evaluation.py --data_dir data/temporal --output_dir results \\
        --tasks ntp summarization
"""

import argparse
import subprocess
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any


# Target models for evaluation
TARGET_MODELS = [
    "meta-llama/Llama-2-7b-hf",
    "Qwen/Qwen-7B",
    "mistralai/Mistral-7B-v0.1",
    "microsoft/phi-2",
    "EleutherAI/pythia-2.8b",
    "openlm-research/open_llama_3b_v2",
    "01-ai/Yi-6B",
    "stabilityai/stablelm-3b-4e1t",
]

# Task types and their file patterns
# Each task has a specific token length:
#   - codegen: 256 tokens
#   - summarization: 128 tokens
#   - translation: 64 tokens
#   - entity_matching: 128 tokens
TASK_FILE_PATTERNS = {
    "codegen": "codegen_len256.jsonl",
    "summarization": "summarization_len128.jsonl",
    "translation": "translation_len64.jsonl",
    "entity_matching": "entity_matching_len128.jsonl",
}


def find_data_files(data_dir: Path, tasks: List[str]) -> Dict[str, List[Path]]:
    """Find all dataset files for specified tasks."""
    files = {}
    for task in tasks:
        pattern = TASK_FILE_PATTERNS.get(task)
        if not pattern:
            print(f"Warning: Unknown task '{task}', skipping")
            continue

        task_files = list(data_dir.glob(pattern))
        if task_files:
            files[task] = sorted(task_files)
            print(f"  {task}: {len(task_files)} files")
        else:
            print(f"  {task}: No files found matching '{pattern}'")

    return files


def run_evaluation(
    model: str,
    data_file: Path,
    output_dir: Path,
    ref_model: str = None,
) -> Dict[str, Any]:
    """
    Run evaluation for a single model on a single data file.

    Returns evaluation results dict.
    """
    if ref_model is None:
        ref_model = model  # Self-reference

    # Construct output directory
    model_name_safe = model.replace("/", "_")
    data_name = data_file.stem
    run_output_dir = output_dir / model_name_safe / data_name

    run_output_dir.mkdir(parents=True, exist_ok=True)

    # Construct command
    cmd = [
        sys.executable,
        "src/run.py",
        "--target_model", model,
        "--ref_model", ref_model,
        "--data", str(data_file),
        "--key_name", "input",
        "--output_dir", str(run_output_dir),
    ]

    print(f"  Running: {' '.join(cmd[:6])}...")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour timeout
        )

        if result.returncode != 0:
            print(f"    ERROR: {result.stderr[:200]}")
            return {"status": "error", "error": result.stderr}

        return {
            "status": "success",
            "model": model,
            "data_file": str(data_file),
            "output_dir": str(run_output_dir),
        }

    except subprocess.TimeoutExpired:
        return {"status": "timeout", "model": model, "data_file": str(data_file)}
    except Exception as e:
        return {"status": "error", "error": str(e)}


def generate_slurm_script(
    models: List[str],
    data_files: Dict[str, List[Path]],
    output_dir: Path,
    script_path: Path,
    job_name: str = "mink_eval",
    partition: str = "gpu",
    time: str = "24:00:00",
    gpus: int = 1,
) -> Path:
    """Generate a SLURM batch script for running evaluations."""

    # Count total jobs
    total_jobs = sum(len(files) for files in data_files.values()) * len(models)

    script_content = f'''#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --time={time}
#SBATCH --gpus={gpus}
#SBATCH --output=logs/{job_name}_%j.out
#SBATCH --error=logs/{job_name}_%j.err

# Min-K% Prob Temporal Evaluation
# Generated: {datetime.now().isoformat()}
# Total evaluations: {total_jobs}

# Activate environment
source venv/bin/activate

# Set up environment
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=~/.cache/huggingface

# Create output directory
mkdir -p {output_dir}
mkdir -p logs

echo "Starting Min-K% Prob evaluation..."
echo "Models: {len(models)}"
echo "Total evaluations: {total_jobs}"

'''

    # Add evaluation commands
    job_id = 0
    for model in models:
        model_safe = model.replace("/", "_")
        script_content += f'\n# Model: {model}\n'
        script_content += f'echo "\\n[{model}]"\n'

        for task, files in data_files.items():
            for data_file in files:
                job_id += 1
                run_output = output_dir / model_safe / data_file.stem

                script_content += f'''
echo "  [{job_id}/{total_jobs}] {task}: {data_file.name}"
python src/run.py \\
    --target_model {model} \\
    --ref_model {model} \\
    --data {data_file} \\
    --key_name input \\
    --output_dir {run_output}
'''

    script_content += '''
echo "\\nEvaluation complete!"
echo "Results saved to: ''' + str(output_dir) + '''"
'''

    script_path.write_text(script_content)
    print(f"SLURM script written to: {script_path}")

    return script_path


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Min-K% Prob evaluation on temporal datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing temporal datasets"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/temporal",
        help="Output directory for results"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=TARGET_MODELS,
        help="Models to evaluate"
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=list(TASK_FILE_PATTERNS.keys()),
        help="Task types to evaluate"
    )
    parser.add_argument(
        "--generate_slurm",
        action="store_true",
        help="Generate SLURM script instead of running directly"
    )
    parser.add_argument(
        "--slurm_partition",
        type=str,
        default="gpu",
        help="SLURM partition for job submission"
    )
    parser.add_argument(
        "--slurm_time",
        type=str,
        default="24:00:00",
        help="SLURM time limit"
    )

    return parser


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        print("Please run build_temporal_datasets.py first to generate datasets.")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MIN-K% PROB TEMPORAL EVALUATION")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Models: {len(args.models)}")
    print(f"Tasks: {args.tasks}")

    # Find data files
    print("\nFinding dataset files...")
    data_files = find_data_files(data_dir, args.tasks)

    if not data_files:
        print("Error: No dataset files found!")
        return 1

    total_files = sum(len(files) for files in data_files.values())
    total_evaluations = total_files * len(args.models)
    print(f"\nTotal evaluations to run: {total_evaluations}")

    if args.generate_slurm:
        # Generate SLURM script
        script_path = Path("scripts/slurm_temporal_eval.sh")
        generate_slurm_script(
            models=args.models,
            data_files=data_files,
            output_dir=output_dir,
            script_path=script_path,
            partition=args.slurm_partition,
            time=args.slurm_time,
        )
        print(f"\nTo submit: sbatch {script_path}")
        return 0

    # Run evaluations directly
    print("\n" + "=" * 70)
    print("RUNNING EVALUATIONS")
    print("=" * 70)

    results = []
    eval_count = 0

    for model in args.models:
        print(f"\n[Model: {model}]")

        for task, files in data_files.items():
            print(f"  Task: {task}")

            for data_file in files:
                eval_count += 1
                print(f"  [{eval_count}/{total_evaluations}] {data_file.name}")

                result = run_evaluation(
                    model=model,
                    data_file=data_file,
                    output_dir=output_dir,
                )
                result["task"] = task
                results.append(result)

    # Write results summary
    summary_path = output_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "models": args.models,
            "tasks": args.tasks,
            "total_evaluations": total_evaluations,
            "results": results,
        }, f, indent=2)

    print(f"\n\nSummary written to: {summary_path}")

    # Print summary
    success_count = sum(1 for r in results if r.get("status") == "success")
    error_count = sum(1 for r in results if r.get("status") == "error")
    timeout_count = sum(1 for r in results if r.get("status") == "timeout")

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Total: {len(results)}")
    print(f"Success: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Timeouts: {timeout_count}")

    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
