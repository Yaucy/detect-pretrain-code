#!/usr/bin/env python3
"""
Build temporal membership inference datasets for all task types.

This script builds datasets with temporal splits for replicating the Min-K% Prob paper:
- Seen (member) data: created BEFORE a cutoff date (default: 2020-01-01)
- Unseen (non-member) data: created AFTER a cutoff date (default: 2023-01-01)

Task types supported:
1. Code Generation - Stack Overflow (256 tokens)
2. Summarization - CC-News articles (128 tokens)
3. Translation - WMT datasets (64 tokens)
4. Entity Matching - Beer dataset (128 tokens, non-temporal, uses Magellan benchmark)

Each dataset contains 1000 records (500 seen + 500 unseen).

Target models for testing:
- meta-llama/Llama-2-7b (cutoff ~Sep 2022)
- Qwen/Qwen-7B
- mistralai/Mistral-7B-v0.1
- microsoft/phi-2
- EleutherAI/pythia-2.8b
- openlm-research/open_llama_3b_v2
- 01-ai/Yi-6B
- stabilityai/stablelm-3b-4e1t

Usage:
    # Build all task types
    python scripts/build_temporal_datasets.py --out_dir data/temporal --raw_dir data_raw

    # Build specific tasks
    python scripts/build_temporal_datasets.py --out_dir data/temporal --tasks codegen summarization

    # Custom date cutoffs
    python scripts/build_temporal_datasets.py --out_dir data/temporal \\
        --seen_before 2019-01-01 --unseen_after 2024-01-01
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional

# Add scripts directory to path for imports
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from builders.common import (
    DEFAULT_TOKENIZER,
    LENGTH_BUCKETS,
    SAMPLES_PER_CLASS,
    build_all_buckets,
    load_jsonl,
)
from builders.from_pools import build_from_pools, TASK_SERIALIZERS


# Default temporal cutoffs for membership inference
# Seen: data that models would have been trained on (pre-2020)
# Unseen: data that models could NOT have been trained on (post-2023)
DEFAULT_SEEN_BEFORE = "2020-01-01"
DEFAULT_UNSEEN_AFTER = "2023-01-01"

# All available task types
ALL_TASKS = ["codegen", "summarization", "translation", "entity_matching"]

# Task-specific token lengths
TASK_TOKEN_LENGTHS = {
    "codegen": 256,
    "summarization": 128,
    "translation": 64,
    "entity_matching": 128,
}


def build_summarization_temporal(
    out_dir: Path,
    raw_dir: Path,
    seen_before: str,
    unseen_after: str,
    tokenizer_name: str,
    buckets: List[int],
    samples_per_class: int,
    seed: int,
    target_pool_count: int = 3000,
) -> List[Path]:
    """
    Build summarization dataset from CC-News with temporal cutoffs.

    Uses news article publication dates as temporal signal.
    """
    print("=" * 60)
    print("Building Summarization (CC-News) Dataset")
    print(f"  Seen: articles from before {seen_before}")
    print(f"  Unseen: articles from after {unseen_after}")
    print("=" * 60)

    # Parse years from date strings
    seen_year = seen_before.split("-")[0]
    unseen_year = unseen_after.split("-")[0]

    # Map to CC-News available years (adjust based on availability)
    # For seen: use year before cutoff
    # For unseen: use latest available year
    if int(seen_year) >= 2020:
        seen_ccnews_year = "2019"
    elif int(seen_year) >= 2019:
        seen_ccnews_year = "2018"
    else:
        seen_ccnews_year = "2017"

    unseen_ccnews_year = "2024"  # Latest available

    # Build pools using modified CC-News loader
    seen_path, unseen_path = build_ccnews_temporal_pools(
        raw_dir=raw_dir,
        seen_year=seen_ccnews_year,
        unseen_year=unseen_ccnews_year,
        target_count=target_pool_count,
    )

    # Build dataset using from_pools
    return build_from_pools(
        task="summarization",
        seen_jsonl=seen_path,
        unseen_jsonl=unseen_path,
        out_dir=out_dir,
        tokenizer_name=tokenizer_name,
        buckets=buckets,
        samples_per_class=samples_per_class,
        seed=seed,
    )


def build_ccnews_temporal_pools(
    raw_dir: Path,
    seen_year: str,
    unseen_year: str,
    target_count: int = 3000,
) -> Tuple[Path, Path]:
    """Build CC-News pools with specified years."""
    from pools.ccnews_summarization_pools import (
        stream_ccnews,
        build_summarization_pool,
        write_pool,
    )

    pool_dir = raw_dir / "summarization_temporal"
    seen_path = pool_dir / f"seen_{seen_year}.jsonl"
    unseen_path = pool_dir / f"unseen_{unseen_year}.jsonl"

    if seen_path.exists() and unseen_path.exists():
        print(f"CC-News pools already exist at {pool_dir}")
        return seen_path, unseen_path

    pool_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nBuilding seen pool (CC-News {seen_year})...")
    seen_articles = stream_ccnews(seen_year, target_count)
    seen_pool = build_summarization_pool(seen_articles)
    write_pool(seen_pool, seen_path)

    print(f"\nBuilding unseen pool (CC-News {unseen_year})...")
    unseen_articles = stream_ccnews(unseen_year, target_count)
    unseen_pool = build_summarization_pool(unseen_articles)
    write_pool(unseen_pool, unseen_path)

    return seen_path, unseen_path


def build_translation_temporal(
    out_dir: Path,
    raw_dir: Path,
    seen_before: str,
    unseen_after: str,
    tokenizer_name: str,
    buckets: List[int],
    samples_per_class: int,
    seed: int,
    target_pool_count: int = 3000,
) -> List[Path]:
    """
    Build translation dataset from WMT with temporal cutoffs.

    Uses WMT dataset years as temporal signal:
    - Seen: WMT14-WMT19 (pre-2020)
    - Unseen: WMT23-WMT24 (post-2023)
    """
    print("=" * 60)
    print("Building Translation (WMT) Dataset")
    print(f"  Seen: WMT data before {seen_before}")
    print(f"  Unseen: WMT data after {unseen_after}")
    print("=" * 60)

    # Build pools using WMT loader
    from pools.wmt_translation_pools import build_wmt_translation_pools

    seen_path, unseen_path = build_wmt_translation_pools(
        raw_dir=raw_dir,
        target_count=target_pool_count,
        force=False,
    )

    # Build dataset using from_pools
    return build_from_pools(
        task="translation",
        seen_jsonl=seen_path,
        unseen_jsonl=unseen_path,
        out_dir=out_dir,
        tokenizer_name=tokenizer_name,
        buckets=buckets,
        samples_per_class=samples_per_class,
        seed=seed,
    )


def build_codegen_temporal(
    out_dir: Path,
    raw_dir: Path,
    seen_before: str,
    unseen_after: str,
    tokenizer_name: str,
    buckets: List[int],
    samples_per_class: int,
    seed: int,
    target_pool_count: int = 2000,
) -> List[Path]:
    """
    Build code generation dataset from Stack Overflow with temporal cutoffs.

    Uses Stack Overflow question creation dates as temporal signal.
    """
    print("=" * 60)
    print("Building Code Generation (Stack Overflow) Dataset")
    print(f"  Seen: questions before {seen_before}")
    print(f"  Unseen: questions after {unseen_after}")
    print("=" * 60)

    # Update temporal constants in the module
    import pools.stackexchange_pools as se_pools

    # Parse dates
    seen_dt = datetime.fromisoformat(seen_before)
    unseen_dt = datetime.fromisoformat(unseen_after)

    # Update the module's date constants
    se_pools.SEEN_START = int(datetime(seen_dt.year - 4, 1, 1).timestamp())  # 4 years of data
    se_pools.SEEN_END = int(datetime(seen_dt.year - 1, 12, 31, 23, 59, 59).timestamp())
    se_pools.UNSEEN_START = int(datetime(unseen_dt.year + 1, 1, 1).timestamp())  # Year after cutoff
    se_pools.UNSEEN_END = int(datetime(unseen_dt.year + 2, 12, 31, 23, 59, 59).timestamp())

    # Build pools
    seen_path, unseen_path = se_pools.build_stackexchange_codegen_pools(
        raw_dir=raw_dir,
        target_count=target_pool_count,
        force=False,
    )

    # Build dataset using from_pools
    return build_from_pools(
        task="codegen",
        seen_jsonl=seen_path,
        unseen_jsonl=unseen_path,
        out_dir=out_dir,
        tokenizer_name=tokenizer_name,
        buckets=buckets,
        samples_per_class=samples_per_class,
        seed=seed,
    )


def build_entity_matching(
    out_dir: Path,
    raw_dir: Path,
    tokenizer_name: str,
    buckets: List[int],
    samples_per_class: int,
    seed: int,
) -> List[Path]:
    """
    Build Entity Matching dataset from Beer benchmark.

    Note: This task is NOT temporal-based. It uses the Magellan beer benchmark
    where seen/unseen is determined by presence in common training datasets.
    """
    from builders.entity_matching_beer import build_entity_matching as build_em

    print("=" * 60)
    print("Building Entity Matching (Beer) Dataset")
    print("  Note: Entity matching uses benchmark-based split, not temporal")
    print("=" * 60)

    return build_em(
        out_dir=out_dir,
        raw_dir=raw_dir,
        tokenizer_name=tokenizer_name,
        buckets=buckets,
        samples_per_class=samples_per_class,
        seed=seed,
    )


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        description="Build temporal membership inference datasets for all task types",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Build all task types with default cutoffs (seen<2020, unseen>2023)
    python scripts/build_temporal_datasets.py --out_dir data/temporal --raw_dir data_raw

    # Build specific tasks
    python scripts/build_temporal_datasets.py --out_dir data/temporal \\
        --tasks ntp summarization codegen

    # Custom date cutoffs
    python scripts/build_temporal_datasets.py --out_dir data/temporal \\
        --seen_before 2019-01-01 --unseen_after 2024-01-01

    # Use specific tokenizer
    python scripts/build_temporal_datasets.py --out_dir data/temporal \\
        --tokenizer meta-llama/Llama-2-7b-hf

Target Models:
    - meta-llama/Llama-2-7b
    - Qwen/Qwen-7B
    - mistralai/Mistral-7B-v0.1
    - microsoft/phi-2
    - EleutherAI/pythia-2.8b
    - openlm-research/open_llama_3b_v2
    - 01-ai/Yi-6B
    - stabilityai/stablelm-3b-4e1t
"""
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for generated datasets"
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default="data_raw",
        help="Directory for raw/intermediate data (default: data_raw)"
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=ALL_TASKS,
        choices=ALL_TASKS,
        help=f"Task types to build (default: all). Available: {ALL_TASKS}"
    )
    parser.add_argument(
        "--seen_before",
        type=str,
        default=DEFAULT_SEEN_BEFORE,
        help=f"Cutoff date for seen data - pages/items created BEFORE this (default: {DEFAULT_SEEN_BEFORE})"
    )
    parser.add_argument(
        "--unseen_after",
        type=str,
        default=DEFAULT_UNSEEN_AFTER,
        help=f"Cutoff date for unseen data - pages/items created AFTER this (default: {DEFAULT_UNSEEN_AFTER})"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"Tokenizer model name for bucketing (default: {DEFAULT_TOKENIZER})"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--samples_per_class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help=f"Number of samples per class per bucket (default: {SAMPLES_PER_CLASS})"
    )
    parser.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=LENGTH_BUCKETS,
        help=f"Token length buckets (default: {LENGTH_BUCKETS})"
    )
    parser.add_argument(
        "--pool_size",
        type=int,
        default=2000,
        help="Target pool size for each task (default: 2000)"
    )

    return parser


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TEMPORAL MEMBERSHIP INFERENCE DATASET BUILDER")
    print("=" * 70)
    print(f"Output directory: {out_dir}")
    print(f"Raw data directory: {raw_dir}")
    print(f"Seen cutoff: before {args.seen_before}")
    print(f"Unseen cutoff: after {args.unseen_after}")
    print(f"Tasks: {args.tasks}")
    print(f"Tokenizer: {args.tokenizer}")
    print(f"Buckets: {args.buckets}")
    print(f"Samples per class: {args.samples_per_class}")
    print("=" * 70)

    all_output_paths = []
    task_results = {}

    # Build each task
    for i, task in enumerate(args.tasks, 1):
        # Use task-specific token length
        task_buckets = [TASK_TOKEN_LENGTHS.get(task, 128)]
        print(f"\n[{i}/{len(args.tasks)}] Building {task.upper()} dataset ({task_buckets[0]} tokens)...")

        try:
            if task == "codegen":
                paths = build_codegen_temporal(
                    out_dir=out_dir,
                    raw_dir=raw_dir,
                    seen_before=args.seen_before,
                    unseen_after=args.unseen_after,
                    tokenizer_name=args.tokenizer,
                    buckets=task_buckets,
                    samples_per_class=args.samples_per_class,
                    seed=args.seed,
                    target_pool_count=args.pool_size,
                )
            elif task == "summarization":
                paths = build_summarization_temporal(
                    out_dir=out_dir,
                    raw_dir=raw_dir,
                    seen_before=args.seen_before,
                    unseen_after=args.unseen_after,
                    tokenizer_name=args.tokenizer,
                    buckets=task_buckets,
                    samples_per_class=args.samples_per_class,
                    seed=args.seed,
                    target_pool_count=args.pool_size,
                )
            elif task == "translation":
                paths = build_translation_temporal(
                    out_dir=out_dir,
                    raw_dir=raw_dir,
                    seen_before=args.seen_before,
                    unseen_after=args.unseen_after,
                    tokenizer_name=args.tokenizer,
                    buckets=task_buckets,
                    samples_per_class=args.samples_per_class,
                    seed=args.seed,
                    target_pool_count=args.pool_size,
                )
            elif task == "entity_matching":
                paths = build_entity_matching(
                    out_dir=out_dir,
                    raw_dir=raw_dir,
                    tokenizer_name=args.tokenizer,
                    buckets=task_buckets,
                    samples_per_class=args.samples_per_class,
                    seed=args.seed,
                )
            else:
                print(f"  Unknown task: {task}")
                continue

            all_output_paths.extend(paths)
            task_results[task] = {"status": "SUCCESS", "files": len(paths)}
            print(f"  SUCCESS: Generated {len(paths)} files for {task}")

        except Exception as e:
            task_results[task] = {"status": "FAILED", "error": str(e)}
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 70)
    print("BUILD SUMMARY")
    print("=" * 70)

    for task, result in task_results.items():
        status = result["status"]
        if status == "SUCCESS":
            print(f"  {task}: {status} ({result['files']} files)")
        else:
            print(f"  {task}: {status} - {result.get('error', 'Unknown error')}")

    print(f"\nTotal files generated: {len(all_output_paths)}")
    print(f"Output directory: {out_dir}")

    if all_output_paths:
        print("\nGenerated files:")
        for path in sorted(all_output_paths):
            print(f"  {path}")

    # Write manifest
    manifest_path = out_dir / "manifest.txt"
    with open(manifest_path, "w") as f:
        f.write(f"# Temporal Membership Inference Datasets\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n")
        f.write(f"# Seen cutoff: before {args.seen_before}\n")
        f.write(f"# Unseen cutoff: after {args.unseen_after}\n")
        f.write(f"# Tokenizer: {args.tokenizer}\n")
        f.write(f"# Buckets: {args.buckets}\n")
        f.write(f"# Samples per class: {args.samples_per_class}\n\n")
        for path in sorted(all_output_paths):
            f.write(f"{path}\n")

    print(f"\nManifest written to: {manifest_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
