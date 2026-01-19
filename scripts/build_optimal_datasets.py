#!/usr/bin/env python3
"""
Build optimal temporal datasets with maximum available samples at longest lengths.

Target: 500 seen + 500 unseen per task at task-specific token lengths.

Task Types and Token Lengths:
  - codegen: 256 tokens (Stack Overflow)
  - summarization: 128 tokens (CC-News)
  - translation: 64 tokens (WMT)
  - entity_matching: 128 tokens (Beer)

Each dataset contains 1000 records (500 seen + 500 unseen).
"""

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from builders.common import (
    get_tokenizer,
    truncate_to_n_tokens,
    sample_balanced,
    write_jsonl,
    load_jsonl,
    filter_and_bucket_candidates,
)
from builders.from_pools import TASK_SERIALIZERS


# Task-specific optimal token lengths
TASK_TOKEN_LENGTHS = {
    "codegen": 256,
    "summarization": 128,
    "translation": 64,
    "entity_matching": 128,
}


def build_task_dataset(
    task_name: str,
    seen_items: list,
    unseen_items: list,
    serializer,
    out_dir: Path,
    tokenizer,
    target_per_class: int = 500,
    seed: int = 42,
):
    """Build dataset at the longest length that has enough samples."""

    print(f"\n{'='*60}")
    print(f"Building {task_name.upper()}")
    print(f"  Pool: {len(seen_items)} seen, {len(unseen_items)} unseen")
    print(f"{'='*60}")

    # Try lengths from longest to shortest
    for length in [256, 128, 64, 32]:
        print(f"\n  Trying length={length}...")

        # Filter candidates
        seen_candidates = filter_and_bucket_candidates(
            seen_items, serializer, tokenizer, length, label=1
        )
        unseen_candidates = filter_and_bucket_candidates(
            unseen_items, serializer, tokenizer, length, label=0
        )

        print(f"    Candidates: {len(seen_candidates)} seen, {len(unseen_candidates)} unseen")

        # Check if we have enough
        min_available = min(len(seen_candidates), len(unseen_candidates))

        if min_available >= target_per_class:
            # We have enough - build dataset
            print(f"    ✓ Using length={length} with {target_per_class} per class")

            dataset = sample_balanced(
                seen_candidates,
                unseen_candidates,
                samples_per_class=target_per_class,
                seed=seed + length,
            )

            output_path = out_dir / f"{task_name}_len{length}.jsonl"
            write_jsonl(dataset, output_path)

            print(f"    Written {len(dataset)} records to {output_path}")
            return output_path, length, target_per_class
        else:
            print(f"    ✗ Not enough (need {target_per_class}, have {min_available})")

    # If we reach here, use the maximum available samples at the longest viable length
    print(f"\n  Using maximum available samples...")

    # Check all lengths and find the one with most samples
    best_length = None
    best_count = 0
    all_candidates = {}

    for length in [256, 128, 64, 32]:
        seen_candidates = filter_and_bucket_candidates(
            seen_items, serializer, tokenizer, length, label=1
        )
        unseen_candidates = filter_and_bucket_candidates(
            unseen_items, serializer, tokenizer, length, label=0
        )

        min_available = min(len(seen_candidates), len(unseen_candidates))
        all_candidates[length] = (seen_candidates, unseen_candidates, min_available)

        print(f"    Length {length}: {min_available} per class available")

        # Prefer longest length that has at least 50 samples, but maximize sample count
        if min_available >= 50:
            if best_length is None or min_available > best_count:
                best_length = length
                best_count = min_available

    if best_length is not None:
        seen_candidates, unseen_candidates, actual_per_class = all_candidates[best_length]
        print(f"    ✓ Using length={best_length} with {actual_per_class} per class (max available)")

        dataset = sample_balanced(
            seen_candidates,
            unseen_candidates,
            samples_per_class=actual_per_class,
            seed=seed + best_length,
        )

        output_path = out_dir / f"{task_name}_len{best_length}.jsonl"
        write_jsonl(dataset, output_path)

        print(f"    Written {len(dataset)} records to {output_path}")
        return output_path, best_length, actual_per_class

    print(f"    ✗ Not enough data for {task_name}")
    return None, None, 0


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Build optimal temporal datasets at task-specific token lengths."
    )
    parser.add_argument("--out_dir", type=str, default="data/temporal_optimal")
    parser.add_argument("--raw_dir", type=str, default="data_raw")
    parser.add_argument("--target", type=int, default=500, help="Target samples per class (default: 500)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = get_tokenizer("gpt2")

    print("=" * 70)
    print("BUILDING OPTIMAL TEMPORAL DATASETS")
    print("=" * 70)
    print("\nTask Types and Token Lengths:")
    for task, length in TASK_TOKEN_LENGTHS.items():
        print(f"  - {task}: {length} tokens")
    print(f"\nEach dataset: {args.target * 2} records ({args.target} seen + {args.target} unseen)")

    results = []

    # 1. Code Generation (256 tokens)
    print("\n" + "="*70)
    print("[1/4] LOADING CODEGEN DATA - 256 tokens")
    print("="*70)
    seen_path = raw_dir / "codegen" / "seen.jsonl"
    unseen_path = raw_dir / "codegen" / "unseen.jsonl"

    if seen_path.exists() and unseen_path.exists():
        seen_items = load_jsonl(seen_path)
        unseen_items = load_jsonl(unseen_path)

        path, length, count = build_task_dataset(
            "codegen",
            seen_items,
            unseen_items,
            TASK_SERIALIZERS["codegen"],
            out_dir,
            tokenizer,
            target_per_class=args.target,
        )
        if path:
            results.append(("codegen", path, length, count))
    else:
        print("  Codegen pools not found, skipping...")

    # 2. Summarization (128 tokens)
    print("\n" + "="*70)
    print("[2/4] LOADING SUMMARIZATION DATA - 128 tokens")
    print("="*70)
    seen_path = raw_dir / "summarization_temporal" / "seen_2019.jsonl"
    unseen_path = raw_dir / "summarization_temporal" / "unseen_2024.jsonl"

    if seen_path.exists() and unseen_path.exists():
        seen_items = load_jsonl(seen_path)
        unseen_items = load_jsonl(unseen_path)

        path, length, count = build_task_dataset(
            "summarization",
            seen_items,
            unseen_items,
            TASK_SERIALIZERS["summarization"],
            out_dir,
            tokenizer,
            target_per_class=args.target,
        )
        if path:
            results.append(("summarization", path, length, count))
    else:
        print("  Summarization pools not found, skipping...")

    # 3. Translation (64 tokens)
    print("\n" + "="*70)
    print("[3/4] LOADING TRANSLATION DATA - 64 tokens")
    print("="*70)
    seen_path = raw_dir / "translation" / "seen.jsonl"
    unseen_path = raw_dir / "translation" / "unseen.jsonl"

    if seen_path.exists() and unseen_path.exists():
        seen_items = load_jsonl(seen_path)
        unseen_items = load_jsonl(unseen_path)

        path, length, count = build_task_dataset(
            "translation",
            seen_items,
            unseen_items,
            TASK_SERIALIZERS["translation"],
            out_dir,
            tokenizer,
            target_per_class=args.target,
        )
        if path:
            results.append(("translation", path, length, count))
    else:
        print("  Translation pools not found, skipping...")

    # 4. Entity Matching (128 tokens)
    print("\n" + "="*70)
    print("[4/4] BUILDING ENTITY MATCHING - 128 tokens")
    print("="*70)
    try:
        from builders.entity_matching_beer import build_entity_matching

        em_paths = build_entity_matching(
            out_dir=out_dir,
            raw_dir=raw_dir,
            tokenizer_name="gpt2",
            buckets=[TASK_TOKEN_LENGTHS["entity_matching"]],
            samples_per_class=args.target,
            seed=42,
        )

        if em_paths:
            kept_path = em_paths[0]
            length = int(kept_path.stem.split("len")[1])

            # Count records
            with open(kept_path) as f:
                count = sum(1 for _ in f) // 2

            results.append(("entity_matching", kept_path, length, count))
            print(f"  Created {kept_path}")
    except Exception as e:
        print(f"  Entity matching failed: {e}")

    # Summary
    print("\n" + "="*70)
    print("BUILD SUMMARY")
    print("="*70)

    print(f"\n{'Task':<20} {'File':<40} {'Length':<10} {'Per Class':<10}")
    print("-" * 80)

    for task, path, length, count in results:
        print(f"{task:<20} {path.name:<40} {length:<10} {count:<10}")

    print(f"\nTotal: {len(results)} datasets in {out_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
