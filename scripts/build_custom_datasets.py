#!/usr/bin/env python3
"""
CLI orchestrator for building custom membership inference datasets.

Supports four task types:
- codegen: Code Generation (Stack Overflow) - 256 tokens
- summarization: Text Summarization (CC-News) - 128 tokens
- translation: EN-DE Translation (WMT) - 64 tokens
- entity_matching: Entity Matching (Beer dataset) - 128 tokens

Each dataset contains 1000 records: 500 seen + 500 unseen.

Usage:
    python scripts/build_custom_datasets.py entity_matching --out_dir data/custom --raw_dir data_raw
    python scripts/build_custom_datasets.py from_pools --task codegen --seen_jsonl ... --unseen_jsonl ... --out_dir data/custom
    python scripts/build_custom_datasets.py auto_all --out_dir data/custom --raw_dir data_raw
"""

import argparse
import sys
from pathlib import Path

# Add scripts directory to path for imports
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from builders.common import (
    DEFAULT_TOKENIZER,
    LENGTH_BUCKETS,
    SAMPLES_PER_CLASS,
    verify_dataset,
)
from builders.from_pools import build_from_pools, TASK_SERIALIZERS
from builders.entity_matching_beer import build_entity_matching


# Task-specific optimal token lengths (based on temporal_optimal datasets)
TASK_TOKEN_LENGTHS = {
    "codegen": 256,
    "summarization": 128,
    "translation": 64,
    "entity_matching": 128,
}


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        description="Build custom membership inference datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Zero-manual-prep: build ALL task types automatically
  python scripts/build_custom_datasets.py auto_all \\
      --out_dir data/custom \\
      --raw_dir data_raw

  # Build entity matching with auto-download/generation
  python scripts/build_custom_datasets.py entity_matching \\
      --out_dir data/custom \\
      --raw_dir data_raw

  # Build codegen dataset from pools
  python scripts/build_custom_datasets.py from_pools \\
      --task codegen \\
      --seen_jsonl data/pools/codegen_seen.jsonl \\
      --unseen_jsonl data/pools/codegen_unseen.jsonl \\
      --out_dir data/custom

  # Verify a generated dataset
  python scripts/build_custom_datasets.py verify \\
      --file data/custom/codegen_len256.jsonl

Task Types and Token Lengths:
  - codegen: 256 tokens (Stack Overflow Q&A)
  - summarization: 128 tokens (CC-News articles)
  - translation: 64 tokens (WMT EN-DE pairs)
  - entity_matching: 128 tokens (Beer product matching)

Each dataset contains 1000 records (500 seen + 500 unseen).
"""
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Common arguments for all builders
    common_args = argparse.ArgumentParser(add_help=False)
    common_args.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for generated datasets"
    )
    common_args.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"Tokenizer model name for bucketing (default: {DEFAULT_TOKENIZER})"
    )
    common_args.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)"
    )
    common_args.add_argument(
        "--samples_per_class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help=f"Number of samples per class per bucket (default: {SAMPLES_PER_CLASS})"
    )
    common_args.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=LENGTH_BUCKETS,
        help=f"Token length buckets (default: {LENGTH_BUCKETS})"
    )

    # Auto-all command (zero-manual-prep)
    auto_parser = subparsers.add_parser(
        "auto_all",
        parents=[common_args],
        help="Build ALL task types automatically (zero-manual-prep)"
    )
    auto_parser.add_argument(
        "--raw_dir",
        type=str,
        default="data_raw",
        help="Directory for raw/intermediate data (default: data_raw)"
    )
    auto_parser.add_argument(
        "--per_class_per_bucket",
        type=int,
        default=SAMPLES_PER_CLASS,
        help=f"Alias for --samples_per_class (default: {SAMPLES_PER_CLASS})"
    )
    auto_parser.add_argument(
        "--skip_stackexchange",
        action="store_true",
        help="Skip codegen (Stack Exchange API) build"
    )
    auto_parser.add_argument(
        "--skip_ccnews",
        action="store_true",
        help="Skip summarization (CC-News) build"
    )
    auto_parser.add_argument(
        "--skip_wmt",
        action="store_true",
        help="Skip translation (WMT) build"
    )

    # Entity matching command (updated for zero-prep)
    em_parser = subparsers.add_parser(
        "entity_matching",
        parents=[common_args],
        help="Build Entity Matching dataset from Beer data"
    )
    em_parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Directory for auto-download/generation (enables zero-prep mode)"
    )
    em_parser.add_argument(
        "--pairs_csv",
        type=str,
        default=None,
        help="Path to Magellan beer pairs CSV (optional if raw_dir provided)"
    )
    em_parser.add_argument(
        "--tableA_csv",
        type=str,
        default=None,
        help="Path to Magellan beer table A CSV (optional if raw_dir provided)"
    )
    em_parser.add_argument(
        "--tableB_csv",
        type=str,
        default=None,
        help="Path to Magellan beer table B CSV (optional if raw_dir provided)"
    )
    em_parser.add_argument(
        "--manual_jsonl",
        type=str,
        default=None,
        help="Path to unseen JSONL (optional if raw_dir provided)"
    )

    # From pools command
    pools_parser = subparsers.add_parser(
        "from_pools",
        parents=[common_args],
        help="Build dataset from seen/unseen pool files"
    )
    pools_parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list(TASK_SERIALIZERS.keys()),
        help=f"Task type: {list(TASK_SERIALIZERS.keys())}"
    )
    pools_parser.add_argument(
        "--seen_jsonl",
        type=str,
        required=True,
        help="Path to seen pool JSONL file"
    )
    pools_parser.add_argument(
        "--unseen_jsonl",
        type=str,
        required=True,
        help="Path to unseen pool JSONL file"
    )

    # Verify command
    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify a generated dataset"
    )
    verify_parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to JSONL file to verify"
    )
    verify_parser.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"Tokenizer model name for verification (default: {DEFAULT_TOKENIZER})"
    )

    return parser


def cmd_entity_matching(args):
    """Handle entity_matching command."""
    print("=" * 60)
    print("Building Entity Matching dataset")
    print("=" * 60)

    # Determine mode: zero-prep or explicit paths
    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    pairs_csv = Path(args.pairs_csv) if args.pairs_csv else None
    tableA_csv = Path(args.tableA_csv) if args.tableA_csv else None
    tableB_csv = Path(args.tableB_csv) if args.tableB_csv else None
    manual_jsonl = Path(args.manual_jsonl) if args.manual_jsonl else None

    if raw_dir is None and (pairs_csv is None or tableA_csv is None or tableB_csv is None or manual_jsonl is None):
        print("ERROR: Must provide either --raw_dir (for zero-prep) or all explicit paths")
        return 1

    output_paths = build_entity_matching(
        out_dir=Path(args.out_dir),
        raw_dir=raw_dir,
        pairs_csv=pairs_csv,
        tableA_csv=tableA_csv,
        tableB_csv=tableB_csv,
        manual_jsonl=manual_jsonl,
        tokenizer_name=args.tokenizer,
        buckets=args.buckets,
        samples_per_class=args.samples_per_class,
        seed=args.seed
    )

    print("\n" + "=" * 60)
    print("Generated files:")
    for path in output_paths:
        print(f"  {path}")
    print("=" * 60)

    return 0


def cmd_from_pools(args):
    """Handle from_pools command."""
    print("=" * 60)
    print(f"Building {args.task} dataset from pools")
    print("=" * 60)

    output_paths = build_from_pools(
        task=args.task,
        seen_jsonl=Path(args.seen_jsonl),
        unseen_jsonl=Path(args.unseen_jsonl),
        out_dir=Path(args.out_dir),
        tokenizer_name=args.tokenizer,
        buckets=args.buckets,
        samples_per_class=args.samples_per_class,
        seed=args.seed
    )

    print("\n" + "=" * 60)
    print("Generated files:")
    for path in output_paths:
        print(f"  {path}")
    print("=" * 60)

    return 0


def cmd_verify(args):
    """Handle verify command."""
    print("=" * 60)
    print(f"Verifying dataset: {args.file}")
    print("=" * 60)

    success, message = verify_dataset(
        path=Path(args.file),
        tokenizer_name=args.tokenizer
    )

    if success:
        print(f"SUCCESS: {message}")
        return 0
    else:
        print(f"FAILED: {message}")
        return 1


def cmd_auto_all(args):
    """Handle auto_all command - zero-manual-prep build of all tasks."""
    print("=" * 60)
    print("ZERO-MANUAL-PREP: Building ALL task types automatically")
    print("=" * 60)
    print("\nTask Types:")
    print("  - codegen: 256 tokens (Stack Overflow)")
    print("  - summarization: 128 tokens (CC-News)")
    print("  - translation: 64 tokens (WMT)")
    print("  - entity_matching: 128 tokens (Beer)")
    print(f"\nEach dataset: 1000 records (500 seen + 500 unseen)")

    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Use per_class_per_bucket if provided, else samples_per_class
    samples_per_class = args.per_class_per_bucket if hasattr(args, 'per_class_per_bucket') else args.samples_per_class

    all_output_paths = []

    # ========================================
    # 1. Codegen (Stack Exchange) - 256 tokens
    # ========================================
    if not args.skip_stackexchange:
        print("\n" + "=" * 60)
        print("[1/4] Building Codegen (Stack Overflow) - 256 tokens")
        print("=" * 60)
        try:
            from pools.stackexchange_pools import build_stackexchange_codegen_pools

            seen_path, unseen_path = build_stackexchange_codegen_pools(
                raw_dir=raw_dir,
                target_count=2000,
                force=False
            )

            codegen_paths = build_from_pools(
                task="codegen",
                seen_jsonl=seen_path,
                unseen_jsonl=unseen_path,
                out_dir=out_dir,
                tokenizer_name=args.tokenizer,
                buckets=[TASK_TOKEN_LENGTHS["codegen"]],
                samples_per_class=samples_per_class,
                seed=args.seed
            )
            all_output_paths.extend(codegen_paths)
            print(f"  SUCCESS: Generated {len(codegen_paths)} files")
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print("\n[1/4] Skipping Codegen (--skip_stackexchange)")

    # ========================================
    # 2. Summarization (CC-News) - 128 tokens
    # ========================================
    if not args.skip_ccnews:
        print("\n" + "=" * 60)
        print("[2/4] Building Summarization (CC-News) - 128 tokens")
        print("=" * 60)
        try:
            from pools.ccnews_summarization_pools import build_ccnews_summarization_pools

            seen_path, unseen_path = build_ccnews_summarization_pools(
                raw_dir=raw_dir,
                target_count=3000,
                force=False
            )

            summ_paths = build_from_pools(
                task="summarization",
                seen_jsonl=seen_path,
                unseen_jsonl=unseen_path,
                out_dir=out_dir,
                tokenizer_name=args.tokenizer,
                buckets=[TASK_TOKEN_LENGTHS["summarization"]],
                samples_per_class=samples_per_class,
                seed=args.seed
            )
            all_output_paths.extend(summ_paths)
            print(f"  SUCCESS: Generated {len(summ_paths)} files")
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print("\n[2/4] Skipping Summarization (--skip_ccnews)")

    # ========================================
    # 3. Translation (WMT) - 64 tokens
    # ========================================
    if not args.skip_wmt:
        print("\n" + "=" * 60)
        print("[3/4] Building Translation (WMT) - 64 tokens")
        print("=" * 60)
        try:
            from pools.wmt_translation_pools import build_wmt_translation_pools

            seen_path, unseen_path = build_wmt_translation_pools(
                raw_dir=raw_dir,
                target_count=3000,
                force=False
            )

            trans_paths = build_from_pools(
                task="translation",
                seen_jsonl=seen_path,
                unseen_jsonl=unseen_path,
                out_dir=out_dir,
                tokenizer_name=args.tokenizer,
                buckets=[TASK_TOKEN_LENGTHS["translation"]],
                samples_per_class=samples_per_class,
                seed=args.seed
            )
            all_output_paths.extend(trans_paths)
            print(f"  SUCCESS: Generated {len(trans_paths)} files")
        except Exception as e:
            print(f"  ERROR: {e}")
    else:
        print("\n[3/4] Skipping Translation (--skip_wmt)")

    # ========================================
    # 4. Entity Matching (Beer) - 128 tokens
    # ========================================
    print("\n" + "=" * 60)
    print("[4/4] Building Entity Matching (Beer) - 128 tokens")
    print("=" * 60)
    try:
        em_paths = build_entity_matching(
            out_dir=out_dir,
            raw_dir=raw_dir,
            tokenizer_name=args.tokenizer,
            buckets=[TASK_TOKEN_LENGTHS["entity_matching"]],
            samples_per_class=samples_per_class,
            seed=args.seed
        )
        all_output_paths.extend(em_paths)
        print(f"  SUCCESS: Generated {len(em_paths)} files")
    except Exception as e:
        print(f"  ERROR: {e}")

    # ========================================
    # Summary
    # ========================================
    print("\n" + "=" * 60)
    print("BUILD COMPLETE")
    print("=" * 60)
    print(f"Generated {len(all_output_paths)} total files in {out_dir}")
    print("\nFiles:")
    for path in sorted(all_output_paths):
        print(f"  {path}")

    return 0


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "entity_matching":
        return cmd_entity_matching(args)
    elif args.command == "from_pools":
        return cmd_from_pools(args)
    elif args.command == "verify":
        return cmd_verify(args)
    elif args.command == "auto_all":
        return cmd_auto_all(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
