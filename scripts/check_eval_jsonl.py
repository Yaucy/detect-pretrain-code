#!/usr/bin/env python3
"""
Verification script for generated evaluation JSONL files.

Checks that each file meets the required format:
- Exactly 500 lines (250 label=1 + 250 label=0)
- Each line has exactly keys {"input", "label"}
- All labels are 0 or 1
- (Optional) Token lengths match the bucket size

Usage:
    python scripts/check_eval_jsonl.py --dir data/custom
    python scripts/check_eval_jsonl.py --dir data/custom --tokenizer meta-llama/Llama-2-7b-hf --buckets 64 128 256
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple, Optional


def get_bucket_from_filename(filename: str) -> Optional[int]:
    """Extract bucket size from filename like 'ntp_len128.jsonl'."""
    import re
    match = re.search(r'_len(\d+)\.jsonl$', filename)
    if match:
        return int(match.group(1))
    return None


def check_file(
    filepath: Path,
    expected_total: int = 500,
    expected_per_class: int = 250,
    check_tokens: bool = False,
    tokenizer=None,
    expected_bucket: Optional[int] = None
) -> Tuple[bool, List[str]]:
    """
    Check a single JSONL file for validity.

    Returns:
        Tuple of (success, list of error messages)
    """
    errors = []

    if not filepath.exists():
        return False, [f"File does not exist: {filepath}"]

    # Read all lines
    lines = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                lines.append((i, data))
            except json.JSONDecodeError as e:
                errors.append(f"Line {i}: Invalid JSON - {e}")

    # Check line count
    if len(lines) != expected_total:
        errors.append(f"Expected {expected_total} lines, got {len(lines)}")

    # Check each record
    label_counts = {0: 0, 1: 0}

    for line_num, data in lines:
        # Check keys
        keys = set(data.keys())
        if keys != {"input", "label"}:
            errors.append(f"Line {line_num}: Invalid keys {keys}, expected {{'input', 'label'}}")
            continue

        # Check label
        label = data.get("label")
        if label not in (0, 1):
            errors.append(f"Line {line_num}: Invalid label {label}, expected 0 or 1")
        else:
            label_counts[label] += 1

        # Check token length if requested
        if check_tokens and tokenizer is not None and expected_bucket is not None:
            input_text = data.get("input", "")
            token_ids = tokenizer.encode(input_text, add_special_tokens=False)
            if len(token_ids) != expected_bucket:
                errors.append(
                    f"Line {line_num}: Token length {len(token_ids)} != expected {expected_bucket}"
                )

    # Check label balance
    if label_counts[0] != expected_per_class:
        errors.append(f"Expected {expected_per_class} label=0, got {label_counts[0]}")
    if label_counts[1] != expected_per_class:
        errors.append(f"Expected {expected_per_class} label=1, got {label_counts[1]}")

    return len(errors) == 0, errors


def check_directory(
    directory: Path,
    tokenizer_name: Optional[str] = None,
    buckets: List[int] = None,
    expected_per_class: int = 250
) -> Tuple[int, int]:
    """
    Check all JSONL files in a directory.

    Returns:
        Tuple of (passed_count, failed_count)
    """
    if buckets is None:
        buckets = [64, 128, 256]

    # Load tokenizer if checking tokens
    tokenizer = None
    if tokenizer_name:
        from transformers import AutoTokenizer
        print(f"Loading tokenizer: {tokenizer_name}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Find all JSONL files
    jsonl_files = list(directory.glob("*.jsonl"))

    if not jsonl_files:
        print(f"No JSONL files found in {directory}")
        return 0, 0

    print(f"\nChecking {len(jsonl_files)} files in {directory}\n")
    print("-" * 70)

    passed = 0
    failed = 0

    for filepath in sorted(jsonl_files):
        # Get expected bucket from filename
        expected_bucket = get_bucket_from_filename(filepath.name)

        # Determine if we should check tokens
        check_tokens = tokenizer is not None and expected_bucket in buckets

        # Check the file
        success, errors = check_file(
            filepath=filepath,
            expected_total=expected_per_class * 2,
            expected_per_class=expected_per_class,
            check_tokens=check_tokens,
            tokenizer=tokenizer,
            expected_bucket=expected_bucket
        )

        if success:
            status = "PASS"
            passed += 1
        else:
            status = "FAIL"
            failed += 1

        print(f"[{status}] {filepath.name}")

        if errors:
            for err in errors[:5]:  # Limit to first 5 errors per file
                print(f"       {err}")
            if len(errors) > 5:
                print(f"       ... and {len(errors) - 5} more errors")

    print("-" * 70)
    print(f"\nSummary: {passed} passed, {failed} failed out of {len(jsonl_files)} files")

    return passed, failed


def main():
    parser = argparse.ArgumentParser(
        description="Verify evaluation JSONL files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Check all files in a directory
  python scripts/check_eval_jsonl.py --dir data/custom

  # Check with token length verification
  python scripts/check_eval_jsonl.py --dir data/custom --tokenizer meta-llama/Llama-2-7b-hf

  # Check specific buckets
  python scripts/check_eval_jsonl.py --dir data/custom --buckets 64 128 256
"""
    )

    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="Directory containing JSONL files to check"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer for verifying token lengths (optional)"
    )
    parser.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=[64, 128, 256],
        help="Expected bucket sizes (default: 64 128 256)"
    )
    parser.add_argument(
        "--per_class",
        type=int,
        default=250,
        help="Expected samples per class (default: 250)"
    )

    args = parser.parse_args()

    directory = Path(args.dir)
    if not directory.exists():
        print(f"ERROR: Directory does not exist: {directory}")
        return 1

    passed, failed = check_directory(
        directory=directory,
        tokenizer_name=args.tokenizer,
        buckets=args.buckets,
        expected_per_class=args.per_class
    )

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
