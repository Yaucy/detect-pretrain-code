"""
Common utilities for dataset building.

Provides token bucketing, truncation, sampling, and JSONL writing utilities.
"""

import json
import random
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path


# Default length buckets (task-specific lengths are used in practice)
LENGTH_BUCKETS = [64, 128, 256]

# Number of samples per class (seen/unseen) per dataset
# Each dataset has 1000 total records: 500 seen + 500 unseen
SAMPLES_PER_CLASS = 500

# Default tokenizer model for bucketing
# Use GPT-2 as default since Llama-2 is gated and requires authentication
DEFAULT_TOKENIZER = "gpt2"


_tokenizer_cache = {}


def get_tokenizer(model_name: str = DEFAULT_TOKENIZER):
    """
    Get or create a tokenizer instance with caching.

    Args:
        model_name: HuggingFace model name for tokenizer

    Returns:
        AutoTokenizer instance
    """
    if model_name not in _tokenizer_cache:
        from transformers import AutoTokenizer
        _tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(model_name)
    return _tokenizer_cache[model_name]


def truncate_to_n_tokens(
    text: str,
    tokenizer,
    n: int,
    max_attempts: int = 5
) -> Optional[str]:
    """
    Truncate text to exactly n tokens.

    Args:
        text: Input text string
        tokenizer: HuggingFace tokenizer instance
        n: Target number of tokens
        max_attempts: Maximum adjustment attempts for round-trip issues

    Returns:
        Truncated text string with exactly n tokens, or None if text is too short
    """
    # Tokenize without adding special tokens
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    # Reject if text is too short
    if len(token_ids) < n:
        return None

    # Try to get exactly n tokens after round-trip
    for attempt in range(max_attempts):
        # Truncate to target length (may need to overshoot and trim)
        target_len = n + attempt
        if target_len > len(token_ids):
            return None  # Not enough tokens to compensate

        truncated_ids = token_ids[:target_len]
        truncated_text = tokenizer.decode(truncated_ids)

        # Verify round-trip gives exactly n tokens
        verified_ids = tokenizer.encode(truncated_text, add_special_tokens=False)

        if len(verified_ids) == n:
            return truncated_text
        elif len(verified_ids) > n:
            # Trim from the end until we get exactly n
            while len(verified_ids) > n:
                verified_ids = verified_ids[:-1]
            trimmed_text = tokenizer.decode(verified_ids)
            # Final verification
            final_ids = tokenizer.encode(trimmed_text, add_special_tokens=False)
            if len(final_ids) == n:
                return trimmed_text

    return None  # Could not get exactly n tokens


def filter_and_bucket_candidates(
    items: List[Dict[str, Any]],
    serializer,
    tokenizer,
    bucket_length: int,
    label: int
) -> List[Dict[str, Any]]:
    """
    Filter items that can fit in a bucket and serialize them.

    Args:
        items: List of raw data items
        serializer: Function to serialize item to input string
        tokenizer: HuggingFace tokenizer for bucketing
        bucket_length: Target token length
        label: Membership label (0 or 1)

    Returns:
        List of {"input": ..., "label": ...} dicts that fit the bucket (deduplicated)
    """
    candidates = []
    seen_inputs = set()

    for item in items:
        try:
            serialized = serializer(item)
        except (KeyError, TypeError, ValueError):
            # Skip items that can't be serialized
            continue

        truncated = truncate_to_n_tokens(serialized, tokenizer, bucket_length)

        if truncated is not None:
            # Deduplicate by input text
            if truncated not in seen_inputs:
                seen_inputs.add(truncated)
                candidates.append({
                    "input": truncated,
                    "label": label
                })

    return candidates


def sample_balanced(
    seen_candidates: List[Dict[str, Any]],
    unseen_candidates: List[Dict[str, Any]],
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = 1337
) -> List[Dict[str, Any]]:
    """
    Sample balanced dataset from seen and unseen candidates.

    Args:
        seen_candidates: List of seen (label=1) candidates
        unseen_candidates: List of unseen (label=0) candidates
        samples_per_class: Number of samples to draw per class
        seed: Random seed for reproducibility

    Returns:
        Balanced list of samples (samples_per_class * 2 items)

    Raises:
        ValueError: If not enough candidates in either class
    """
    if len(seen_candidates) < samples_per_class:
        raise ValueError(
            f"Not enough seen candidates: need {samples_per_class}, "
            f"have {len(seen_candidates)}"
        )

    if len(unseen_candidates) < samples_per_class:
        raise ValueError(
            f"Not enough unseen candidates: need {samples_per_class}, "
            f"have {len(unseen_candidates)}"
        )

    rng = random.Random(seed)

    # Sample from each class
    seen_sample = rng.sample(seen_candidates, samples_per_class)
    unseen_sample = rng.sample(unseen_candidates, samples_per_class)

    # Combine and shuffle
    combined = seen_sample + unseen_sample
    rng.shuffle(combined)

    return combined


def write_jsonl(
    data: List[Dict[str, Any]],
    output_path: Path,
    ensure_ascii: bool = False
) -> None:
    """
    Write data to JSONL file.

    Args:
        data: List of dictionaries to write
        output_path: Path to output file
        ensure_ascii: Whether to escape non-ASCII characters
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            line = json.dumps(item, ensure_ascii=ensure_ascii)
            f.write(line + '\n')


def load_jsonl(input_path: Path) -> List[Dict[str, Any]]:
    """
    Load data from JSONL file.

    Args:
        input_path: Path to input file

    Returns:
        List of dictionaries
    """
    data = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def build_all_buckets(
    seen_items: List[Dict[str, Any]],
    unseen_items: List[Dict[str, Any]],
    serializer,
    task_name: str,
    out_dir: Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    buckets: List[int] = None,
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = 1337
) -> List[Path]:
    """
    Build datasets for all length buckets.

    Args:
        seen_items: Raw seen (label=1) items
        unseen_items: Raw unseen (label=0) items
        serializer: Function to serialize items to input strings
        task_name: Name of the task (used in output filename)
        out_dir: Output directory
        tokenizer_name: HuggingFace model name for tokenizer
        buckets: List of bucket lengths (default: [64, 128, 256])
        samples_per_class: Number of samples per class per bucket
        seed: Random seed for reproducibility

    Returns:
        List of paths to generated JSONL files
    """
    if buckets is None:
        buckets = LENGTH_BUCKETS

    tokenizer = get_tokenizer(tokenizer_name)
    out_dir = Path(out_dir)
    output_paths = []

    for bucket_len in buckets:
        print(f"Building {task_name} bucket len={bucket_len}...")

        # Filter and serialize candidates for this bucket
        seen_candidates = filter_and_bucket_candidates(
            seen_items, serializer, tokenizer, bucket_len, label=1
        )
        unseen_candidates = filter_and_bucket_candidates(
            unseen_items, serializer, tokenizer, bucket_len, label=0
        )

        print(f"  Seen candidates: {len(seen_candidates)}")
        print(f"  Unseen candidates: {len(unseen_candidates)}")

        # Sample balanced dataset
        # Use different seed offset for each bucket for variety
        bucket_seed = seed + bucket_len
        dataset = sample_balanced(
            seen_candidates,
            unseen_candidates,
            samples_per_class=samples_per_class,
            seed=bucket_seed
        )

        # Write output
        output_path = out_dir / f"{task_name}_len{bucket_len}.jsonl"
        write_jsonl(dataset, output_path)
        output_paths.append(output_path)

        print(f"  Written {len(dataset)} records to {output_path}")

    return output_paths


def verify_dataset(path: Path, tokenizer_name: str = DEFAULT_TOKENIZER) -> Tuple[bool, str]:
    """
    Verify a generated dataset meets all requirements.

    Args:
        path: Path to JSONL file
        tokenizer_name: Tokenizer to use for verification

    Returns:
        Tuple of (success, message)
    """
    tokenizer = get_tokenizer(tokenizer_name)

    # Extract expected length from filename
    filename = path.name
    expected_len = None
    for bucket in LENGTH_BUCKETS:
        if f"_len{bucket}.jsonl" in filename:
            expected_len = bucket
            break

    if expected_len is None:
        return False, f"Could not determine expected length from filename: {filename}"

    data = load_jsonl(path)

    # Check total count
    if len(data) != SAMPLES_PER_CLASS * 2:
        return False, f"Expected {SAMPLES_PER_CLASS * 2} records, got {len(data)}"

    # Check keys and labels
    seen_count = 0
    unseen_count = 0

    for i, item in enumerate(data):
        # Check keys
        if set(item.keys()) != {"input", "label"}:
            return False, f"Record {i} has invalid keys: {item.keys()}"

        # Check label
        if item["label"] not in (0, 1):
            return False, f"Record {i} has invalid label: {item['label']}"

        if item["label"] == 1:
            seen_count += 1
        else:
            unseen_count += 1

        # Check token length
        token_ids = tokenizer.encode(item["input"], add_special_tokens=False)
        if len(token_ids) != expected_len:
            return False, (
                f"Record {i} has {len(token_ids)} tokens, "
                f"expected {expected_len}"
            )

    # Check balance
    if seen_count != SAMPLES_PER_CLASS:
        return False, f"Expected {SAMPLES_PER_CLASS} seen, got {seen_count}"

    if unseen_count != SAMPLES_PER_CLASS:
        return False, f"Expected {SAMPLES_PER_CLASS} unseen, got {unseen_count}"

    return True, f"Verified: {len(data)} records, balanced {seen_count}/{unseen_count}"
