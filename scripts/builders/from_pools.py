"""
Generic builder for tasks that read from seen/unseen pool JSONL files.

Supports: codegen, summarization, translation
"""

from typing import Dict, Any, List, Callable
from pathlib import Path

from .common import (
    load_jsonl,
    build_all_buckets,
    DEFAULT_TOKENIZER,
    LENGTH_BUCKETS,
    SAMPLES_PER_CLASS,
)


# ============================================================================
# Serialization Templates
# ============================================================================

def serialize_codegen(item: Dict[str, Any]) -> str:
    """
    Serialize a code generation item.

    Supports two formats:
    - {"spec": "...", "signature": "...", "body": "..."}
    - {"prompt": "...", "solution": "..."} (fallback)
    """
    # Try primary format
    if "spec" in item and "signature" in item and "body" in item:
        spec = item["spec"]
        signature = item["signature"]
        body = item["body"]
    # Fallback format
    elif "prompt" in item and "solution" in item:
        spec = item["prompt"]
        signature = ""
        body = item["solution"]
    else:
        raise KeyError("Missing required fields for codegen serialization")

    # Concatenate spec, signature (if present), and body
    parts = [spec]
    if signature:
        parts.append(signature)
    parts.append(body)
    return "\n".join(parts)


def serialize_summarization(item: Dict[str, Any]) -> str:
    """
    Serialize a summarization item.

    Supports two formats:
    - {"article": "...", "summary": "..."}
    - {"text": "..."} (fallback: generates lead-3 summary)

    Returns only the summary portion (lead-3 sentences with optional title).
    """
    if "article" in item and "summary" in item:
        summary = item["summary"]
    elif "text" in item:
        article = item["text"]
        # Generate deterministic lead-3 summary
        sentences = article.replace('\n', ' ').split('. ')
        lead_3 = '. '.join(sentences[:3])
        if not lead_3.endswith('.'):
            lead_3 += '.'
        summary = lead_3
    else:
        raise KeyError("Missing required fields for summarization serialization")

    return summary



def serialize_translation(item: Dict[str, Any]) -> str:
    """
    Serialize a translation item.

    Required fields: {"source": "...", "target": "..."}
    """
    if "source" not in item or "target" not in item:
        raise KeyError("Missing required fields for translation serialization")

    source = item["source"]
    target = item["target"]

    return f"{source}\n{target}"


# ============================================================================
# Serializer Registry
# ============================================================================

TASK_SERIALIZERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "codegen": serialize_codegen,
    "summarization": serialize_summarization,
    "translation": serialize_translation,
}


# ============================================================================
# Builder Function
# ============================================================================

def build_from_pools(
    task: str,
    seen_jsonl: Path,
    unseen_jsonl: Path,
    out_dir: Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    buckets: List[int] = None,
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = 1337
) -> List[Path]:
    """
    Build datasets for a task from seen/unseen pool files.

    Args:
        task: Task type (codegen, summarization, translation, cot)
        seen_jsonl: Path to seen pool JSONL file
        unseen_jsonl: Path to unseen pool JSONL file
        out_dir: Output directory
        tokenizer_name: HuggingFace model name for tokenizer
        buckets: List of bucket lengths (default: [64, 128, 256])
        samples_per_class: Number of samples per class per bucket
        seed: Random seed for reproducibility

    Returns:
        List of paths to generated JSONL files
    """
    if task not in TASK_SERIALIZERS:
        raise ValueError(
            f"Unknown task: {task}. "
            f"Available: {list(TASK_SERIALIZERS.keys())}"
        )

    if buckets is None:
        buckets = LENGTH_BUCKETS

    serializer = TASK_SERIALIZERS[task]

    # Load pools
    print(f"Loading seen pool from {seen_jsonl}...")
    seen_items = load_jsonl(Path(seen_jsonl))
    print(f"  Loaded {len(seen_items)} seen items")

    print(f"Loading unseen pool from {unseen_jsonl}...")
    unseen_items = load_jsonl(Path(unseen_jsonl))
    print(f"  Loaded {len(unseen_items)} unseen items")

    # Build all buckets
    return build_all_buckets(
        seen_items=seen_items,
        unseen_items=unseen_items,
        serializer=serializer,
        task_name=task,
        out_dir=out_dir,
        tokenizer_name=tokenizer_name,
        buckets=buckets,
        samples_per_class=samples_per_class,
        seed=seed
    )
