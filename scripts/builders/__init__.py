"""
Dataset builders for custom task types.

This package provides utilities for building membership inference datasets
for various task types including:
- Code generation (Stack Overflow)
- Summarization (CC-News)
- Translation (WMT)
- Entity matching (Beer dataset)
"""

from .common import (
    truncate_to_n_tokens,
    sample_balanced,
    write_jsonl,
    get_tokenizer,
    LENGTH_BUCKETS,
    SAMPLES_PER_CLASS,
)
from .from_pools import build_from_pools
from .entity_matching_beer import build_entity_matching

__all__ = [
    "truncate_to_n_tokens",
    "sample_balanced",
    "write_jsonl",
    "get_tokenizer",
    "LENGTH_BUCKETS",
    "SAMPLES_PER_CLASS",
    "build_from_pools",
    "build_entity_matching",
]
