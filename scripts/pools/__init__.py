"""
Automatic pool builders for zero-manual-prep dataset generation.

Each builder fetches data from public sources and creates seen/unseen
pool JSONL files that can be consumed by the from_pools builder.
"""

from .stackexchange_pools import build_stackexchange_codegen_pools, build_stackexchange_cot_pools
from .ccnews_summarization_pools import build_ccnews_summarization_pools
from .wmt_translation_pools import build_wmt_translation_pools
from .beer_entity_matching_pools import build_beer_entity_matching_pools

__all__ = [
    "build_stackexchange_codegen_pools",
    "build_stackexchange_cot_pools",
    "build_ccnews_summarization_pools",
    "build_wmt_translation_pools",
    "build_beer_entity_matching_pools",
]
