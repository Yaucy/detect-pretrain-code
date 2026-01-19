# Data Construction Methodology

This document provides detailed documentation of the data construction methodology, data specifications, and computing requirements for the membership inference dataset generation system.

---

## Table of Contents

1. [Overview](#overview)
2. [Data Construction Methodology](#data-construction-methodology)
3. [Data Specifications](#data-specifications)
4. [Computing Requirements](#computing-requirements)
5. [Task-Specific Details](#task-specific-details)
6. [Quality Assurance](#quality-assurance)

---

## Overview

This system constructs membership inference datasets for detecting whether specific data was used in pre-training large language models (LLMs). It supports four distinct task types with automated "zero-manual-prep" dataset building from public sources.

### Supported Task Types

| Task | Description | Data Source | Token Length |
|------|-------------|-------------|--------------|
| **Codegen** | Code Generation | Stack Overflow Q&A | 256 |
| **Summarization** | Text Summarization | CC-News articles | 128 |
| **Translation** | EN-DE Translation | WMT parallel corpora | 64 |
| **Entity Matching** | Beer product matching | DeepMatcher dataset | 128 |

### Dataset Size

Each dataset contains **1000 records**:
- 500 seen (label=1)
- 500 unseen (label=0)

### Directory Structure

```
scripts/
├── build_custom_datasets.py          # Main CLI orchestrator
├── build_optimal_datasets.py         # Build at optimal lengths
├── build_temporal_datasets.py        # Build with temporal splits
├── check_eval_jsonl.py               # Verification utility
├── run_temporal_evaluation.py        # Evaluation runner
├── builders/                         # Dataset builders
│   ├── common.py                     # Shared utilities
│   ├── from_pools.py                 # Generic pool builder
│   └── entity_matching_beer.py       # Entity matching builder
└── pools/                            # Data pool generators
    ├── stackexchange_pools.py        # Stack Exchange fetcher
    ├── ccnews_summarization_pools.py # CC-News streamer
    ├── wmt_translation_pools.py      # WMT loader
    └── beer_entity_matching_pools.py # Beer data loader
```

---

## Data Construction Methodology

### Two-Phase Pipeline Architecture

The data construction follows a two-phase pipeline:

```
┌─────────────────────────────────────────────────────────────────┐
│                     PHASE 1: Pool Building                       │
├─────────────────────────────────────────────────────────────────┤
│  Raw Data Sources  →  Fetch/Stream  →  Seen/Unseen Pools (JSONL)│
│  (APIs, HuggingFace)   (task-specific)  (temporal/data splits)  │
└─────────────────────────────────────────────────────────────────┘
                                ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PHASE 2: Dataset Building                     │
├─────────────────────────────────────────────────────────────────┤
│  Load Pools → Serialize → Tokenize → Truncate → Balance → Output│
│  (JSONL)     (templates)  (GPT-2)   (task-specific) (500/500)   │
└─────────────────────────────────────────────────────────────────┘
```

### Phase 1: Pool Building

Each task has a dedicated pool builder that:

1. **Fetches raw data** from public sources (APIs, HuggingFace datasets)
2. **Applies temporal/data splits** to create seen vs unseen pools
3. **Outputs JSONL files** with raw data items

### Phase 2: Dataset Building

The generic dataset builder:

1. **Loads seen/unseen pools** from JSONL files
2. **Serializes items** using task-specific templates
3. **Tokenizes** using HuggingFace tokenizers (default: GPT-2)
4. **Truncates** to task-specific token length (64, 128, or 256)
5. **Balances** labels: exactly 500 seen + 500 unseen
6. **Outputs** JSONL evaluation files (1000 records each)

### Seen vs Unseen Definition

The core distinction for membership inference:

| Category | Definition | Temporal Cutoff |
|----------|------------|-----------------|
| **Seen** (label=1) | Data LLMs could have trained on | Pre-training era |
| **Unseen** (label=0) | Data LLMs could NOT have trained on | Post-training era |

**Task-specific temporal splits:**

| Task | Seen Period | Unseen Period |
|------|-------------|---------------|
| Stack Exchange (Codegen) | 2016-2019 | 2024 |
| CC-News (Summarization) | 2022 | 2024 |
| WMT (Translation) | WMT19 | WMT24 |
| Entity Matching | Original Magellan | Synthetic generation |

---

## Data Specifications

### Task-Specific Token Lengths

Each task uses a specific token length optimized for data availability:

| Task | Token Length | Rationale |
|------|--------------|-----------|
| **Codegen** | 256 | Code snippets require more context |
| **Summarization** | 128 | News summaries are moderate length |
| **Translation** | 64 | Parallel sentences are typically shorter |
| **Entity Matching** | 128 | Beer record pairs fit well at this length |

### Input Serialization Formats

Each task type has a specific serialization format:

#### 1. Code Generation (Stack Overflow)

```json
// Input format:
{"spec": "...", "signature": "...", "body": "..."}
// OR fallback:
{"prompt": "...", "solution": "..."}

// Serialization: spec\nsignature\nbody
```

#### 2. Summarization (CC-News)

```json
// Input format:
{"article": "...", "summary": "..."}
// OR fallback:
{"text": "..."}  // Auto-generates lead-3 summary

// Serialization: summary text only
```

#### 3. Translation (WMT)

```json
// Input format:
{"source": "...", "target": "...", "src_lang": "EN", "tgt_lang": "DE"}

// Serialization: source\ntarget
```

#### 4. Entity Matching (Beer)

```json
// Input format:
{"record_a": {...}, "record_b": {...}, "match_label": 0/1}

// Serialization template:
// name: {name}
// brewery: {brewery}
// style: {style}
// abv: {abv}
// notes: {notes}
// (repeat for record_b)
// {match_label}
```

### Output Format (Standardized)

All tasks produce standardized JSONL files:

```jsonl
{"input": "<serialized text exactly N tokens>", "label": 1}
{"input": "<serialized text exactly N tokens>", "label": 0}
...
```

**Output specifications:**

| Property | Value |
|----------|-------|
| File format | JSONL (JSON Lines) |
| Naming convention | `{task}_len{token_length}.jsonl` |
| Records per file | Exactly 1000 |
| Label distribution | 500 seen (label=1) + 500 unseen (label=0) |

### Expected Output Files

```
output/
├── codegen_len256.jsonl        # 1000 records (500 seen, 500 unseen)
├── summarization_len128.jsonl  # 1000 records (500 seen, 500 unseen)
├── translation_len64.jsonl     # 1000 records (500 seen, 500 unseen)
└── entity_matching_len128.jsonl # 1000 records (500 seen, 500 unseen)
```

**Total: 4 dataset files (4 tasks × 1 length each)**

### Tokenization Details

| Parameter | Value |
|-----------|-------|
| Default tokenizer | `gpt2` |
| Alternative | `meta-llama/Llama-2-7b-hf` |
| Special tokens | Excluded (`add_special_tokens=False`) |
| Truncation | Iterative adjustment for exact token count |
| Verification | Round-trip: encode → decode → encode |

**Truncation algorithm:**

```python
def truncate_to_n_tokens(text, tokenizer, n):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) < n:
        return None  # Text too short

    # Iteratively adjust to achieve exactly n tokens
    truncated = tokenizer.decode(tokens[:n])
    while len(tokenizer.encode(truncated, add_special_tokens=False)) != n:
        # Adjust and re-verify
        ...
    return truncated
```

### Dataset Constants

```python
SAMPLES_PER_CLASS = 500              # Samples per label per dataset
DEFAULT_TOKENIZER = "gpt2"           # Default tokenizer
RANDOM_SEED = 1337                   # Reproducibility seed

# Task-specific token lengths
TASK_TOKEN_LENGTHS = {
    "codegen": 256,
    "summarization": 128,
    "translation": 64,
    "entity_matching": 128,
}
```

---

## Computing Requirements

### Hardware Requirements

#### CPU and Memory

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU Cores | 2 | 4+ |
| RAM | 4 GB | 8-16 GB |
| Disk Space | 10 GB | 20 GB |

**Memory breakdown:**

| Operation | Memory Usage |
|-----------|--------------|
| Tokenizer loading | 10-50 MB |
| Pool loading | 500 MB - 2 GB (varies by pool size) |
| Serialization | Streaming (memory-efficient) |
| Peak usage | ~4 GB during CC-News streaming |

#### Disk Space Requirements

| Component | Size |
|-----------|------|
| Raw pools (all tasks) | 100 MB - 1 GB per task |
| Generated datasets | ~5 MB per JSONL file |
| HuggingFace cache | 1-5 GB |
| **Total for all 4 tasks** | ~20 MB final output |

### Network and API Requirements

#### Stack Exchange API

| Parameter | Value |
|-----------|-------|
| Rate limit (anonymous) | ~300 requests/second |
| Rate limit (with key) | Higher (recommended) |
| Backoff handling | Automatic (respects `backoff` field) |
| Retries | 5 attempts with exponential backoff |
| Environment variable | `STACKEXCHANGE_KEY` (optional) |

#### HuggingFace Datasets

| Parameter | Value |
|-----------|-------|
| Streaming | Supported for large datasets |
| Fallback sources | Available for robustness |
| Cache location | `~/.cache/huggingface/datasets/` |

### Time Estimates

| Operation | Duration |
|-----------|----------|
| Stack Exchange fetch | 10-30 minutes (API rate-limited) |
| CC-News streaming | 5-10 minutes |
| WMT loading | 2-5 minutes |
| Tokenization/truncation per task | 1-5 minutes |
| **Total `auto_all` execution** | 20-45 minutes |

### Software Dependencies

#### Core Dependencies

```
transformers>=4.0.0    # Tokenizers
datasets>=2.0.0        # HuggingFace data loading
requests>=2.25.0       # API calls
```

#### Optional Dependencies

```
huggingface-cli        # Authentication for gated models
```

### Cluster/HPC Considerations

For running on HPC systems (e.g., SLURM):

| Resource | Recommendation |
|----------|---------------|
| Nodes | 1 |
| CPUs per task | 4 |
| Memory | 16 GB |
| Time limit | 2 hours |
| GPU | Not required for data construction |

Example SLURM configuration:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
```

---

## Task-Specific Details

### 1. Code Generation (Codegen)

**Source:** Stack Overflow API

**Token Length:** 256 tokens

**Query parameters:**
- Site: `stackoverflow.com`
- Filter: Questions with accepted answers
- Seen period: 2016-2019
- Unseen period: 2024

**Extraction:**
- Question title and body
- Accepted answer code (from `<pre><code>` blocks)
- HTML stripping and entity unescaping

### 2. Summarization

**Source:** CC-News dataset (`stanford-oval/ccnews` on HuggingFace)

**Token Length:** 128 tokens

**Temporal splits:**
- Seen: 2022 articles
- Unseen: 2024 articles

**Processing:**
- Stream from HuggingFace
- Generate lead-3 summaries
- Filter by language (English only)
- Minimum length: 200 chars (article), 50 chars (summary)

### 3. Translation

**Source:** WMT parallel corpora (HuggingFace)

**Token Length:** 64 tokens

**Temporal splits:**
- Seen: WMT19 validation/test
- Unseen: WMT24PP (or fallback WMT22)

**Processing:**
- Standardize to EN→DE direction
- Minimum length: 20 chars per language
- Synthetic fallback if needed

### 4. Entity Matching

**Source:** DeepMatcher Beer dataset (GitHub/UW Madison)

**Token Length:** 128 tokens

**Data splits:**
- Seen: Original Magellan dataset pairs
- Unseen: Synthetically generated pairs

**Synthetic generation:**
- Random beer names, breweries, styles, ABV
- Template-based tasting notes
- Probabilistic matching (20% unseen, 30% seen)

---

## Quality Assurance

### Built-in Verification Checks

The `check_eval_jsonl.py` utility performs:

| Check | Requirement |
|-------|-------------|
| Record count | Exactly 1000 |
| Label balance | Exactly 500/500 |
| Key validation | Only `input` and `label` keys |
| Label values | Must be 0 or 1 |
| Token length | Exactly N tokens (task-specific) |
| JSON validity | Each line must parse |

### Running Verification

```bash
# Verify single file
python check_eval_jsonl.py --file output/codegen_len256.jsonl --tokenizer gpt2

# Verify entire directory
python check_eval_jsonl.py --dir output/
```

### Error Handling

The system includes robust error handling:

| Scenario | Handling |
|----------|----------|
| API failures | Retry with exponential backoff (5 attempts) |
| Download failures | Fallback to synthetic data |
| Short texts | Skip and continue |
| Duplicate texts | Deduplicate per dataset |

### Deduplication

- Input text deduplication per dataset
- Prevents exact duplicates in final dataset
- Uses set-based tracking of serialized text

---

## Usage Examples

### Full Automated Build

```bash
# Build all 4 tasks with default settings
python build_custom_datasets.py auto_all --out_dir ./output

# Skip API-dependent tasks
python build_custom_datasets.py auto_all \
    --out_dir ./output \
    --skip_stackexchange \
    --skip_ccnews
```

### Task-Specific Builds

```bash
# Entity matching only
python build_custom_datasets.py entity_matching --out_dir ./output

# From pre-built pools
python build_custom_datasets.py from_pools \
    --task codegen \
    --seen_jsonl pools/codegen_seen.jsonl \
    --unseen_jsonl pools/codegen_unseen.jsonl \
    --out_dir ./output
```

### Custom Configuration

```bash
# Custom tokenizer
python build_custom_datasets.py auto_all \
    --out_dir ./output \
    --tokenizer meta-llama/Llama-2-7b-hf
```

---

## References

- CC-News Dataset: https://huggingface.co/datasets/stanford-oval/ccnews
- WMT Translation: https://huggingface.co/datasets/wmt19, wmt22, wmt24
- DeepMatcher: https://github.com/anhaidgroup/deepmatcher
- Stack Exchange API: https://api.stackexchange.com/docs

---

*Document generated for detect-pretrain-code data construction system*
