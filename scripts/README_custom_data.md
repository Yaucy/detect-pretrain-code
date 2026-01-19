# Custom Dataset Building Utilities

This directory contains utilities for building membership inference datasets for various task types. The generated datasets are compatible with the existing evaluation pipeline in `src/`.

## Quick Start

```bash
# Build Next Token Prediction dataset from WikiMIA
python scripts/build_custom_datasets.py ntp --out_dir data/custom

# Build dataset from pool files (e.g., code generation)
python scripts/build_custom_datasets.py from_pools \
    --task codegen \
    --seen_jsonl data/pools/codegen_seen.jsonl \
    --unseen_jsonl data/pools/codegen_unseen.jsonl \
    --out_dir data/custom

# Verify generated dataset
python scripts/build_custom_datasets.py verify --file data/custom/ntp_len128.jsonl
```

## Supported Task Types

| Task | Command | Description |
|------|---------|-------------|
| Next Token Prediction | `ntp` | Uses WikiMIA dataset from HuggingFace |
| Entity Matching | `entity_matching` | Uses Magellan beer dataset + manual unseen data |
| Code Generation | `from_pools --task codegen` | Uses seen/unseen pool files |
| Summarization | `from_pools --task summarization` | Uses seen/unseen pool files |
| Translation | `from_pools --task translation` | Uses seen/unseen pool files |
| Chain-of-Thought | `from_pools --task cot` | Uses seen/unseen pool files |

## Output Format

Each command generates 3 JSONL files (one per length bucket):
- `{task}_len64.jsonl`
- `{task}_len128.jsonl`
- `{task}_len256.jsonl`

Each file contains exactly 500 records (250 seen + 250 unseen):
```json
{"input": "<serialized input string>", "label": 0}
{"input": "<serialized input string>", "label": 1}
...
```

Where:
- `label=1`: seen/member (data was in training)
- `label=0`: unseen/non-member (data was NOT in training)

## CLI Reference

### Next Token Prediction (NTP)

```bash
python scripts/build_custom_datasets.py ntp \
    --out_dir data/custom \
    [--tokenizer meta-llama/Llama-2-7b-hf] \
    [--seed 1337] \
    [--samples_per_class 250] \
    [--buckets 64 128 256]
```

Loads WikiMIA dataset from HuggingFace and rebuckets to target lengths.

### Entity Matching

```bash
python scripts/build_custom_datasets.py entity_matching \
    --out_dir data/custom \
    --pairs_csv data/beer/pairs.csv \
    --tableA_csv data/beer/tableA.csv \
    --tableB_csv data/beer/tableB.csv \
    --manual_jsonl data/beer/manual_unseen.jsonl \
    [--tokenizer meta-llama/Llama-2-7b-hf] \
    [--seed 1337]
```

Required files:
- `pairs.csv`: Magellan pair annotations with columns: `ltable_id`, `rtable_id`, `label`
- `tableA.csv`: Left table with beer records
- `tableB.csv`: Right table with beer records
- `manual_unseen.jsonl`: Manually created unseen pairs

### From Pools (codegen, summarization, translation, cot)

```bash
python scripts/build_custom_datasets.py from_pools \
    --task {codegen|summarization|translation|cot} \
    --seen_jsonl data/pools/seen.jsonl \
    --unseen_jsonl data/pools/unseen.jsonl \
    --out_dir data/custom \
    [--tokenizer meta-llama/Llama-2-7b-hf] \
    [--seed 1337]
```

#### Pool File Formats

**Code Generation (`codegen`)**
```json
{"spec": "...", "signature": "...", "body": "..."}
```
OR fallback:
```json
{"prompt": "...", "solution": "..."}
```

**Summarization (`summarization`)**
```json
{"article": "...", "summary": "..."}
```
OR fallback (generates lead-3 summary):
```json
{"text": "..."}
```

**Translation (`translation`)**
```json
{"source": "...", "target": "...", "src_lang": "EN", "tgt_lang": "DE"}
```
Note: `src_lang` and `tgt_lang` are optional (default: EN->DE)

**Chain-of-Thought (`cot`)**
```json
{"question": "...", "answer": "...", "title": "..."}
```
Note: `title` is optional

### Verify Dataset

```bash
python scripts/build_custom_datasets.py verify \
    --file data/custom/ntp_len128.jsonl \
    [--tokenizer meta-llama/Llama-2-7b-hf]
```

Verifies:
- Correct number of records (500)
- Only `input` and `label` keys
- Balanced labels (250/250)
- Token lengths match bucket size

## Common Options

| Option | Default | Description |
|--------|---------|-------------|
| `--out_dir` | (required) | Output directory |
| `--tokenizer` | `meta-llama/Llama-2-7b-hf` | Tokenizer for bucketing |
| `--seed` | `1337` | Random seed for reproducibility |
| `--samples_per_class` | `250` | Samples per class per bucket |
| `--buckets` | `64 128 256` | Token length buckets |

## Running Evaluation

After building datasets, run evaluation using the existing pipeline:

```bash
python src/run.py \
    --target_model mistralai/Mistral-7B-v0.1 \
    --ref_model mistralai/Mistral-7B-v0.1 \
    --data data/custom/ntp_len128.jsonl \
    --key_name input \
    --output_dir out/custom/ntp_len128
```

## Module Structure

```
scripts/
├── build_custom_datasets.py    # CLI orchestrator
├── README_custom_data.md       # This file
└── builders/
    ├── __init__.py             # Package exports
    ├── common.py               # Token bucketing, sampling, JSONL I/O
    ├── from_pools.py           # Generic builder for pool-based tasks
    ├── wikimia_ntp.py          # WikiMIA NTP builder
    └── entity_matching_beer.py # Beer entity matching builder
```

## Troubleshooting

**"Not enough candidates"**: The source data doesn't have enough items that fit the target bucket length. Try:
- Using larger source pools
- Reducing `--samples_per_class`
- Adjusting `--buckets`

**Tokenizer errors**: Ensure you have access to the tokenizer. For Llama 2:
```bash
huggingface-cli login
```

**Verification fails**: Check that:
- Files have exactly 500 lines
- Each line has only `input` and `label` keys
- Labels are balanced 250/250
