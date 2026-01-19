# Zero-Manual-Prep Dataset Building

This document describes the zero-manual-prep system for building membership inference datasets for all four task types. The system automatically downloads data from public sources and generates evaluation-ready JSONL files.

## Quick Start

Build all datasets with a single command:

```bash
python scripts/build_custom_datasets.py auto_all \
    --out_dir data/custom \
    --raw_dir data_raw \
    --tokenizer gpt2
```

Verify the generated files:

```bash
python scripts/check_eval_jsonl.py \
    --dir data/custom
```

## Data Sources

| Task | Data Source | Token Length | Seen Period | Unseen Period |
|------|-------------|--------------|-------------|---------------|
| Codegen | Stack Overflow API | 256 | 2016-2019 | 2024 |
| Summarization | CC-News (HuggingFace) | 128 | 2022 | 2024 |
| Translation | WMT de-en | 64 | WMT19 | WMT24 |
| Entity Matching | DeepMatcher Beer | 128 | Original pairs | Synthetic |

## Output Format

Each task generates 1 JSONL file at its task-specific token length:
- `codegen_len256.jsonl`
- `summarization_len128.jsonl`
- `translation_len64.jsonl`
- `entity_matching_len128.jsonl`

Each file contains exactly **1000 records** (500 seen + 500 unseen):
```json
{"input": "<serialized input>", "label": 1}
{"input": "<serialized input>", "label": 0}
```

Where:
- `label=1`: seen/member (data in training set)
- `label=0`: unseen/non-member (data NOT in training set)

## Time Windows

### Stack Exchange (Codegen)
- **Seen**: 2016-01-01 to 2019-12-31 (pre-LLM training cutoff)
- **Unseen**: 2024-01-01 to 2024-12-31 (post-LLM training cutoff)

### CC-News (Summarization)
- **Seen**: Year 2022 articles
- **Unseen**: Year 2024 articles

### WMT (Translation)
- **Seen**: WMT19 validation/test sets (pre-2020)
- **Unseen**: WMT24 parallel pairs (2024)

### Beer Entity Matching
- **Seen**: Real Magellan/DeepMatcher beer pairs (public benchmark)
- **Unseen**: Synthetically generated beer pairs (never in any training set)

## Serialization Formats

### Code Generation (codegen)
```
{question_title}
{question_body}
{code_from_accepted_answer}
```

### Summarization
```
{summary_text}
```

### Translation
```
{english_text}
{german_text}
```

### Entity Matching
```
name: {beer_name}
brewery: {brewery}
style: {style}
abv: {abv}
notes: {notes}
name: {beer_name}
brewery: {brewery}
style: {style}
abv: {abv}
notes: {notes}
{0_or_1}
```

## Tokenizer and Bucketing

- **Default Tokenizer**: `gpt2`
- **Token Lengths**: Task-specific (64, 128, or 256)
- Each record is truncated to **exactly** the task-specific token length
- Records shorter than the token length are rejected

## Running Evaluation

After generating datasets, run the existing evaluation pipeline:

```bash
# Single task
python src/run.py \
    --target_model mistralai/Mistral-7B-v0.1 \
    --ref_model mistralai/Mistral-7B-v0.1 \
    --data data/custom/codegen_len256.jsonl \
    --key_name input \
    --output_dir out/custom/codegen_len256

# All tasks
for task_file in data/custom/*.jsonl; do
    python src/run.py \
        --target_model mistralai/Mistral-7B-v0.1 \
        --ref_model mistralai/Mistral-7B-v0.1 \
        --data "$task_file" \
        --key_name input \
        --output_dir "out/custom/$(basename $task_file .jsonl)"
done
```

## Individual Task Building

### Entity Matching (auto-download + auto-generate)
```bash
python scripts/build_custom_datasets.py entity_matching \
    --out_dir data/custom \
    --raw_dir data_raw
```

### From Existing Pools
```bash
python scripts/build_custom_datasets.py from_pools \
    --task codegen \
    --seen_jsonl data_raw/codegen/seen.jsonl \
    --unseen_jsonl data_raw/codegen/unseen.jsonl \
    --out_dir data/custom
```

## Pool Building (Standalone)

Build individual pool files:

```bash
# Stack Exchange (codegen)
python scripts/pools/stackexchange_pools.py --raw_dir data_raw --task codegen

# CC-News (summarization)
python scripts/pools/ccnews_summarization_pools.py --raw_dir data_raw

# WMT (translation)
python scripts/pools/wmt_translation_pools.py --raw_dir data_raw

# Beer entity matching
python scripts/pools/beer_entity_matching_pools.py --raw_dir data_raw
```

## Expected Output Files

```
data/custom/
├── codegen_len256.jsonl          # 1000 records (500 seen, 500 unseen)
├── summarization_len128.jsonl    # 1000 records (500 seen, 500 unseen)
├── translation_len64.jsonl       # 1000 records (500 seen, 500 unseen)
└── entity_matching_len128.jsonl  # 1000 records (500 seen, 500 unseen)
```

## Skip Options

Skip specific data sources during auto_all:

```bash
# Skip Stack Exchange API calls (codegen)
python scripts/build_custom_datasets.py auto_all \
    --out_dir data/custom \
    --raw_dir data_raw \
    --skip_stackexchange

# Skip CC-News (summarization)
python scripts/build_custom_datasets.py auto_all \
    --out_dir data/custom \
    --raw_dir data_raw \
    --skip_ccnews

# Skip WMT (translation)
python scripts/build_custom_datasets.py auto_all \
    --out_dir data/custom \
    --raw_dir data_raw \
    --skip_wmt
```

## Environment Variables

- `STACKEXCHANGE_KEY`: Optional Stack Exchange API key for higher rate limits

## Troubleshooting

### "Not enough candidates"
The source pool doesn't have enough items for the task. Solutions:
- Increase `--target_count` when building pools
- Use a smaller bucket size

### Stack Exchange API rate limiting
- Set `STACKEXCHANGE_KEY` environment variable
- The builder automatically handles backoff and retries

### Tokenizer authentication
For Llama 2 tokenizer, authenticate with HuggingFace:
```bash
huggingface-cli login
```

### Missing dependencies
```bash
pip install transformers datasets
```
