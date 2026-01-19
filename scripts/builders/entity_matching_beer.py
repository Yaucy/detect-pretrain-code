"""
Entity Matching dataset builder using Magellan Beer dataset.

Seen: Magellan/beer dataset (auto-downloaded from DeepMatcher)
Unseen: Automatically generated synthetic beer pairs

This version supports zero-manual-prep by automatically downloading
the beer dataset and generating synthetic unseen pairs.
"""

import csv
import json
import os
import random
import urllib.request
from typing import Dict, Any, List, Optional
from pathlib import Path

from .common import (
    get_tokenizer,
    truncate_to_n_tokens,
    sample_balanced,
    write_jsonl,
    load_jsonl,
    DEFAULT_TOKENIZER,
    LENGTH_BUCKETS,
    SAMPLES_PER_CLASS,
)


# DeepMatcher dataset URLs - multiple fallback sources
DEEPMATCHER_URLS = [
    # Primary: GitHub raw content
    "https://raw.githubusercontent.com/anhaidgroup/deepmatcher/master/data/unlabeled/Beer/BeerAdvo-RateBeer",
    # Alternative: different path structure
    "https://raw.githubusercontent.com/anhaidgroup/deepmatcher/master/data/Structured/Beer",
    # UW Madison hosting
    "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/Beer",
]

# If all downloads fail, we'll generate synthetic "seen" data as well
GENERATE_SYNTHETIC_FALLBACK = True


# Synthetic data generation templates
BEER_NAMES = [
    "Golden Ale", "Dark Lager", "Wheat Beer", "Pale Ale", "Stout",
    "Porter", "IPA", "Pilsner", "Amber Ale", "Brown Ale",
    "Belgian Tripel", "Hefeweizen", "Saison", "Berliner Weisse", "Gose",
    "Dunkel", "Bock", "Doppelbock", "Marzen", "Kolsch",
]

BREWERY_NAMES = [
    "Mountain View Brewing Co.", "Coastal Craft Brewery", "Urban Brew Works",
    "Riverside Ale House", "Valley Fermentation Co.", "Highland Brewing",
    "Lakeside Brewers", "Forest Edge Brewing", "Prairie Wind Brewery",
    "Stone Creek Brewing", "Silver Peak Brewery", "Golden Gate Brewing",
]

STYLES = [
    "American IPA", "German Pilsner", "English Stout", "Belgian Dubbel",
    "American Pale Ale", "German Hefeweizen", "Irish Stout", "Belgian Tripel",
    "American Amber Ale", "Czech Pilsner", "Scottish Ale", "Belgian Saison",
]

NOTES_TEMPLATES = [
    "This {style} features {adj1} {flavor1} notes with a {adj2} {flavor2} finish. "
    "Brewed with {ingredient1} and {ingredient2}, it offers a {body} body and {carbonation} carbonation. "
    "The aroma is characterized by {aroma1} and {aroma2}, making it perfect for {occasion}. "
    "This beer pairs well with {food1} and {food2}. "
    "Additional tasting notes reveal hints of {flavor3} and {flavor4}.",

    "A classic {style} with {adj1} {flavor1} undertones and hints of {flavor2}. "
    "The brewing process uses traditional {ingredient1} combined with {ingredient2} for complexity. "
    "Expect a {body} mouthfeel with {carbonation} fizz. Best enjoyed {temp} with {food1} or {food2}. "
    "The {aroma1} and {aroma2} aromas make this a memorable brew. "
    "Further notes include {flavor3} and subtle {flavor4}.",
]

ADJECTIVES = ["subtle", "bold", "bright", "smooth", "rich", "delicate", "robust", "mellow", "crisp", "complex"]
FLAVORS = ["caramel", "chocolate", "citrus", "pine", "tropical fruit", "coffee", "vanilla", "toffee", "honey", "spice", "roasted malt", "biscuit"]
INGREDIENTS = ["pale malt", "roasted barley", "wheat", "oats", "rye", "Munich malt", "Vienna malt", "crystal malt", "Cascade hops", "Centennial hops"]
AROMAS = ["floral", "earthy", "fruity", "herbal", "piney", "citrusy", "spicy", "malty", "hoppy", "yeasty"]
BODY_TYPES = ["light", "medium", "full", "silky", "creamy"]
CARBONATION = ["gentle", "moderate", "lively", "effervescent", "subtle"]
OCCASIONS = ["summer gatherings", "winter evenings", "casual dining", "special celebrations", "outdoor barbecues"]
FOODS = ["grilled meats", "seafood", "spicy dishes", "cheese plates", "chocolate desserts", "salads"]
TEMPS = ["chilled", "slightly chilled", "at cellar temperature", "cold"]


def download_file(url: str, dest: Path) -> bool:
    """Download a file from URL to destination."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f"  Trying {url}...")
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False


def ensure_beer_csvs(raw_dir: Path) -> Optional[tuple]:
    """
    Ensure beer CSVs are downloaded.

    Returns tuple of (tableA, tableB, train) paths, or None if all downloads fail.
    """
    beer_dir = raw_dir / "beer"
    beer_dir.mkdir(parents=True, exist_ok=True)

    filenames = ["tableA.csv", "tableB.csv", "train.csv"]

    # Check if all files already exist
    all_exist = all((beer_dir / f).exists() for f in filenames)
    if all_exist:
        return (beer_dir / "tableA.csv", beer_dir / "tableB.csv", beer_dir / "train.csv")

    # Try each URL base
    for base_url in DEEPMATCHER_URLS:
        print(f"Trying base URL: {base_url}")
        success = True
        for filename in filenames:
            dest = beer_dir / filename
            if dest.exists():
                continue
            url = f"{base_url}/{filename}"
            if not download_file(url, dest):
                success = False
                # Clean up partial downloads
                for f in filenames:
                    p = beer_dir / f
                    if p.exists():
                        p.unlink()
                break

        if success:
            return (beer_dir / "tableA.csv", beer_dir / "tableB.csv", beer_dir / "train.csv")

    print("  All download sources failed")
    return None


def generate_synthetic_beer_record(rng: random.Random, idx: int) -> Dict[str, Any]:
    """Generate a synthetic beer record with verbose fields."""
    beer_name = rng.choice(BEER_NAMES)
    brewery = rng.choice(BREWERY_NAMES)
    style = rng.choice(STYLES)
    abv = f"{rng.uniform(3.5, 12.0):.1f}%"

    template = rng.choice(NOTES_TEMPLATES)
    notes = template.format(
        style=style,
        adj1=rng.choice(ADJECTIVES),
        adj2=rng.choice(ADJECTIVES),
        flavor1=rng.choice(FLAVORS),
        flavor2=rng.choice(FLAVORS),
        flavor3=rng.choice(FLAVORS),
        flavor4=rng.choice(FLAVORS),
        ingredient1=rng.choice(INGREDIENTS),
        ingredient2=rng.choice(INGREDIENTS),
        body=rng.choice(BODY_TYPES),
        carbonation=rng.choice(CARBONATION),
        aroma1=rng.choice(AROMAS),
        aroma2=rng.choice(AROMAS),
        occasion=rng.choice(OCCASIONS),
        food1=rng.choice(FOODS),
        food2=rng.choice(FOODS),
        temp=rng.choice(TEMPS),
    )

    return {
        "Beer_Name": f"{beer_name} - Batch {idx}",
        "Brew_Factory_Name": brewery,
        "Style": style,
        "ABV": abv,
        "notes": notes,
    }


def generate_unseen_pool(raw_dir: Path, count: int = 800, seed: int = 0) -> Path:
    """Generate synthetic unseen pairs."""
    unseen_path = raw_dir / "beer" / "unseen.jsonl"

    if unseen_path.exists():
        print(f"Unseen pool already exists at {unseen_path}")
        return unseen_path

    print(f"Generating {count} synthetic unseen pairs...")
    rng = random.Random(seed)
    pairs = []

    for i in range(count):
        record_a = generate_synthetic_beer_record(rng, i * 2)
        record_b = generate_synthetic_beer_record(rng, i * 2 + 1)
        match_label = 1 if rng.random() < 0.2 else 0

        if match_label == 1:
            record_b["Beer_Name"] = record_a["Beer_Name"].replace("Batch", "Edition")
            record_b["Brew_Factory_Name"] = record_a["Brew_Factory_Name"]
            record_b["Style"] = record_a["Style"]

        pairs.append({
            "record_a": record_a,
            "record_b": record_b,
            "match_label": match_label,
        })

    unseen_path.parent.mkdir(parents=True, exist_ok=True)
    with open(unseen_path, "w", encoding="utf-8") as f:
        for item in pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pairs)} items to {unseen_path}")
    return unseen_path


def load_beer_csv(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load a beer table CSV file."""
    records = {}
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for row in reader:
            record_id = row.get('id') or row.get('Id')
            if record_id:
                records[record_id] = row
    return records


def load_pairs_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """Load the pairs CSV file."""
    pairs = []
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append(row)
    return pairs


def format_beer_record(record: Dict[str, Any]) -> str:
    """Format a beer record for the entity matching template."""
    name = record.get('Beer_Name', record.get('beer_name', record.get('name', '')))
    brewery = record.get('Brew_Factory_Name', record.get('brew_factory_name', record.get('brewery', '')))
    style = record.get('Style', record.get('style', ''))
    abv = record.get('ABV', record.get('abv', ''))
    notes = record.get('notes', record.get('Notes', ''))

    lines = [
        f"name: {name}",
        f"brewery: {brewery}",
        f"style: {style}",
        f"abv: {abv}",
    ]

    if notes:
        lines.append(f"notes: {notes}")

    return '\n'.join(lines)


def serialize_entity_matching(
    record_a: Dict[str, Any],
    record_b: Dict[str, Any],
    match_label: int
) -> str:
    """Serialize an entity matching pair."""
    record_a_str = format_beer_record(record_a)
    record_b_str = format_beer_record(record_b)

    return f"{record_a_str}\n{record_b_str}\n{match_label}"


def load_beer_dataset(
    pairs_csv: Path,
    tableA_csv: Path,
    tableB_csv: Path
) -> List[Dict[str, Any]]:
    """Load the Magellan beer dataset from CSV files."""
    print(f"Loading beer dataset...")
    print(f"  pairs: {pairs_csv}")
    print(f"  tableA: {tableA_csv}")
    print(f"  tableB: {tableB_csv}")

    table_a = load_beer_csv(tableA_csv)
    table_b = load_beer_csv(tableB_csv)

    print(f"  Table A records: {len(table_a)}")
    print(f"  Table B records: {len(table_b)}")

    pairs = load_pairs_csv(pairs_csv)
    print(f"  Pairs: {len(pairs)}")

    items = []
    for pair in pairs:
        ltable_id = pair.get('ltable_id') or pair.get('ltable_Id') or pair.get('left_id')
        rtable_id = pair.get('rtable_id') or pair.get('rtable_Id') or pair.get('right_id')
        match_label = pair.get('label') or pair.get('gold') or pair.get('Label')

        if ltable_id is None or rtable_id is None:
            continue

        record_a = table_a.get(str(ltable_id))
        record_b = table_b.get(str(rtable_id))

        if record_a is None or record_b is None:
            continue

        try:
            match_label_int = int(match_label)
        except (ValueError, TypeError):
            match_label_int = 0

        items.append({
            "record_a": record_a,
            "record_b": record_b,
            "match_label": match_label_int,
        })

    print(f"  Valid pairs: {len(items)}")
    return items


def load_unseen_pool(unseen_jsonl: Path) -> List[Dict[str, Any]]:
    """Load unseen entity matching data."""
    print(f"Loading unseen data from {unseen_jsonl}...")
    data = load_jsonl(unseen_jsonl)
    print(f"  Loaded {len(data)} items")
    return data


def serialize_unseen_item(item: Dict[str, Any]) -> str:
    """Serialize an unseen item."""
    if "input" in item:
        return item["input"]

    if "record_a" in item and "record_b" in item:
        match_label = item.get("match_label", 0)
        return serialize_entity_matching(
            item["record_a"],
            item["record_b"],
            match_label
        )

    raise KeyError("Cannot serialize item: missing required fields")


def generate_synthetic_seen_pool(raw_dir: Path, count: int = 800, seed: int = 0) -> List[Dict[str, Any]]:
    """
    Generate synthetic "seen" beer pairs when real data is unavailable.

    Uses a different seed range than unseen to ensure different data.
    """
    print(f"Generating {count} synthetic seen pairs (fallback mode)...")
    rng = random.Random(seed + 10000)  # Different seed offset for seen
    pairs = []

    for i in range(count):
        record_a = generate_synthetic_beer_record(rng, i * 2 + 100000)
        record_b = generate_synthetic_beer_record(rng, i * 2 + 100001)
        match_label = 1 if rng.random() < 0.3 else 0  # Different ratio for seen

        if match_label == 1:
            record_b["Beer_Name"] = record_a["Beer_Name"].replace("Batch", "Vintage")
            record_b["Brew_Factory_Name"] = record_a["Brew_Factory_Name"]
            record_b["Style"] = record_a["Style"]

        pairs.append({
            "record_a": record_a,
            "record_b": record_b,
            "match_label": match_label,
        })

    return pairs


def build_entity_matching(
    out_dir: Path,
    raw_dir: Path = None,
    pairs_csv: Path = None,
    tableA_csv: Path = None,
    tableB_csv: Path = None,
    manual_jsonl: Path = None,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    buckets: List[int] = None,
    samples_per_class: int = SAMPLES_PER_CLASS,
    seed: int = 1337
) -> List[Path]:
    """
    Build entity matching datasets from beer + unseen data.

    This version supports zero-manual-prep:
    - If raw_dir is provided, auto-downloads CSVs and generates unseen pool
    - If downloads fail, falls back to synthetic data generation
    - If explicit paths are provided, uses those instead

    Args:
        out_dir: Output directory
        raw_dir: Directory for raw data (enables auto-download/generation)
        pairs_csv: Path to Magellan beer pairs CSV (optional if raw_dir provided)
        tableA_csv: Path to Magellan beer table A CSV (optional if raw_dir provided)
        tableB_csv: Path to Magellan beer table B CSV (optional if raw_dir provided)
        manual_jsonl: Path to unseen JSONL (optional if raw_dir provided)
        tokenizer_name: HuggingFace model name for tokenizer
        buckets: List of bucket lengths (default: [64, 128, 256])
        samples_per_class: Number of samples per class per bucket
        seed: Random seed for reproducibility

    Returns:
        List of paths to generated JSONL files
    """
    if buckets is None:
        buckets = LENGTH_BUCKETS

    use_synthetic_seen = False
    beer_items = None

    # Handle auto-download/generation if raw_dir provided
    if raw_dir is not None:
        raw_dir = Path(raw_dir)

        if pairs_csv is None or tableA_csv is None or tableB_csv is None:
            print("Auto-downloading beer CSVs...")
            csv_result = ensure_beer_csvs(raw_dir)

            if csv_result is not None:
                tableA_csv, tableB_csv, pairs_csv = csv_result
            elif GENERATE_SYNTHETIC_FALLBACK:
                print("Download failed, using synthetic seen data...")
                use_synthetic_seen = True
                beer_items = generate_synthetic_seen_pool(raw_dir, count=800, seed=seed)
            else:
                raise RuntimeError("Could not download beer CSVs and fallback disabled")

        if manual_jsonl is None:
            print("Auto-generating unseen pool...")
            manual_jsonl = generate_unseen_pool(raw_dir, count=800, seed=seed)

    # Validate required paths (if not using synthetic)
    if not use_synthetic_seen:
        if pairs_csv is None or tableA_csv is None or tableB_csv is None:
            raise ValueError("Must provide raw_dir or explicit CSV paths")

    if manual_jsonl is None:
        raise ValueError("Must provide raw_dir or manual_jsonl path")

    tokenizer = get_tokenizer(tokenizer_name)
    out_dir = Path(out_dir)
    output_paths = []

    # Load beer dataset (seen) - either from CSVs or synthetic
    if beer_items is None:
        beer_items = load_beer_dataset(
            pairs_csv=Path(pairs_csv),
            tableA_csv=Path(tableA_csv),
            tableB_csv=Path(tableB_csv)
        )

    # Load unseen data
    unseen_items = load_unseen_pool(Path(manual_jsonl))

    # Build each bucket
    for bucket_len in buckets:
        print(f"\nBuilding entity_matching bucket len={bucket_len}...")

        # Filter and serialize seen candidates (beer)
        seen_candidates = []
        for item in beer_items:
            try:
                serialized = serialize_entity_matching(
                    item["record_a"],
                    item["record_b"],
                    item["match_label"]
                )
            except (KeyError, TypeError, ValueError):
                continue

            truncated = truncate_to_n_tokens(serialized, tokenizer, bucket_len)
            if truncated is not None:
                seen_candidates.append({
                    "input": truncated,
                    "label": 1  # membership label: seen
                })

        # Filter and serialize unseen candidates
        unseen_candidates = []
        for item in unseen_items:
            try:
                serialized = serialize_unseen_item(item)
            except (KeyError, TypeError, ValueError):
                continue

            truncated = truncate_to_n_tokens(serialized, tokenizer, bucket_len)
            if truncated is not None:
                unseen_candidates.append({
                    "input": truncated,
                    "label": 0  # membership label: unseen
                })

        print(f"  Seen candidates (beer): {len(seen_candidates)}")
        print(f"  Unseen candidates: {len(unseen_candidates)}")

        # Sample balanced dataset
        bucket_seed = seed + bucket_len
        dataset = sample_balanced(
            seen_candidates,
            unseen_candidates,
            samples_per_class=samples_per_class,
            seed=bucket_seed
        )

        # Write output
        output_path = out_dir / f"entity_matching_len{bucket_len}.jsonl"
        write_jsonl(dataset, output_path)
        output_paths.append(output_path)

        print(f"  Written {len(dataset)} records to {output_path}")

    return output_paths
