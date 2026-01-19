"""
Beer entity matching pool builder.

Auto-downloads the DeepMatcher BeerAdvo-RateBeer dataset and generates
synthetic unseen pairs for the entity matching task.

Seen: Real beer pairs from Magellan/DeepMatcher dataset
Unseen: Synthetically generated beer-like pairs
"""

import csv
import json
import os
import random
import urllib.request
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional


# DeepMatcher dataset URLs
DEEPMATCHER_BASE = "https://raw.githubusercontent.com/anhaidgroup/deepmatcher/master/data/unlabeled/Beer/BeerAdvo-RateBeer"

CSV_FILES = {
    "tableA.csv": f"{DEEPMATCHER_BASE}/tableA.csv",
    "tableB.csv": f"{DEEPMATCHER_BASE}/tableB.csv",
    "train.csv": f"{DEEPMATCHER_BASE}/train.csv",
}

# Alternative URLs in case GitHub is blocked
ALT_DEEPMATCHER_BASE = "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/Beer"

ALT_CSV_FILES = {
    "tableA.csv": f"{ALT_DEEPMATCHER_BASE}/tableA.csv",
    "tableB.csv": f"{ALT_DEEPMATCHER_BASE}/tableB.csv",
    "train.csv": f"{ALT_DEEPMATCHER_BASE}/train.csv",
}


# Synthetic data generation templates
BEER_NAMES = [
    "Golden Ale", "Dark Lager", "Wheat Beer", "Pale Ale", "Stout",
    "Porter", "IPA", "Pilsner", "Amber Ale", "Brown Ale",
    "Belgian Tripel", "Hefeweizen", "Saison", "Berliner Weisse", "Gose",
    "Dunkel", "Bock", "Doppelbock", "Marzen", "Kolsch",
    "Scottish Ale", "Irish Red", "Cream Ale", "American Lager", "Vienna Lager",
    "Baltic Porter", "Imperial Stout", "Barleywine", "Old Ale", "English Bitter",
    "Extra Special Bitter", "Mild Ale", "Best Bitter", "Schwarzbier", "Rauchbier",
]

BREWERY_NAMES = [
    "Mountain View Brewing Co.", "Coastal Craft Brewery", "Urban Brew Works",
    "Riverside Ale House", "Valley Fermentation Co.", "Highland Brewing",
    "Lakeside Brewers", "Forest Edge Brewing", "Prairie Wind Brewery",
    "Stone Creek Brewing", "Silver Peak Brewery", "Golden Gate Brewing",
    "Blue Ridge Brewing", "Sunset Brewing Company", "Northern Lights Brewery",
    "Desert Rose Brewing", "Pacific Coast Brewers", "Atlantic Craft Brewing",
    "Midwest Brew Collective", "Southern Comfort Brewing", "Eastern Brewing Co.",
    "Western Frontier Brewery", "Central City Brewing", "Harbor Town Brewery",
    "Old Town Brewing", "New World Brewing", "Heritage Brewing Co.",
    "Legacy Craft Brewing", "Founders Brewing", "Pioneers Brewing",
]

STYLES = [
    "American IPA", "German Pilsner", "English Stout", "Belgian Dubbel",
    "American Pale Ale", "German Hefeweizen", "Irish Stout", "Belgian Tripel",
    "American Amber Ale", "Czech Pilsner", "Scottish Ale", "Belgian Saison",
    "American Porter", "German Dunkel", "English Porter", "Belgian Wit",
    "American Lager", "German Marzen", "English Bitter", "Belgian Strong Ale",
    "American Wheat", "German Kolsch", "English Brown Ale", "Belgian Lambic",
]

CITIES = [
    "Portland", "Denver", "San Diego", "Seattle", "Austin",
    "Chicago", "Boston", "Philadelphia", "Minneapolis", "Atlanta",
    "New York", "Los Angeles", "San Francisco", "Miami", "Nashville",
    "Milwaukee", "Detroit", "Cleveland", "Baltimore", "Pittsburgh",
]

STATES = [
    "Oregon", "Colorado", "California", "Washington", "Texas",
    "Illinois", "Massachusetts", "Pennsylvania", "Minnesota", "Georgia",
    "New York", "California", "California", "Florida", "Tennessee",
    "Wisconsin", "Michigan", "Ohio", "Maryland", "Pennsylvania",
]

NOTES_TEMPLATES = [
    "This {style} features {adj1} {flavor1} notes with a {adj2} {flavor2} finish. "
    "Brewed with {ingredient1} and {ingredient2}, it offers a {body} body and {carbonation} carbonation. "
    "The aroma is characterized by {aroma1} and {aroma2}, making it perfect for {occasion}. "
    "This beer pairs well with {food1} and {food2}.",

    "A classic {style} with {adj1} {flavor1} undertones and hints of {flavor2}. "
    "The brewing process uses traditional {ingredient1} combined with {ingredient2} for complexity. "
    "Expect a {body} mouthfeel with {carbonation} fizz. "
    "Best enjoyed {temp} with {food1} or {food2}. "
    "The {aroma1} and {aroma2} aromas make this a memorable brew.",

    "Crafted in the style of {style}, this beer showcases {adj1} {flavor1} and {adj2} {flavor2}. "
    "The recipe includes {ingredient1}, {ingredient2}, and a touch of {ingredient3}. "
    "A {body} body supports the {carbonation} carbonation perfectly. "
    "Ideal for {occasion}, pairing nicely with {food1}. "
    "Notes of {aroma1} greet you before the {flavor1} takes center stage.",
]

ADJECTIVES = ["subtle", "bold", "bright", "smooth", "rich", "delicate", "robust", "mellow", "crisp", "complex"]
FLAVORS = ["caramel", "chocolate", "citrus", "pine", "tropical fruit", "coffee", "vanilla", "toffee", "honey", "spice"]
INGREDIENTS = ["pale malt", "roasted barley", "wheat", "oats", "rye", "Munich malt", "Vienna malt", "crystal malt", "Cascade hops", "Centennial hops"]
AROMAS = ["floral", "earthy", "fruity", "herbal", "piney", "citrusy", "spicy", "malty", "hoppy", "yeasty"]
BODY_TYPES = ["light", "medium", "full", "silky", "creamy"]
CARBONATION = ["gentle", "moderate", "lively", "effervescent", "subtle"]
OCCASIONS = ["summer gatherings", "winter evenings", "casual dining", "special celebrations", "outdoor barbecues"]
FOODS = ["grilled meats", "seafood", "spicy dishes", "cheese plates", "chocolate desserts", "salads", "burgers", "pizza"]
TEMPS = ["chilled", "slightly chilled", "at cellar temperature", "cold"]


def download_file(url: str, dest: Path, alt_url: Optional[str] = None) -> bool:
    """
    Download a file from URL to destination.

    Args:
        url: Primary URL
        dest: Destination path
        alt_url: Alternative URL if primary fails

    Returns:
        True if successful
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt_url in [url, alt_url] if alt_url else [url]:
        if attempt_url is None:
            continue

        try:
            print(f"  Downloading {attempt_url}...")
            urllib.request.urlretrieve(attempt_url, dest)
            return True
        except Exception as e:
            print(f"  Failed: {e}")

    return False


def download_beer_csvs(raw_dir: Path, force: bool = False) -> Tuple[Path, Path, Path]:
    """
    Download the DeepMatcher beer CSVs.

    Args:
        raw_dir: Directory to store CSVs
        force: Force re-download

    Returns:
        Tuple of (tableA_path, tableB_path, train_path)
    """
    beer_dir = raw_dir / "beer"
    beer_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for filename, url in CSV_FILES.items():
        dest = beer_dir / filename
        alt_url = ALT_CSV_FILES.get(filename)

        if not force and dest.exists():
            print(f"  {filename} already exists")
            paths[filename] = dest
            continue

        if download_file(url, dest, alt_url):
            paths[filename] = dest
        else:
            raise RuntimeError(f"Could not download {filename}")

    return paths["tableA.csv"], paths["tableB.csv"], paths["train.csv"]


def load_beer_table(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load a beer table CSV.

    Returns:
        Dict mapping ID to record
    """
    records = {}
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for row in reader:
            record_id = row.get('id') or row.get('Id') or row.get('ID')
            if record_id:
                records[str(record_id)] = row
    return records


def load_train_pairs(train_path: Path, tableA: Dict, tableB: Dict) -> List[Dict[str, Any]]:
    """
    Load training pairs and join with tables.

    Returns:
        List of {record_a, record_b, match_label} dicts
    """
    pairs = []
    with open(train_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ltable_id = row.get('ltable_id') or row.get('left_id')
            rtable_id = row.get('rtable_id') or row.get('right_id')
            label = row.get('label') or row.get('gold') or row.get('Label')

            if ltable_id is None or rtable_id is None:
                continue

            record_a = tableA.get(str(ltable_id))
            record_b = tableB.get(str(rtable_id))

            if record_a is None or record_b is None:
                continue

            try:
                match_label = int(label)
            except (ValueError, TypeError):
                match_label = 0

            pairs.append({
                "record_a": dict(record_a),
                "record_b": dict(record_b),
                "match_label": match_label,
            })

    return pairs


def generate_synthetic_beer_record(rng: random.Random, idx: int) -> Dict[str, Any]:
    """
    Generate a synthetic beer record with verbose fields.
    """
    beer_name = rng.choice(BEER_NAMES)
    brewery = rng.choice(BREWERY_NAMES)
    style = rng.choice(STYLES)
    abv = f"{rng.uniform(3.5, 12.0):.1f}%"
    city_idx = rng.randint(0, len(CITIES) - 1)
    city = CITIES[city_idx]
    state = STATES[city_idx]

    # Generate verbose notes
    template = rng.choice(NOTES_TEMPLATES)
    notes = template.format(
        style=style,
        adj1=rng.choice(ADJECTIVES),
        adj2=rng.choice(ADJECTIVES),
        flavor1=rng.choice(FLAVORS),
        flavor2=rng.choice(FLAVORS),
        ingredient1=rng.choice(INGREDIENTS),
        ingredient2=rng.choice(INGREDIENTS),
        ingredient3=rng.choice(INGREDIENTS),
        body=rng.choice(BODY_TYPES),
        carbonation=rng.choice(CARBONATION),
        aroma1=rng.choice(AROMAS),
        aroma2=rng.choice(AROMAS),
        occasion=rng.choice(OCCASIONS),
        food1=rng.choice(FOODS),
        food2=rng.choice(FOODS),
        temp=rng.choice(TEMPS),
    )

    # Add more descriptive text to ensure length
    description = (
        f"This exceptional {beer_name} from {brewery} represents the best of {style} brewing traditions. "
        f"Located in {city}, {state}, the brewery has been crafting quality beers for generations. "
        f"The {abv} alcohol content provides a balanced experience. "
        f"Additional tasting notes include: {notes}"
    )

    return {
        "id": str(idx),
        "Beer_Name": f"{beer_name} - Batch {idx}",
        "Brew_Factory_Name": brewery,
        "Style": style,
        "ABV": abv,
        "City": city,
        "State": state,
        "Country": "USA",
        "Notes": notes,
        "Description": description,
    }


def generate_synthetic_unseen_pairs(
    count: int,
    seed: int = 0
) -> List[Dict[str, Any]]:
    """
    Generate synthetic beer pairs for unseen pool.

    Creates pairs with verbose attributes to exceed 256 tokens when serialized.
    """
    rng = random.Random(seed)
    pairs = []

    for i in range(count):
        record_a = generate_synthetic_beer_record(rng, i * 2)
        record_b = generate_synthetic_beer_record(rng, i * 2 + 1)

        # Randomly decide if this is a match (20% matches, 80% non-matches)
        match_label = 1 if rng.random() < 0.2 else 0

        if match_label == 1:
            # For matches, make record_b similar to record_a
            record_b["Beer_Name"] = record_a["Beer_Name"].replace("Batch", "Edition")
            record_b["Brew_Factory_Name"] = record_a["Brew_Factory_Name"]
            record_b["Style"] = record_a["Style"]

        pairs.append({
            "record_a": record_a,
            "record_b": record_b,
            "match_label": match_label,
        })

    return pairs


def write_pool(pool: List[Dict[str, Any]], path: Path) -> None:
    """Write pool to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in pool:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pool)} items to {path}")


def build_beer_entity_matching_pools(
    raw_dir: Path,
    unseen_count: int = 800,
    seed: int = 0,
    force: bool = False
) -> Tuple[Path, Path, Path, Path, Path]:
    """
    Build entity matching seen/unseen pools from beer data.

    Args:
        raw_dir: Directory to store pools
        unseen_count: Number of synthetic unseen pairs to generate
        seed: Random seed for reproducibility
        force: Force rebuild even if files exist

    Returns:
        Tuple of (tableA_path, tableB_path, train_path, seen_path, unseen_path)
    """
    beer_dir = raw_dir / "beer"
    seen_path = beer_dir / "seen.jsonl"
    unseen_path = beer_dir / "unseen.jsonl"

    # Download CSVs
    print("Setting up beer entity matching pools...")
    tableA_path, tableB_path, train_path = download_beer_csvs(raw_dir, force)

    # Build seen pool from real data
    if force or not seen_path.exists():
        print("\nBuilding seen pool from DeepMatcher beer data...")
        tableA = load_beer_table(tableA_path)
        tableB = load_beer_table(tableB_path)
        seen_pairs = load_train_pairs(train_path, tableA, tableB)
        write_pool(seen_pairs, seen_path)
    else:
        print(f"Seen pool already exists at {seen_path}")

    # Generate unseen pool
    if force or not unseen_path.exists():
        print(f"\nGenerating {unseen_count} synthetic unseen pairs...")
        unseen_pairs = generate_synthetic_unseen_pairs(unseen_count, seed)
        write_pool(unseen_pairs, unseen_path)
    else:
        print(f"Unseen pool already exists at {unseen_path}")

    return tableA_path, tableB_path, train_path, seen_path, unseen_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build beer entity matching pools")
    parser.add_argument("--raw_dir", type=str, default="data_raw", help="Output directory")
    parser.add_argument("--unseen_count", type=int, default=800, help="Number of synthetic unseen pairs")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    build_beer_entity_matching_pools(raw_dir, args.unseen_count, args.seed, args.force)
