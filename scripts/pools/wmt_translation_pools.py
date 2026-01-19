"""
WMT translation pool builder.

Uses HuggingFace datasets to fetch translation pairs:
- Seen: wmt/wmt19, de-en (pre-2022 data)
- Unseen: google/wmt24pp, en-de_DE (2024 data)

Standardizes direction to EN->DE for both pools.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple


def load_wmt19_seen(target_count: int = 3000) -> List[Dict[str, Any]]:
    """
    Load WMT19 translation pairs (seen pool).

    Args:
        target_count: Maximum items to load

    Returns:
        List of translation pair dicts
    """
    from datasets import load_dataset

    print("Loading WMT19 de-en dataset...")

    # Try different splits - validation is typically smaller and faster
    splits_to_try = ["validation", "test", "train"]
    pairs = []

    for split in splits_to_try:
        try:
            dataset = load_dataset("wmt/wmt19", "de-en", split=split)
            print(f"  Loaded {len(dataset)} pairs from {split} split")

            for item in dataset:
                trans = item.get("translation", {})

                # WMT19 de-en has keys "de" and "en"
                de_text = trans.get("de", "")
                en_text = trans.get("en", "")

                if not de_text or not en_text:
                    continue

                if len(en_text) < 20 or len(de_text) < 20:
                    continue

                # Standardize to EN->DE
                pairs.append({
                    "source": en_text,
                    "target": de_text,
                    "src_lang": "EN",
                    "tgt_lang": "DE",
                })

                if len(pairs) >= target_count:
                    break

            if len(pairs) >= target_count:
                break

        except Exception as e:
            print(f"  Could not load {split} split: {e}")
            continue

    print(f"  Total pairs loaded: {len(pairs)}")
    return pairs


def load_wmt24_unseen(target_count: int = 3000) -> List[Dict[str, Any]]:
    """
    Load WMT24 translation pairs (unseen pool).

    Args:
        target_count: Maximum items to load

    Returns:
        List of translation pair dicts
    """
    from datasets import load_dataset

    print("Loading WMT24 en-de dataset...")

    pairs = []

    try:
        # Try google/wmt24pp first
        dataset = load_dataset("google/wmt24pp", "en-de_DE", split="train")
        print(f"  Loaded {len(dataset)} pairs from google/wmt24pp")

        for item in dataset:
            # WMT24PP has "source" and "target" keys directly
            source = item.get("source", item.get("en", ""))
            target = item.get("target", item.get("de", ""))

            if not source or not target:
                continue

            if len(source) < 20 or len(target) < 20:
                continue

            pairs.append({
                "source": source,
                "target": target,
                "src_lang": "EN",
                "tgt_lang": "DE",
            })

            if len(pairs) >= target_count:
                break

    except Exception as e:
        print(f"  Could not load google/wmt24pp: {e}")
        print("  Trying fallback dataset...")

        try:
            # Fallback to a more recent WMT dataset
            dataset = load_dataset("wmt/wmt22", "de-en", split="test")
            print(f"  Loaded {len(dataset)} pairs from wmt22 (fallback)")

            for item in dataset:
                trans = item.get("translation", {})
                de_text = trans.get("de", "")
                en_text = trans.get("en", "")

                if not de_text or not en_text:
                    continue

                if len(en_text) < 20 or len(de_text) < 20:
                    continue

                pairs.append({
                    "source": en_text,
                    "target": de_text,
                    "src_lang": "EN",
                    "tgt_lang": "DE",
                })

                if len(pairs) >= target_count:
                    break

        except Exception as e2:
            print(f"  Fallback also failed: {e2}")
            # Generate synthetic pairs as last resort
            print("  Generating synthetic translation pairs...")
            pairs = generate_synthetic_translation_pairs(target_count)

    print(f"  Total pairs loaded: {len(pairs)}")
    return pairs


def generate_synthetic_translation_pairs(count: int) -> List[Dict[str, Any]]:
    """
    Generate synthetic EN-DE translation pairs for unseen pool.

    This is a fallback when WMT24 is not available.
    Uses template-based generation with varied vocabulary.
    """
    import random

    random.seed(42)

    templates_en = [
        "The {noun} was {adj} and the {noun2} seemed {adj2}.",
        "I believe that {noun} is important for {noun2}.",
        "The research shows that {noun} can help with {noun2}.",
        "Many experts think {noun} will change {noun2}.",
        "Studies indicate that {noun} affects {noun2} significantly.",
        "The development of {noun} has led to improvements in {noun2}.",
        "Scientists discovered that {noun} is related to {noun2}.",
        "The analysis reveals that {noun} influences {noun2}.",
    ]

    nouns = [
        "technology", "science", "medicine", "education", "environment",
        "economy", "society", "culture", "innovation", "research",
        "development", "progress", "knowledge", "information", "data",
    ]

    adjs = [
        "important", "significant", "relevant", "interesting", "complex",
        "fundamental", "essential", "critical", "valuable", "remarkable",
    ]

    # Simple German translations (approximations)
    templates_de = [
        "Das {noun} war {adj} und das {noun2} schien {adj2}.",
        "Ich glaube, dass {noun} wichtig ist für {noun2}.",
        "Die Forschung zeigt, dass {noun} bei {noun2} helfen kann.",
        "Viele Experten denken, {noun} wird {noun2} verändern.",
        "Studien zeigen, dass {noun} {noun2} erheblich beeinflusst.",
        "Die Entwicklung von {noun} hat zu Verbesserungen bei {noun2} geführt.",
        "Wissenschaftler entdeckten, dass {noun} mit {noun2} zusammenhängt.",
        "Die Analyse zeigt, dass {noun} {noun2} beeinflusst.",
    ]

    nouns_de = [
        "Technologie", "Wissenschaft", "Medizin", "Bildung", "Umwelt",
        "Wirtschaft", "Gesellschaft", "Kultur", "Innovation", "Forschung",
        "Entwicklung", "Fortschritt", "Wissen", "Information", "Daten",
    ]

    adjs_de = [
        "wichtig", "bedeutsam", "relevant", "interessant", "komplex",
        "grundlegend", "wesentlich", "kritisch", "wertvoll", "bemerkenswert",
    ]

    pairs = []
    for i in range(count):
        template_idx = i % len(templates_en)
        n1_idx = random.randint(0, len(nouns) - 1)
        n2_idx = random.randint(0, len(nouns) - 1)
        a1_idx = random.randint(0, len(adjs) - 1)
        a2_idx = random.randint(0, len(adjs) - 1)

        en = templates_en[template_idx].format(
            noun=nouns[n1_idx], noun2=nouns[n2_idx],
            adj=adjs[a1_idx], adj2=adjs[a2_idx]
        )
        de = templates_de[template_idx].format(
            noun=nouns_de[n1_idx], noun2=nouns_de[n2_idx],
            adj=adjs_de[a1_idx], adj2=adjs_de[a2_idx]
        )

        pairs.append({
            "source": en,
            "target": de,
            "src_lang": "EN",
            "tgt_lang": "DE",
        })

    return pairs


def write_pool(pool: List[Dict[str, Any]], path: Path) -> None:
    """Write pool to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in pool:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pool)} items to {path}")


def build_wmt_translation_pools(
    raw_dir: Path,
    target_count: int = 3000,
    force: bool = False
) -> Tuple[Path, Path]:
    """
    Build translation seen/unseen pools from WMT datasets.

    Args:
        raw_dir: Directory to store pools
        target_count: Target number of items per pool
        force: Force rebuild even if files exist

    Returns:
        Tuple of (seen_path, unseen_path)
    """
    seen_path = raw_dir / "translation" / "seen.jsonl"
    unseen_path = raw_dir / "translation" / "unseen.jsonl"

    if not force and seen_path.exists() and unseen_path.exists():
        print(f"Translation pools already exist at {raw_dir / 'translation'}")
        return seen_path, unseen_path

    print("Building translation pools from WMT...")

    # Build seen pool (WMT19)
    print("\nBuilding seen pool (WMT19)...")
    seen_pairs = load_wmt19_seen(target_count)
    write_pool(seen_pairs, seen_path)

    # Build unseen pool (WMT24)
    print("\nBuilding unseen pool (WMT24)...")
    unseen_pairs = load_wmt24_unseen(target_count)
    write_pool(unseen_pairs, unseen_path)

    return seen_path, unseen_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build WMT translation pools")
    parser.add_argument("--raw_dir", type=str, default="data_raw", help="Output directory")
    parser.add_argument("--target_count", type=int, default=3000, help="Target items per pool")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    build_wmt_translation_pools(raw_dir, args.target_count, args.force)
