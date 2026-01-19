"""
CC-News summarization pool builder.

Uses HuggingFace datasets streaming to fetch news articles:
- Seen: stanford-oval/ccnews, name="2022"
- Unseen: stanford-oval/ccnews, name="2024"

Generates lead-3 style summaries from article text.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Iterator


def split_sentences(text: str, max_sentences: int = 3) -> List[str]:
    """
    Split text into sentences.

    Args:
        text: Input text
        max_sentences: Maximum sentences to return

    Returns:
        List of sentences
    """
    # Simple sentence splitting on [.!?] followed by whitespace
    # Be conservative to avoid breaking on abbreviations
    pattern = r'(?<=[.!?])\s+(?=[A-Z])'
    sentences = re.split(pattern, text)

    # Clean up sentences
    result = []
    for s in sentences[:max_sentences]:
        s = s.strip()
        if s and len(s) > 20:  # Minimum sentence length
            result.append(s)

    return result


def generate_summary(article: str, title: str = "") -> str:
    """
    Generate a lead-3 style summary from article text.

    Args:
        article: Full article text
        title: Article title (optional)

    Returns:
        Summary string
    """
    # Get first 2-3 sentences
    sentences = split_sentences(article, max_sentences=3)

    if not sentences:
        return ""

    summary_body = " ".join(sentences)

    # Prepend title if available
    if title:
        summary = f"{title}\n\n{summary_body}"
    else:
        summary = summary_body

    return summary


def stream_ccnews(year: str, target_count: int = 3000) -> Iterator[Dict[str, Any]]:
    """
    Stream CC-News articles from HuggingFace.

    Args:
        year: Year name (e.g., "2022", "2024")
        target_count: Maximum items to yield

    Yields:
        Article dicts
    """
    from datasets import load_dataset

    print(f"Loading CC-News {year} (streaming)...")

    try:
        dataset = load_dataset(
            "stanford-oval/ccnews",
            name=year,
            streaming=True,
            split="train"
        )
    except Exception as e:
        print(f"Warning: Could not load CC-News {year}: {e}")
        print("Trying alternative dataset source...")
        # Fallback: try a different source or year format
        try:
            dataset = load_dataset(
                "cc_news",
                streaming=True,
                split="train"
            )
        except Exception:
            raise RuntimeError(f"Could not load CC-News dataset for {year}")

    count = 0
    for item in dataset:
        # Filter for English
        lang = item.get("language", item.get("lang", "en"))
        if lang and lang.lower() != "en":
            continue

        # Get text content
        text = item.get("plain_text", item.get("text", ""))
        title = item.get("title", "")

        if not text or len(text) < 200:
            continue

        yield {
            "plain_text": text,
            "title": title,
            "published_date": item.get("published_date", item.get("date", "")),
            "url": item.get("url", ""),
        }

        count += 1
        if count >= target_count:
            break

        if count % 500 == 0:
            print(f"  Processed {count} articles...")


def build_summarization_pool(articles: Iterator[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build summarization pool from articles.

    Args:
        articles: Iterator of article dicts

    Returns:
        List of {article, summary} dicts
    """
    pool = []

    for item in articles:
        article = item.get("plain_text", "")
        title = item.get("title", "")

        summary = generate_summary(article, title)

        if not summary or len(summary) < 50:
            continue

        pool.append({
            "article": article,
            "summary": summary,
            "published_date": item.get("published_date", ""),
        })

    return pool


def write_pool(pool: List[Dict[str, Any]], path: Path) -> None:
    """Write pool to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in pool:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pool)} items to {path}")


def build_ccnews_summarization_pools(
    raw_dir: Path,
    target_count: int = 3000,
    force: bool = False
) -> Tuple[Path, Path]:
    """
    Build summarization seen/unseen pools from CC-News.

    Args:
        raw_dir: Directory to store pools
        target_count: Target number of items per pool
        force: Force rebuild even if files exist

    Returns:
        Tuple of (seen_path, unseen_path)
    """
    seen_path = raw_dir / "summarization" / "seen.jsonl"
    unseen_path = raw_dir / "summarization" / "unseen.jsonl"

    if not force and seen_path.exists() and unseen_path.exists():
        print(f"Summarization pools already exist at {raw_dir / 'summarization'}")
        return seen_path, unseen_path

    print("Building summarization pools from CC-News...")

    # Build seen pool (2022)
    print("\nBuilding seen pool (2022)...")
    seen_articles = stream_ccnews("2022", target_count)
    seen_pool = build_summarization_pool(seen_articles)
    write_pool(seen_pool, seen_path)

    # Build unseen pool (2024)
    print("\nBuilding unseen pool (2024)...")
    unseen_articles = stream_ccnews("2024", target_count)
    unseen_pool = build_summarization_pool(unseen_articles)
    write_pool(unseen_pool, unseen_path)

    return seen_path, unseen_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build CC-News summarization pools")
    parser.add_argument("--raw_dir", type=str, default="data_raw", help="Output directory")
    parser.add_argument("--target_count", type=int, default=3000, help="Target items per pool")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    build_ccnews_summarization_pools(raw_dir, args.target_count, args.force)
