"""
Stack Exchange pool builder for codegen and chain-of-thought tasks.

Uses Stack Exchange API v2.3 to fetch questions with accepted answers.
- Codegen: stackoverflow.com - extracts code from accepted answers
- CoT: math.stackexchange.com - extracts reasoning from accepted answers

Time windows (aligned with LLM training cutoffs for broad model compatibility):
- Seen: 2016-01-01 to 2019-12-31 (pre-2020, before most LLM training cutoffs)
- Unseen: 2024-01-01 to 2024-12-31 (post-2023, after all LLM training cutoffs)
"""

import json
import os
import re
import time
import html
import urllib.request
import urllib.parse
import gzip
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from io import BytesIO


# API Configuration
API_BASE = "https://api.stackexchange.com/2.3"
DEFAULT_PAGE_SIZE = 100
MAX_RETRIES = 5
BASE_BACKOFF = 1.0

# Time windows (Unix timestamps)
# Seen: pre-2020 data (before most LLM training cutoffs like Pythia, Mistral)
# Unseen: post-2023 data (after all LLM training cutoffs)
SEEN_START = int(datetime(2016, 1, 1).timestamp())
SEEN_END = int(datetime(2019, 12, 31, 23, 59, 59).timestamp())
UNSEEN_START = int(datetime(2024, 1, 1).timestamp())
UNSEEN_END = int(datetime(2024, 12, 31, 23, 59, 59).timestamp())


def get_api_key() -> Optional[str]:
    """Get optional API key from environment."""
    return os.environ.get("STACKEXCHANGE_KEY")


def api_get(endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make a GET request to Stack Exchange API with retry and backoff.

    Args:
        endpoint: API endpoint (e.g., "/questions")
        params: Query parameters

    Returns:
        Parsed JSON response
    """
    api_key = get_api_key()
    if api_key:
        params["key"] = api_key

    # Build URL
    query = urllib.parse.urlencode(params)
    url = f"{API_BASE}{endpoint}?{query}"

    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(url)
            req.add_header("Accept-Encoding", "gzip")

            with urllib.request.urlopen(req, timeout=30) as response:
                # Handle gzip compression
                if response.info().get("Content-Encoding") == "gzip":
                    buf = BytesIO(response.read())
                    with gzip.GzipFile(fileobj=buf) as f:
                        data = json.loads(f.read().decode("utf-8"))
                else:
                    data = json.loads(response.read().decode("utf-8"))

                # Respect backoff if present
                if "backoff" in data:
                    backoff_time = data["backoff"]
                    print(f"  API backoff requested: {backoff_time}s")
                    time.sleep(backoff_time)

                return data

        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504):
                # Transient error, retry with backoff
                wait_time = BASE_BACKOFF * (2 ** attempt)
                print(f"  HTTP {e.code}, retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise
        except urllib.error.URLError as e:
            # Network error, retry with backoff
            wait_time = BASE_BACKOFF * (2 ** attempt)
            print(f"  Network error: {e}, retrying in {wait_time}s...")
            time.sleep(wait_time)

    raise RuntimeError(f"Failed after {MAX_RETRIES} retries: {url}")


def strip_html(html_text: str) -> str:
    """
    Strip HTML tags and unescape entities.

    Args:
        html_text: Raw HTML string

    Returns:
        Plain text
    """
    # Unescape HTML entities
    text = html.unescape(html_text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_code_blocks(html_text: str) -> List[str]:
    """
    Extract code blocks from HTML.

    Args:
        html_text: Raw HTML with <pre><code> blocks

    Returns:
        List of code strings, sorted by length (longest first)
    """
    # Pattern for <pre><code>...</code></pre> blocks
    pattern = r"<pre[^>]*><code[^>]*>(.*?)</code></pre>"
    matches = re.findall(pattern, html_text, re.DOTALL | re.IGNORECASE)

    if not matches:
        # Fallback: try just <code>...</code>
        pattern = r"<code[^>]*>(.*?)</code>"
        matches = re.findall(pattern, html_text, re.DOTALL | re.IGNORECASE)

    # Unescape and clean
    codes = []
    for match in matches:
        code = html.unescape(match)
        code = code.strip()
        if code and len(code) > 20:  # Minimum viable code length
            codes.append(code)

    # Sort by length (longest first)
    codes.sort(key=len, reverse=True)
    return codes


def fetch_questions_with_answers(
    site: str,
    from_date: int,
    to_date: int,
    target_count: int = 2000,
    tagged: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Fetch questions with accepted answers from Stack Exchange.

    Args:
        site: Stack Exchange site (e.g., "stackoverflow", "math")
        from_date: Start timestamp
        to_date: End timestamp
        target_count: Target number of questions to fetch
        tagged: Optional tag filter

    Returns:
        List of question dicts with answer body included
    """
    questions = []
    page = 1

    print(f"Fetching questions from {site} ({from_date} to {to_date})...")

    while len(questions) < target_count:
        params = {
            "site": site,
            "page": page,
            "pagesize": DEFAULT_PAGE_SIZE,
            "fromdate": from_date,
            "todate": to_date,
            "order": "desc",
            "sort": "votes",
            "filter": "withbody",  # Include body in response
        }

        if tagged:
            params["tagged"] = tagged

        try:
            data = api_get("/questions", params)
            items = data.get("items", [])

            if not items:
                break

            # Filter for questions with accepted answers
            for q in items:
                if q.get("accepted_answer_id"):
                    questions.append(q)

            print(f"  Page {page}: {len(items)} questions, {len(questions)} with accepted answers")

            if not data.get("has_more", False):
                break

        except Exception as e:
            print(f"  Warning: Failed at page {page}: {e}")
            break

        page += 1

        # Rate limiting - slightly longer to avoid 400 errors
        time.sleep(1.0)

        # Reduced page limit to avoid rate limiting issues
        if page > 20:
            print("  Reached page limit, stopping question fetch...")
            break

    # Now fetch accepted answers
    print(f"Fetching accepted answers for {len(questions)} questions...")

    # Batch answer fetching (API supports semicolon-separated IDs)
    # Use smaller batch size to avoid URL length limits
    batch_size = 30
    for i in range(0, len(questions), batch_size):
        batch = questions[i:i+batch_size]
        answer_ids = [str(q["accepted_answer_id"]) for q in batch]

        params = {
            "site": site,
            "filter": "withbody",
            "order": "desc",
            "sort": "votes",
        }

        ids_str = ";".join(answer_ids)

        try:
            data = api_get(f"/answers/{ids_str}", params)

            # Map answers to questions
            answer_map = {a["answer_id"]: a for a in data.get("items", [])}

            for q in batch:
                ans_id = q["accepted_answer_id"]
                if ans_id in answer_map:
                    q["accepted_answer"] = answer_map[ans_id]

            print(f"  Fetched answers {i+1}-{min(i+batch_size, len(questions))}")
        except Exception as e:
            print(f"  Warning: Failed to fetch answers {i+1}-{min(i+batch_size, len(questions))}: {e}")

        time.sleep(0.5)

    # Filter out questions without fetched answers
    questions = [q for q in questions if "accepted_answer" in q]
    print(f"Total questions with answers: {len(questions)}")

    return questions


def build_codegen_pool(questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build codegen pool from Stack Overflow questions.

    Args:
        questions: List of question dicts with accepted answers

    Returns:
        List of {spec, body} dicts
    """
    pool = []

    for q in questions:
        # Extract spec from question
        title = q.get("title", "")
        body_html = q.get("body", "")
        body_text = strip_html(body_html)

        spec = f"{title}\n\n{body_text}"

        # Extract code from accepted answer
        answer_html = q.get("accepted_answer", {}).get("body", "")
        codes = extract_code_blocks(answer_html)

        if not codes:
            continue  # Skip if no code found

        # Use the longest code block
        body = codes[0]

        pool.append({
            "spec": spec,
            "signature": "",  # Not always available
            "body": body,
            "question_id": q.get("question_id"),
            "creation_date": q.get("creation_date"),
        })

    return pool


def build_cot_pool(questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build chain-of-thought pool from Math Stack Exchange questions.

    Args:
        questions: List of question dicts with accepted answers

    Returns:
        List of {question, answer} dicts
    """
    pool = []

    for q in questions:
        # Extract question
        title = q.get("title", "")
        body_html = q.get("body", "")
        body_text = strip_html(body_html)

        question = f"{title}\n\n{body_text}"

        # Extract answer (keep math text)
        answer_html = q.get("accepted_answer", {}).get("body", "")
        answer_text = strip_html(answer_html)

        if len(answer_text) < 50:
            continue  # Skip short answers

        pool.append({
            "question": question,
            "answer": answer_text,
            "title": title,
            "question_id": q.get("question_id"),
            "creation_date": q.get("creation_date"),
        })

    return pool


def write_pool(pool: List[Dict[str, Any]], path: Path) -> None:
    """Write pool to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in pool:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pool)} items to {path}")


def build_stackexchange_codegen_pools(
    raw_dir: Path,
    target_count: int = 2000,
    force: bool = False
) -> Tuple[Path, Path]:
    """
    Build codegen seen/unseen pools from Stack Overflow.

    Args:
        raw_dir: Directory to store pools
        target_count: Target number of items per pool
        force: Force rebuild even if files exist

    Returns:
        Tuple of (seen_path, unseen_path)
    """
    seen_path = raw_dir / "codegen" / "seen.jsonl"
    unseen_path = raw_dir / "codegen" / "unseen.jsonl"

    if not force and seen_path.exists() and unseen_path.exists():
        print(f"Codegen pools already exist at {raw_dir / 'codegen'}")
        return seen_path, unseen_path

    print("Building codegen pools from Stack Overflow...")

    # Fetch seen questions (2019-2022)
    seen_questions = fetch_questions_with_answers(
        site="stackoverflow",
        from_date=SEEN_START,
        to_date=SEEN_END,
        target_count=target_count,
        tagged="python"  # Focus on Python for codegen
    )
    seen_pool = build_codegen_pool(seen_questions)
    write_pool(seen_pool, seen_path)

    # Fetch unseen questions (2024)
    unseen_questions = fetch_questions_with_answers(
        site="stackoverflow",
        from_date=UNSEEN_START,
        to_date=UNSEEN_END,
        target_count=target_count,
        tagged="python"
    )
    unseen_pool = build_codegen_pool(unseen_questions)
    write_pool(unseen_pool, unseen_path)

    return seen_path, unseen_path


def build_stackexchange_cot_pools(
    raw_dir: Path,
    target_count: int = 2000,
    force: bool = False
) -> Tuple[Path, Path]:
    """
    Build chain-of-thought seen/unseen pools from Math Stack Exchange.

    Args:
        raw_dir: Directory to store pools
        target_count: Target number of items per pool
        force: Force rebuild even if files exist

    Returns:
        Tuple of (seen_path, unseen_path)
    """
    seen_path = raw_dir / "cot" / "seen.jsonl"
    unseen_path = raw_dir / "cot" / "unseen.jsonl"

    if not force and seen_path.exists() and unseen_path.exists():
        print(f"CoT pools already exist at {raw_dir / 'cot'}")
        return seen_path, unseen_path

    print("Building CoT pools from Math Stack Exchange...")

    # Fetch seen questions (2019-2022)
    seen_questions = fetch_questions_with_answers(
        site="math",
        from_date=SEEN_START,
        to_date=SEEN_END,
        target_count=target_count
    )
    seen_pool = build_cot_pool(seen_questions)
    write_pool(seen_pool, seen_path)

    # Fetch unseen questions (2024)
    unseen_questions = fetch_questions_with_answers(
        site="math",
        from_date=UNSEEN_START,
        to_date=UNSEEN_END,
        target_count=target_count
    )
    unseen_pool = build_cot_pool(unseen_questions)
    write_pool(unseen_pool, unseen_path)

    return seen_path, unseen_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build Stack Exchange pools")
    parser.add_argument("--raw_dir", type=str, default="data_raw", help="Output directory")
    parser.add_argument("--target_count", type=int, default=2000, help="Target items per pool")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    parser.add_argument("--task", choices=["codegen", "cot", "both"], default="both")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)

    if args.task in ("codegen", "both"):
        build_stackexchange_codegen_pools(raw_dir, args.target_count, args.force)

    if args.task in ("cot", "both"):
        build_stackexchange_cot_pools(raw_dir, args.target_count, args.force)
