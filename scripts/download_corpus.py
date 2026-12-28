#!/usr/bin/env python3
"""Collect the frozen arXiv corpus (Stage 1).

Target: 31 valid, unique papers per primary category per month of 2025
        = 4 categories x 12 months x 31 = 1,488 papers.

Usage (run from the project folder):
    python3 scripts/download_corpus.py --plan
        Print the 48 queries. No network access, no files written.
    python3 scripts/download_corpus.py --batch cs.CV 2025-01
        Fetch one batch and print its counts. Saves raw pages only.
    python3 scripts/download_corpus.py
        Fetch everything and write the final corpus.

Raw pages already saved are reused, so an interrupted run can be restarted.
Only the Python standard library is needed.

arXiv API manual: https://info.arxiv.org/help/api/user-manual.html
"""

import argparse
import calendar
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------- settings

API_URL = "https://export.arxiv.org/api/query"
CATEGORIES = ["cs.LG", "cs.CV", "cs.RO", "eess.IV"]
MONTHS = [f"2025-{m:02d}" for m in range(1, 13)]
TARGET_PER_BATCH = 31
PAGE_SIZE = 100
DELAY_SECONDS = 3  # pause between requests, as the API manual asks
RETRY_WAITS = [10, 20, 40, 60]  # extra waits after temporary failures

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REQUEST_LOG = RAW_DIR / "requests.jsonl"
CORPUS_FILE = ROOT / "data" / "corpus.jsonl"
METADATA_FILE = ROOT / "data" / "corpus_metadata.json"
COUNTS_FILE = ROOT / "data" / "collection_counts.csv"

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"

# Reasons for rejecting a record, in the order they are checked.
REJECTIONS = [
    "missing_id",
    "other_primary",
    "outside_month",
    "missing_title",
    "missing_abstract",
    "duplicate",
]

# ---------------------------------------------------------------- queries


def build_query(category, month):
    """Return the search_query text for one category and month (GMT)."""
    year, number = map(int, month.split("-"))
    last_day = calendar.monthrange(year, number)[1]
    first = f"{year}{number:02d}010000"
    last = f"{year}{number:02d}{last_day:02d}2359"
    return f"cat:{category} AND submittedDate:[{first} TO {last}]"


def build_url(category, month, start):
    """Return the complete API URL for one page of results."""
    return API_URL + "?" + urllib.parse.urlencode({
        "search_query": build_query(category, month),
        "start": start,
        "max_results": PAGE_SIZE,
        "sortBy": "submittedDate",
        "sortOrder": "ascending",
    })


# ---------------------------------------------------------------- parsing


def clean_text(text):
    """Trim text and turn line breaks and repeated spaces into one space."""
    return " ".join((text or "").split())


def parse_feed(data):
    """Return (total number of matches, list of entries) from an API reply."""
    root = ET.fromstring(data)
    if root.tag != ATOM + "feed":
        raise ValueError(f"expected an Atom feed, found {root.tag}")
    entries = root.findall(ATOM + "entry")
    for entry in entries:
        if "/api/errors" in (entry.findtext(ATOM + "id") or ""):
            message = clean_text(entry.findtext(ATOM + "summary"))
            raise ValueError(f"arXiv returned an error: {message}")
    total = root.findtext(OPENSEARCH + "totalResults")
    if total is None:
        raise ValueError("the reply has no totalResults value")
    return int(total), entries


def parse_entry(entry):
    """Turn one <entry> element into a simple dictionary."""
    id_url = clean_text(entry.findtext(ATOM + "id"))
    versioned_id = id_url.split("/abs/", 1)[1] if "/abs/" in id_url else ""
    primary = entry.find(ARXIV + "primary_category")
    return {
        "arxiv_id": re.sub(r"v\d+$", "", versioned_id),  # base ID
        "arxiv_version_id": versioned_id,
        "title": clean_text(entry.findtext(ATOM + "title")),
        "abstract": clean_text(entry.findtext(ATOM + "summary")),
        "primary_category": primary.get("term", "") if primary is not None else "",
        "categories": [c.get("term") for c in entry.findall(ATOM + "category")],
        "published": clean_text(entry.findtext(ATOM + "published")),
    }


def rejection_reason(paper, category, month, seen_ids):
    """Return the first rule this paper fails, or None if it is accepted."""
    if not paper["arxiv_id"]:
        return "missing_id"
    if paper["primary_category"] != category:
        return "other_primary"
    if paper["published"][:7] != month:
        return "outside_month"
    if not paper["title"]:
        return "missing_title"
    if not paper["abstract"]:
        return "missing_abstract"
    if paper["arxiv_id"] in seen_ids:
        return "duplicate"
    return None


# ---------------------------------------------------------------- fetching

_last_request_time = None


def request_once(url):
    """Send one request, keeping at least DELAY_SECONDS between requests."""
    global _last_request_time
    if _last_request_time is not None:
        elapsed = time.monotonic() - _last_request_time
        time.sleep(max(0, DELAY_SECONDS - elapsed))
    request = urllib.request.Request(
        url, headers={"User-Agent": "academic-metadata-client/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    finally:
        _last_request_time = time.monotonic()


def download_page(url, start):
    """Download and check one page, retrying temporary failures."""
    for attempt in range(len(RETRY_WAITS) + 1):
        try:
            data = request_once(url)
            total, entries = parse_feed(data)
            if not entries and start < total:
                raise ValueError("empty page although more results exist")
            return data
        except (OSError, ValueError, ET.ParseError) as error:
            permanent = (
                isinstance(error, urllib.error.HTTPError)
                and error.code < 500
                and error.code != 429
            )
            if permanent or attempt == len(RETRY_WAITS):
                raise RuntimeError(f"download failed: {error}\n{url}") from error
            wait = RETRY_WAITS[attempt]
            print(f"    {error}; trying again in {wait} s")
            time.sleep(wait)


def load_request_log():
    """Return earlier requests as {file name: log record}."""
    if not REQUEST_LOG.exists():
        return {}
    with REQUEST_LOG.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    return {record["file"]: record for record in records}


def get_page(category, month, start, log):
    """Return (page data, log record), reusing a saved page if it is intact."""
    path = RAW_DIR / category / f"{month}_start{start:05d}.xml"
    name = path.relative_to(ROOT).as_posix()
    url = build_url(category, month, start)

    record = log.get(name)
    if record and record["url"] == url and path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == record["sha256"]:
            return data, record

    data = download_page(url, start)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    record = {
        "file": name,
        "url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    with REQUEST_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    log[name] = record
    return data, record


# ---------------------------------------------------------------- one batch


def collect_batch(category, month, seen_ids, log):
    """Collect up to TARGET_PER_BATCH papers for one category and month."""
    accepted = []
    rejected = {reason: 0 for reason in REJECTIONS}
    requests = []
    fetched = examined = start = 0

    while len(accepted) < TARGET_PER_BATCH:
        data, record = get_page(category, month, start, log)
        total, entries = parse_feed(data)
        requests.append(record)
        fetched += len(entries)

        for entry in entries:
            if len(accepted) == TARGET_PER_BATCH:
                break  # the rest of this page is not needed
            examined += 1
            paper = parse_entry(entry)
            reason = rejection_reason(paper, category, month, seen_ids)
            if reason:
                rejected[reason] += 1
            else:
                seen_ids.add(paper["arxiv_id"])
                accepted.append(paper)

        start += PAGE_SIZE
        if start >= total:
            break  # no more results for this month

    counts = {
        "category": category,
        "month": month,
        "api_total": total,
        "pages": len(requests),
        "fetched": fetched,
        "examined": examined,
        **rejected,
        "accepted": len(accepted),
        "shortfall": TARGET_PER_BATCH - len(accepted),
    }
    if examined != len(accepted) + sum(rejected.values()):
        raise RuntimeError(f"counts do not add up for {category} {month}")
    return accepted, counts, requests


def print_counts(counts):
    rejected = ", ".join(f"{r}={counts[r]}" for r in REJECTIONS if counts[r])
    print(
        f"{counts['category']:8} {counts['month']}  "
        f"fetched={counts['fetched']} examined={counts['examined']} "
        f"accepted={counts['accepted']} shortfall={counts['shortfall']}  "
        f"rejected: {rejected or 'none'}"
    )


# ---------------------------------------------------------------- final corpus


def assign_document_ids(papers):
    """Number the cleaned papers 1..N, oldest first."""
    ordered = sorted(papers, key=lambda p: (p["published"], p["arxiv_id"]))
    return [{"doc_id": n, **paper} for n, paper in enumerate(ordered, start=1)]


def validate(corpus):
    """Stop with an error if the final corpus breaks any rule."""
    if [p["doc_id"] for p in corpus] != list(range(1, len(corpus) + 1)):
        raise RuntimeError("doc_id values are not exactly 1..N")
    if len({p["arxiv_id"] for p in corpus}) != len(corpus):
        raise RuntimeError("duplicate arXiv IDs found")
    if any(not p["title"] or not p["abstract"] for p in corpus):
        raise RuntimeError("empty title or abstract found")


def write_file(path, text):
    """Write to a temporary file first, so no half-written file is left."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, path)


def collect_corpus():
    if CORPUS_FILE.exists():
        sys.exit(f"{CORPUS_FILE} already exists. The corpus is frozen; stopping.")

    log = load_request_log()
    seen_ids, papers, all_counts, batches = set(), [], [], []
    for category in CATEGORIES:
        for month in MONTHS:
            accepted, counts, requests = collect_batch(category, month, seen_ids, log)
            print_counts(counts)
            papers.extend(accepted)
            all_counts.append(counts)
            batches.append({
                "search_query": build_query(category, month),
                **counts,
                "requests": requests,
            })

    corpus = assign_document_ids(papers)
    validate(corpus)
    corpus_text = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in corpus)
    times = [r["retrieved_at"] for b in batches for r in b["requests"]]
    target = len(CATEGORIES) * len(MONTHS) * TARGET_PER_BATCH

    metadata = {
        "source": "arXiv API",
        "api_manual": "https://info.arxiv.org/help/api/user-manual.html",
        "submission_date_range_gmt": ["2025-01-01", "2025-12-31"],
        "first_request_utc": min(times),
        "last_request_utc": max(times),
        "sampling": {
            "category_order": CATEGORIES,
            "month_order": MONTHS,
            "within_batch": "submittedDate ascending; first valid papers accepted",
            "target_per_batch": TARGET_PER_BATCH,
            "category_rule": "primary category must equal the batch category",
            "deduplication": "base arXiv ID, version suffix removed",
            "shortfall_rule": "recorded, not filled from other batches",
            "doc_id_order": "published time, then arXiv ID; assigned after cleaning",
            "known_limitation": "papers come from the start of each month",
        },
        "version_note": (
            "The date filter uses the original submission date (published). "
            "The saved title and abstract come from the version returned by "
            "arXiv at retrieval time (arxiv_version_id), which may be a later "
            "revision than the original submission."
        ),
        "target_documents": target,
        "final_documents": len(corpus),
        "total_shortfall": target - len(corpus),
        "shortfalls": [
            {k: c[k] for k in ("category", "month", "accepted", "shortfall")}
            for c in all_counts if c["shortfall"]
        ],
        "corpus_sha256": hashlib.sha256(corpus_text.encode("utf-8")).hexdigest(),
        "batches": batches,
    }

    # The corpus is written last: if it exists, the whole run succeeded.
    write_file(METADATA_FILE, json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    with COUNTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_counts[0]))
        writer.writeheader()
        writer.writerows(all_counts)
    write_file(CORPUS_FILE, corpus_text)

    print(f"\nSaved {len(corpus)} of {target} target papers to {CORPUS_FILE}")
    print(f"Total shortfall: {target - len(corpus)}")


# ---------------------------------------------------------------- command line


def main():
    parser = argparse.ArgumentParser(description="Collect the arXiv corpus.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true",
                      help="print the queries without using the network")
    mode.add_argument("--batch", nargs=2, metavar=("CATEGORY", "MONTH"),
                      help="fetch one batch only, e.g. --batch cs.CV 2025-01")
    args = parser.parse_args()

    if args.plan:
        for category in CATEGORIES:
            for month in MONTHS:
                print(build_query(category, month))
    elif args.batch:
        category, month = args.batch
        if category not in CATEGORIES or month not in MONTHS:
            parser.error("unknown category or month")
        accepted, counts, _ = collect_batch(category, month, set(), load_request_log())
        print_counts(counts)
        for paper in accepted:
            print(f"  {paper['arxiv_id']}  {paper['published'][:10]}  {paper['title'][:80]}")
    else:
        collect_corpus()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        sys.exit(f"ERROR: {error}")
