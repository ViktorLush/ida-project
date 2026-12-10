#!/usr/bin/env python3
"""Download the original Drug Consumption dataset into data/raw/.

Primary source: University of Leicester Figshare collection listed in AGENTS.md.
Raw files are written unchanged. Checksums are verified against the Figshare
file records retrieved on 2026-12-09.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

USER_AGENT = "ida-drug-consumption-setup/0.1 (course project; reproducible download)"

# Instructor-provided Figshare collection:
# https://figshare.le.ac.uk/collections/Drug_consumption_collected_online_in_2011-2012/4337687
FILES = [
    {
        "name": "Quantified.csv",
        "url": "https://ndownloader.figshare.com/files/14090258",
        "md5": "6632c6231c769d583f94dc14e188d357",
        "article": "https://doi.org/10.25392/leicester.data.7588409.v2",
        "description": "Quantified categorical attributes (primary analysis file).",
    },
    {
        "name": "DBDescription.pdf",
        "url": "https://ndownloader.figshare.com/files/14090264",
        "md5": "7470e9ddc831f63b1ccd6a0c13217b50",
        "article": "https://doi.org/10.25392/leicester.data.7588412.v2",
        "description": "Source documentation of attributes and category codes.",
    },
    {
        "name": "Original.csv",
        "url": "https://ndownloader.figshare.com/files/14090279",
        "md5": "9662383f8de4744b80a904c9bf32806d",
        "article": "https://doi.org/10.25392/leicester.data.7588415.v1",
        "description": "Original (nominal) attribute values; kept for code mapping.",
    },
]


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        payload = response.read()
        source_url = response.geturl()
        status = getattr(response, "status", None)
    destination.write_bytes(payload)
    print(f"  HTTP {status} -> {destination.name} ({len(payload)} bytes)")
    print(f"  resolved URL: {source_url}")


def write_retrieval_record(records: list[dict]) -> Path:
    record_path = RAW_DIR / "retrieval.json"
    payload = {
        "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collection": {
            "title": "Drug consumption, collected online in 2011-2012",
            "url": "https://figshare.le.ac.uk/collections/Drug_consumption_collected_online_in_2011-2012/4337687",
            "doi": "10.25392/leicester.data.c.4337687.v1",
        },
        "license": {
            "name": "CC BY 4.0",
            "url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "files": records,
        "procedure": [
            "Read AGENTS.md listed sources.",
            "Resolved the Figshare collection to three public articles via the Figshare API.",
            "Downloaded Quantified.csv, DBDescription.pdf and Original.csv from the Figshare file URLs.",
            "Verified MD5 checksums against Figshare file records.",
            "Left downloaded files unmodified.",
        ],
        "alternative_sources_not_used_for_primary_file": [
            "https://archive.ics.uci.edu/dataset/373/drug-consumption-quantified",
            "https://archive.ics.uci.edu/static/public/373/drug+consumption+quantified.zip",
        ],
    }
    record_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return record_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a matching checksum is already present.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for spec in FILES:
        path = RAW_DIR / spec["name"]
        print(f"== {spec['name']}")
        if path.exists() and not args.force:
            actual = md5sum(path)
            if actual == spec["md5"]:
                print(f"  already present, MD5 OK ({actual})")
                records.append({**spec, "path": str(path.relative_to(PROJECT_ROOT)), "md5_ok": True})
                continue
            print(f"  existing file MD5 mismatch: {actual} != {spec['md5']}; re-downloading")

        try:
            download(spec["url"], path)
        except urllib.error.URLError as exc:
            print(f"ERROR: failed to download {spec['name']}: {exc}", file=sys.stderr)
            return 1

        actual = md5sum(path)
        if actual != spec["md5"]:
            print(
                f"ERROR: MD5 mismatch for {spec['name']}: got {actual}, expected {spec['md5']}",
                file=sys.stderr,
            )
            return 1
        print(f"  MD5 OK ({actual})")
        records.append({**spec, "path": str(path.relative_to(PROJECT_ROOT)), "md5_ok": True})

    record_path = write_retrieval_record(records)
    print(f"Wrote {record_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
