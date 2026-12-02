import csv
import gzip
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

BASE_URL = "https://data.insideairbnb.com/united-states/ca/san-diego"
DEFAULT_SNAPSHOT = "2025-06-21"
REQUIRED_COLUMNS = {
    "listings": {
        "id",
        "host_id",
        "last_scraped",
        "latitude",
        "longitude",
        "minimum_nights",
        "bedrooms",
        "price",
        "neighbourhood_cleansed",
        "room_type",
        "property_type",
        "accommodates",
    },
    "reviews": {"id", "listing_id", "date", "comments"},
    "calendar": {"listing_id", "date", "available"},
}


def check_date(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Snapshot must use YYYY-MM-DD.")
    if date.fromisoformat(value) > date.today():
        raise ValueError("Snapshot cannot be in the future.")
    return value


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, dataset):
    # Also read to EOF so truncated gzip downloads fail before being archived.
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        missing = REQUIRED_COLUMNS[dataset] - set(header)
        if missing or len(header) != len(set(header)):
            raise ValueError(f"Invalid {dataset} header. Missing columns: {sorted(missing)}")
        while stream.read(1024 * 1024):
            pass
    return header


def download_file(url, destination):
    for attempt in range(3):
        try:
            with requests.get(
                url, stream=True, timeout=(10, 120), allow_redirects=False
            ) as response:
                response.raise_for_status()
                if response.status_code != 200:
                    raise ValueError(f"Unexpected HTTP {response.status_code} for {url}")
                with destination.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        output.write(block)
            return
        except requests.RequestException as error:
            status = error.response.status_code if error.response is not None else None
            if attempt == 2 or (
                status is not None and status not in {408, 429, 500, 502, 503, 504}
            ):
                raise
            time.sleep(2**attempt)


def archive_snapshot(data_dir, snapshot):
    check_date(snapshot)
    raw_dir = Path(data_dir) / "raw" / snapshot
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["snapshot"] != snapshot
            or not {"listings", "reviews"} <= manifest["files"].keys()
        ):
            raise ValueError("Raw manifest has the wrong date or missing required files.")
        for dataset, info in manifest["files"].items():
            path = raw_dir / f"{dataset}.csv.gz"
            expected_url = f"{BASE_URL}/{snapshot}/data/{dataset}.csv.gz"
            if dataset not in REQUIRED_COLUMNS or info["url"] != expected_url:
                raise ValueError("Raw manifest has an unexpected source.")
            if file_hash(path) != info["sha256"]:
                raise ValueError(f"Raw checksum changed for {dataset}. Restore the original file.")
        return raw_dir, manifest

    manifest = {
        "city": "San Diego, California, United States",
        "snapshot": snapshot,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "files": {},
        "missing": [],
    }
    with tempfile.TemporaryDirectory(dir=raw_dir, prefix="download-") as temp:
        for dataset in REQUIRED_COLUMNS:
            url = f"{BASE_URL}/{snapshot}/data/{dataset}.csv.gz"
            saved = raw_dir / f"{dataset}.csv.gz"
            incoming = Path(temp) / saved.name
            if saved.exists():
                incoming = saved  # A previous interrupted run may have finished this file.
            else:
                print(f"Downloading {dataset} for {snapshot}...", flush=True)
                try:
                    download_file(url, incoming)
                except requests.HTTPError as error:
                    if dataset == "calendar" and error.response.status_code in {404, 410}:
                        manifest["missing"].append("calendar")
                        continue
                    raise
            columns = check_file(incoming, dataset)
            checksum = file_hash(incoming)
            if incoming != saved:
                try:
                    os.link(incoming, saved)
                except FileExistsError:
                    if file_hash(saved) != checksum:
                        raise ValueError(f"Conflicting source bytes for {dataset}.") from None
            manifest["files"][dataset] = {
                "url": url,
                "sha256": checksum,
                "bytes": saved.stat().st_size,
                "columns": columns,
            }
        temporary_manifest = Path(temp) / "manifest.json"
        temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary_manifest, manifest_path)
    return raw_dir, manifest
