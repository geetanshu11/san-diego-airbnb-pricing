import gzip
from pathlib import Path

import pandas as pd
import pytest

from src import ingest
from src.database import build_database

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def raw_snapshot(tmp_path, monkeypatch):
    def local_download(url, destination):
        filename = url.rsplit("/", 1)[-1].removesuffix(".gz")
        destination.write_bytes(gzip.compress((FIXTURES / filename).read_bytes(), mtime=0))

    monkeypatch.setattr(ingest, "download_file", local_download)
    return ingest.archive_snapshot(tmp_path, ingest.DEFAULT_SNAPSHOT)


@pytest.fixture(scope="module")
def feature_data(tmp_path_factory):
    path = tmp_path_factory.mktemp("features")
    for source in FIXTURES.glob("*.csv"):
        (path / (source.name + ".gz")).write_bytes(gzip.compress(source.read_bytes(), mtime=0))
    features, _, _ = build_database(path, path, ingest.DEFAULT_SNAPSHOT)
    return features


@pytest.fixture
def raw_listings():
    return pd.read_csv(FIXTURES / "listings.csv", dtype=str, keep_default_na=False)
