import gzip
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import requests

from src import ingest


@pytest.mark.parametrize("snapshot", ["2025-02-30", "2025-6-21", "../2025-06-21", "9999-01-01"])
def test_bad_snapshot_dates(snapshot):
    with pytest.raises(ValueError):
        ingest.check_date(snapshot)


def test_archive_reuse_and_checksum(raw_snapshot, tmp_path, monkeypatch):
    path, original = raw_snapshot
    monkeypatch.setattr(
        ingest, "download_file", lambda *args: pytest.fail("Archive replay used the network")
    )
    assert ingest.archive_snapshot(tmp_path, ingest.DEFAULT_SNAPSHOT) == (path, original)
    with (path / "listings.csv.gz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        ingest.archive_snapshot(tmp_path, ingest.DEFAULT_SNAPSHOT)


def test_invalid_file_never_commits(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ingest,
        "download_file",
        lambda url, path: path.write_bytes(gzip.compress(b"id,price\n1,22\n")),
    )
    with pytest.raises(ValueError, match="header"):
        ingest.archive_snapshot(tmp_path, ingest.DEFAULT_SNAPSHOT)
    assert not (tmp_path / "raw" / ingest.DEFAULT_SNAPSHOT / "manifest.json").exists()


def test_truncated_gzip_is_rejected(tmp_path):
    path = tmp_path / "reviews.csv.gz"
    path.write_bytes(gzip.compress(b"id,listing_id,date,comments\n1,2,2025-01-01,good\n")[:-4])
    with pytest.raises(EOFError):
        ingest.check_file(path, "reviews")


def test_interrupted_download_retries_from_start(tmp_path, monkeypatch):
    first = Mock(status_code=200)
    first.raise_for_status.return_value = None
    first.iter_content.side_effect = requests.ConnectionError("cut connection")
    second = Mock(status_code=200)
    second.raise_for_status.return_value = None
    second.iter_content.return_value = [b"complete"]
    responses = iter([first, second])
    monkeypatch.setattr(
        ingest.requests, "get", lambda *args, **kwargs: nullcontext(next(responses))
    )
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)
    destination = tmp_path / "download.gz"
    ingest.download_file("https://example.test/file.gz", destination)
    assert destination.read_bytes() == b"complete"


def test_missing_calendar_is_recorded(raw_snapshot, tmp_path, monkeypatch):
    original_download = ingest.download_file

    def no_calendar(url, destination):
        if url.endswith("calendar.csv.gz"):
            response = requests.Response()
            response.status_code = 404
            raise requests.HTTPError(response=response)
        original_download(url, destination)

    monkeypatch.setattr(ingest, "download_file", no_calendar)
    _, manifest = ingest.archive_snapshot(tmp_path / "without-calendar", ingest.DEFAULT_SNAPSHOT)
    assert manifest["missing"] == ["calendar"]
    assert set(manifest["files"]) == {"listings", "reviews"}
