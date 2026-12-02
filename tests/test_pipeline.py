import gzip
import json

import duckdb
import pandas as pd
import pytest

from src import pipeline
from src.database import SQL_DIR, build_database
from src.ingest import DEFAULT_SNAPSHOT


def test_sql_counts_review_cutoff_and_duplicates(raw_snapshot, tmp_path):
    raw_dir, _ = raw_snapshot
    reviews = pd.read_csv(raw_dir / "reviews.csv.gz", dtype=str, keep_default_na=False)
    listings = pd.read_csv(raw_dir / "listings.csv.gz", dtype=str, keep_default_na=False)
    listing_id = reviews.iloc[0].listing_id
    listings.loc[listings.id.eq(listing_id), "last_scraped"] = "2025-06-19"
    listings.to_csv(raw_dir / "listings.csv.gz", index=False)
    # A duplicate lands in another chunk, and a new future review must not become a feature.
    future = reviews.iloc[[0]].assign(id="9000000000000000000", date="2025-06-20")
    reviews = pd.concat([reviews, reviews.iloc[[0]], future], ignore_index=True)
    reviews.to_csv(raw_dir / "reviews.csv.gz", index=False)
    output = tmp_path / "output"
    output.mkdir()
    features, counts, _ = build_database(raw_dir, output, DEFAULT_SNAPSHOT, chunk_size=71)
    assert len(features) == len(listings)
    assert counts["reviews"]["duplicate_rows"] == 1
    assert counts["reviews"]["after_cutoff"] >= 1
    assert features.price_usd.isna().sum() == listings.price.eq("").sum()
    assert features.model_scope.eq("Supported").any()
    assert features.model_scope.ne("Supported").any()
    row = features.loc[features.listing_id.eq(int(listing_id))].iloc[0]
    assert row.latest_review_date <= pd.Timestamp("2025-06-19")
    with duckdb.connect(str(output / "airbnb.duckdb"), read_only=True) as db:
        assert db.execute((SQL_DIR / "checks.sql").read_text()).fetchall() == []
        assert db.execute("SELECT sum(listings) FROM neighborhood_prices").fetchone()[0] == len(
            listings
        )
        assert db.execute("SELECT count(*) FROM listing_features").fetchone()[0] == len(
            pd.read_parquet(output / "listings.parquet")
        )


def test_no_reviews_and_no_calendar(raw_snapshot, tmp_path):
    raw_dir, _ = raw_snapshot
    (raw_dir / "reviews.csv.gz").write_bytes(gzip.compress(b"id,listing_id,date,comments\n"))
    (raw_dir / "calendar.csv.gz").unlink()
    output = tmp_path / "empty-children"
    output.mkdir()
    frame, quality, _ = build_database(raw_dir, output, DEFAULT_SNAPSHOT)
    assert frame.review_count.eq(0).all()
    assert frame[["days_since_last_review", "avg_sentiment"]].isna().all().all()
    assert quality["calendar"]["source_rows"] == 0


def test_repeatable_run_and_failure_keeps_last_result(raw_snapshot, tmp_path, monkeypatch):
    first = pipeline.run_pipeline(tmp_path, DEFAULT_SNAPSHOT)
    second = pipeline.run_pipeline(tmp_path, DEFAULT_SNAPSHOT)
    one = json.loads((first / "report.json").read_text())
    two = json.loads((second / "report.json").read_text())
    assert one["quality"] == two["quality"]
    assert one["model"]["chosen_model"] == two["model"]["chosen_model"]
    assert one["model"]["split_rows"] == two["model"]["split_rows"]
    assert one["model"]["test"] == pytest.approx(two["model"]["test"])
    for name, scores in one["model"]["validation"].items():
        assert scores == pytest.approx(two["model"]["validation"][name])
    pd.testing.assert_frame_equal(
        pd.read_parquet(first / "listings.parquet"), pd.read_parquet(second / "listings.parquet")
    )
    pointer = (tmp_path / "current.json").read_bytes()

    def broken_train(*args):
        raise RuntimeError("injected training failure")

    monkeypatch.setattr(pipeline, "train_model", broken_train)
    with pytest.raises(RuntimeError, match="injected"):
        pipeline.run_pipeline(tmp_path, DEFAULT_SNAPSHOT)
    assert (tmp_path / "current.json").read_bytes() == pointer
    assert pipeline.current_result(tmp_path) == second
    assert not list(tmp_path.glob("working-*"))


def test_wrong_city_source_is_rejected(raw_snapshot, tmp_path):
    raw_dir, _ = raw_snapshot
    listings = pd.read_csv(raw_dir / "listings.csv.gz", dtype=str, keep_default_na=False)
    listings.loc[0, "latitude"] = "42.36"
    listings.to_csv(raw_dir / "listings.csv.gz", index=False)
    with pytest.raises(ValueError, match="San Diego"):
        build_database(raw_dir, tmp_path, DEFAULT_SNAPSHOT)
