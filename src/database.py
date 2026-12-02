from pathlib import Path

import duckdb
import pandas as pd

from src.clean import clean_calendar, clean_listings, clean_reviews

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


def build_database(raw_dir, output_dir, snapshot, chunk_size=50_000):
    raw = pd.read_csv(raw_dir / "listings.csv.gz", dtype=str, keep_default_na=False)
    latitude = pd.to_numeric(raw["latitude"], errors="coerce")
    longitude = pd.to_numeric(raw["longitude"], errors="coerce")
    # Broad city bounds validate the dated San Diego source, not a precise city boundary.
    in_area = latitude.between(32.5, 33.2) & longitude.between(-117.4, -116.8)
    if not in_area.all():
        raise ValueError("Listing coordinates are missing or outside the San Diego area.")
    listings, listing_stats = clean_listings(raw, snapshot)
    if listings.empty:
        raise ValueError("No valid listings remain after cleaning.")
    stats = {"listings": listing_stats}
    listing_stats.update(
        {
            "first_scraped": str(listings.scraped_on.min().date()),
            "last_scraped": str(listings.scraped_on.max().date()),
            "latitude_range": [float(latitude.min()), float(latitude.max())],
            "longitude_range": [float(longitude.min()), float(longitude.max())],
            "missing_host_ids": int(listings.host_id.isna().sum()),
            "scope_counts": {
                str(k): int(v) for k, v in listings.model_scope.value_counts().items()
            },
        }
    )
    listing_ids = set(listings["listing_id"])
    with duckdb.connect(
        str(output_dir / "airbnb.duckdb"), config={"memory_limit": "1GB", "threads": 2}
    ) as db:
        db.register("listing_frame", listings)
        db.execute("CREATE TABLE listings AS SELECT * FROM listing_frame")
        db.unregister("listing_frame")
        db.execute("""
            CREATE TABLE review_rows (
                review_id BIGINT, listing_id BIGINT, review_date DATE,
                comment_length DOUBLE, sentiment DOUBLE, source_row BIGINT
            );
            CREATE TABLE calendar_rows (
                listing_id BIGINT, stay_date DATE, available BOOLEAN,
                price_usd DOUBLE, source_row BIGINT
            );
        """)
        for dataset, cleaner, table, keys in [
            ("reviews", clean_reviews, "review_rows", "review_id"),
            ("calendar", clean_calendar, "calendar_rows", "listing_id, stay_date"),
        ]:
            path = raw_dir / f"{dataset}.csv.gz"
            source_rows = rejected = 0
            if path.exists():
                chunks = pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunk_size)
                for chunk in chunks:
                    cleaned, invalid = cleaner(chunk, listing_ids)
                    cleaned["source_row"] = cleaned.index.astype("int64")
                    db.register("chunk", cleaned)
                    db.execute(f"INSERT INTO {table} BY NAME SELECT * FROM chunk")
                    db.unregister("chunk")
                    source_rows += len(chunk)
                    rejected += invalid
            # Deduplicate after all chunks, including repeated IDs across chunk boundaries.
            db.execute(f"""
                CREATE TABLE {dataset} AS
                SELECT * EXCLUDE (source_row) FROM {table}
                QUALIFY row_number() OVER (PARTITION BY {keys} ORDER BY source_row) = 1
            """)
            retained = db.execute(f"SELECT count(*) FROM {dataset}").fetchone()[0]
            stats[dataset] = {
                "source_rows": source_rows,
                "invalid_or_orphan_rows": rejected,
                "duplicate_rows": source_rows - rejected - retained,
                "retained_rows": retained,
            }
            db.execute(f"DROP TABLE {table}")
        for name in ["features.sql", "analysis.sql"]:
            db.execute((SQL_DIR / name).read_text())
        failures = db.execute((SQL_DIR / "checks.sql").read_text()).fetchall()
        if failures:
            raise ValueError(f"SQL checks failed: {failures}")
        for dataset, counts in stats.items():
            rejected = counts.get("invalid_key_or_date", counts.get("invalid_or_orphan_rows", 0))
            if (
                counts["source_rows"]
                and (rejected + counts["duplicate_rows"]) / counts["source_rows"] > 0.05
            ):
                raise ValueError(f"Over 5% of {dataset} rows were rejected. Counts: {counts}")
        features = db.execute("SELECT * FROM listing_features ORDER BY listing_id").df()
        features.to_parquet(output_dir / "listings.parquet", index=False)
        stats["reviews"]["after_cutoff"] = db.execute("""
            SELECT count(*) FROM reviews r JOIN listings l USING (listing_id)
            WHERE r.review_date > l.review_cutoff
        """).fetchone()[0]
        stats["reviews"].update(
            db.execute("""
            SELECT min(review_date)::VARCHAR AS first_date,
                   max(review_date)::VARCHAR AS last_date,
                   count(DISTINCT listing_id) AS listings_covered
            FROM reviews
        """)
            .df()
            .iloc[0]
            .to_dict()
        )
        stats["calendar"].update(
            db.execute("""
            SELECT count(DISTINCT listing_id) AS listings_covered,
                   count(price_usd) AS priced_rows,
                   min(stay_date)::VARCHAR AS first_date,
                   max(stay_date)::VARCHAR AS last_date
            FROM calendar
        """)
            .df()
            .iloc[0]
            .to_dict()
        )
        findings = {}
        for table in [
            "market_summary",
            "neighborhood_prices",
            "property_prices",
            "capacity_prices",
            "review_prices",
        ]:
            results = db.execute(f"SELECT * FROM {table}").df()
            results.to_csv(output_dir / f"{table}.csv", index=False)
            findings[table] = results
    return features, stats, findings
