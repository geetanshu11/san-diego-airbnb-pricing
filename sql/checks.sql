WITH checks AS (
    SELECT 'duplicate listing IDs' AS problem, count(*) - count(DISTINCT listing_id) AS failures FROM listings
    UNION ALL
    SELECT 'duplicate review IDs', count(*) - count(DISTINCT review_id) FROM reviews
    UNION ALL
    SELECT 'orphan reviews', count(*) FROM reviews r
    LEFT JOIN listings l USING (listing_id) WHERE l.listing_id IS NULL
    UNION ALL
    SELECT 'orphan calendar rows', count(*) FROM calendar c
    LEFT JOIN listings l USING (listing_id) WHERE l.listing_id IS NULL
    UNION ALL
    SELECT 'listing rows lost or multiplied', abs(
        (SELECT count(*) FROM listings) - (SELECT count(*) FROM listing_features))
    UNION ALL
    SELECT 'duplicate feature rows', count(*) - count(DISTINCT listing_id) FROM listing_features
    UNION ALL
    SELECT 'invalid prices', count(*) FROM listing_features WHERE price_usd <= 0 OR NOT isfinite(price_usd)
    UNION ALL
    SELECT 'future review leakage', count(*) FROM listing_features
    WHERE latest_review_date > review_cutoff OR days_since_last_review < 0
    UNION ALL
    SELECT 'missing review history confused with zero days', count(*) FROM listing_features
    WHERE review_count = 0 AND (days_since_last_review IS NOT NULL OR avg_sentiment IS NOT NULL)
    UNION ALL
    SELECT 'incorrect neighborhood totals', abs(
        (SELECT count(*) FROM listings) - (SELECT sum(listings) FROM neighborhood_prices))
)
SELECT * FROM checks WHERE failures <> 0;
