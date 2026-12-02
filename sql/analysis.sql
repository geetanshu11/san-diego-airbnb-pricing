-- Medians use observed positive listing prices. All listings contribute to counts.
CREATE TABLE market_summary AS
SELECT
    count(*) AS listings,
    count(price_usd) AS priced_listings,
    count(DISTINCT neighborhood) AS neighborhoods,
    median(price_usd) AS median_usd,
    quantile_cont(price_usd, 0.95) AS p95_usd,
    max(price_usd) AS maximum_usd
FROM listing_features;

CREATE TABLE neighborhood_prices AS
SELECT
    neighborhood, count(*) AS listings, count(price_usd) AS priced_listings,
    quantile_cont(price_usd, 0.25) AS p25_usd,
    median(price_usd) AS median_usd,
    quantile_cont(price_usd, 0.75) AS p75_usd
FROM listing_features
GROUP BY neighborhood
ORDER BY priced_listings DESC, neighborhood;

CREATE TABLE property_prices AS
SELECT property_type, room_type, count(*) AS listings,
       count(price_usd) AS priced_listings, median(price_usd) AS median_usd
FROM listing_features
GROUP BY property_type, room_type
ORDER BY priced_listings DESC, property_type, room_type;

CREATE TABLE capacity_prices AS
SELECT accommodates, room_type, count(*) AS listings,
       count(price_usd) AS priced_listings, median(price_usd) AS median_usd
FROM listing_features
GROUP BY accommodates, room_type
ORDER BY accommodates, room_type;

CREATE TABLE review_prices AS
WITH grouped AS (
    SELECT *, CASE
        WHEN review_count = 0 THEN '0'
        WHEN review_count < 10 THEN '1-9'
        WHEN review_count < 50 THEN '10-49'
        WHEN review_count < 200 THEN '50-199'
        ELSE '200+'
    END AS review_group
    FROM listing_features
)
SELECT review_group, room_type, count(*) AS listings,
       count(price_usd) AS priced_listings, median(price_usd) AS median_usd,
       avg(avg_sentiment) AS average_word_score
FROM grouped
GROUP BY review_group, room_type
ORDER BY CASE review_group WHEN '0' THEN 0 WHEN '1-9' THEN 1 WHEN '10-49' THEN 2 WHEN '50-199' THEN 3 ELSE 4 END,
         room_type;
