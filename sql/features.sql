-- Aggregate before joining so one listing still produces exactly one feature row.
CREATE TABLE review_features AS
SELECT
    l.listing_id,
    count(r.review_id) AS review_count,
    count(r.comment_length) AS comment_count,
    avg(r.comment_length) AS avg_review_length,
    avg(r.sentiment) AS avg_sentiment,
    avg(CASE WHEN r.sentiment IS NOT NULL THEN (r.sentiment > 0)::INTEGER END) AS positive_review_share,
    max(r.review_date) AS latest_review_date,
    date_diff('day', max(r.review_date), l.review_cutoff) AS days_since_last_review
FROM listings l
LEFT JOIN reviews r
    ON l.listing_id = r.listing_id AND r.review_date <= l.review_cutoff
GROUP BY l.listing_id, l.review_cutoff;

CREATE TABLE listing_features AS
SELECT l.*, r.* EXCLUDE (listing_id)
FROM listings l
JOIN review_features r USING (listing_id);
