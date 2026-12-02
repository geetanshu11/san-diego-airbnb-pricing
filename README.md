# San Diego Airbnb Pricing

A data pipeline and nightly price estimator for San Diego Airbnb listings. The project uses Python and SQL to clean listings and reviews, store the results in DuckDB and Parquet, compare prediction models and display the results in Streamlit. This personal project builds on a Group 10 project completed for the Applications of AI course in the MSBA program at UMass Amherst. The earlier notebook is in `notebooks/legacy/` (with minor comment and wording edits).

Inside Airbnb → Python → DuckDB / Parquet → scikit-learn → Streamlit

![Neighborhood prices and model results](docs/images/results.png)

## Run locally

Start Docker Desktop with WSL 2. Open PowerShell in the extracted or cloned project folder:

```powershell
docker compose build
docker compose run --rm app python -m src.pipeline
docker compose up -d
```

Open http://localhost:8503. The first run downloads about 98 MiB. Later runs check and reuse the downloaded files in `data/raw/2025-06-21/`. The `data/` folder persists between runs and is excluded from Git.

Stop the application with `docker compose down`. If port 8503 is in use, change the host port in `compose.yaml`.

## Data

[Inside Airbnb San Diego](https://insideairbnb.com/get-the-data/), June 21, 2025 snapshot:

- [Listings](https://data.insideairbnb.com/united-states/ca/san-diego/2025-06-21/data/listings.csv.gz)
- [Reviews](https://data.insideairbnb.com/united-states/ca/san-diego/2025-06-21/data/reviews.csv.gz)
- [Calendar](https://data.insideairbnb.com/united-states/ca/san-diego/2025-06-21/data/calendar.csv.gz)

| Data | Recorded coverage |
|---|---|
| Listings | 12,959 (11,604 with prices) |
| Reviews | 852,436 across 10,736 listings |
| Calendar | 78,475 rows across 215 listings; no quoted prices |

Downloads use retries, required-column checks and gzip validation. A manifest records URLs, retrieval times, sizes and SHA-256 checksums. Reviews are joined using integer listing IDs and aggregated before joining. Features exclude 123 reviews after the earlier of the listing scrape date and snapshot date. Listings without prices are still counted in supply totals. Calendar coverage is too limited to support daily price forecasts; unavailable nights do not establish bookings.

To process a different available snapshot:

```powershell
docker compose run --rm app python -m src.pipeline --snapshot YYYY-MM-DD
```

The results below describe the June 2025 snapshot only. Keep the downloaded archive if exact reproduction is important; older upstream snapshots may become unavailable.

## Findings

- Median nightly asking price: $211 overall, $236 for entire homes/apartments and $84 for private rooms.
- Neighborhoods with at least 100 priced listings: La Jolla ($423 median), Mission Bay ($409) and Pacific Beach ($282).
- Entire-home medians rise from $128 for two guests to $192 for four and $430.50 for eight.
- Entire homes with 200+ reviews have a $180 median, compared with $274 for 10–49 reviews. This is an association, not a causal effect.

## Price estimator

The estimator covers residential entire homes and private rooms for 1–8 guests, 0–4 bedrooms, 0.5–4 bathrooms and minimum stays of 1–30 nights. It excludes unsupported property types and missing required inputs, not listings based on price. The warehouse retains all listings, including 104 listings priced at $40,000 or more across five hosts; these unusual values could not be verified as errors.

Of 7,088 supported listings, 6,741 have prices. Training, validation and test sets contain 3,910, 1,523 and 1,308 listings respectively. Hosts do not overlap across splits (seed 42). Preprocessing is fitted on training data only. Models use `log1p(price)` and predictions are bounded to the training price range of $22–$2,324. Test prices are not capped and reach $4,825.

| Candidate | Validation MAE | Validation RMSE |
|---|---:|---:|
| Median baseline | $141.33 | $220.48 |
| Linear Regression | $78.17 | $139.04 |
| Gradient Boosting | $78.27 | $137.62 |

Linear Regression is selected using validation MAE.

| Held-out test (1,308 listings) | MAE | RMSE | R² | Median absolute error |
|---|---:|---:|---:|---:|
| Median baseline | $128.94 | $238.47 | −0.057 | $82.00 |
| Linear Regression | $78.44 | $186.57 | 0.353 | $38.83 |

These results measure unseen hosts within the same snapshot, not future prices. The earlier full-market model used a different evaluation (MAE $486, R² 0.063); its scores are not directly comparable. Expensive properties can have large prediction errors. Hotels, unusual properties, large homes and long stays are outside the estimator's scope.

![Streamlit price estimator](docs/images/price-estimator.png)

Example: a two-bedroom entire home in Pacific Beach for four guests, with one bathroom, two beds and a two-night minimum, has an estimated asking price of $345 per night. The median of 654 residential entire-home listings in the neighborhood is $289.50. That comparison includes different property sizes.

The model estimates asking prices from one historical snapshot, not occupancy, revenue or optimal prices. Fees and seasonal demand are not observed. The review word score is a basic English-language proxy, not full sentiment analysis.

## Project structure

| Path | Contents |
|---|---|
| `src/` | Ingestion, cleaning, database, modeling, pipeline and Streamlit app |
| `sql/` | Feature aggregation, analysis and data checks |
| `tests/` | Tests and small real-data fixtures |
| `notebooks/legacy/` | Earlier Group 10 academic notebook |
| `docs/images/` | Results chart and application screenshot |
| `data/` | Downloaded files and generated results (not tracked in Git) |

Each run produces a DuckDB database, clean Parquet, five analytical CSVs, held-out predictions, a saved model and a JSON report with source information, quality counts, metrics and checksums. A failed run leaves the previous complete result active.

## Checks

```powershell
docker compose run --rm app python -m pytest -q
docker compose run --rm app ruff check .
docker compose run --rm app ruff format --check .
```

Earlier verification recorded 25 passing tests, lint and format checks, full ingestion and replay, host split checks, model metrics and a working Streamlit app on Windows 11. GitHub Actions is configured, but remote CI success has not been independently confirmed. These checks were not rerun for the documentation cleanup.

## Attribution

Data and the 180-listing test fixtures are derived from Inside Airbnb under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Fixtures retain up to three actual reviews/calendar rows per selected listing. Cleaning and review aggregation are project modifications. See [data assumptions](https://insideairbnb.com/data-assumptions/). The earlier Group 10 academic notebook is retained with its original results and modeling approach.
