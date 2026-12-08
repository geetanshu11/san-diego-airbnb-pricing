# San Diego Airbnb Pricing

A data pipeline and nightly price estimator for Airbnb listings in San Diego. This personal project builds on a Group 10 project completed for the Applications of AI course in the MSBA program at UMass Amherst.

## Features

- Collects, cleans and validates listings and reviews.
- Stores processed data in DuckDB and Parquet.
- Analyzes neighborhood prices and listing characteristics.
- Compares regression models and estimates nightly asking prices.
- Displays analysis and predictions in Streamlit.

## Tech stack

Python, SQL, DuckDB, Parquet, scikit-learn, Streamlit and Docker.

## Run locally

Start Docker Desktop with WSL 2 and run:

```powershell
docker compose build
docker compose run --rm app python -m src.pipeline
docker compose up -d
```

Open http://localhost:8503. The first run downloads the source files.

Stop with `docker compose down`.

## Data

[Inside Airbnb San Diego](https://insideairbnb.com/get-the-data/), June 21, 2025 snapshot: 12,959 listings and 852,436 reviews. Source data and test fixtures are derived from Inside Airbnb under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with cleaning and aggregation applied.

The selected linear regression model recorded a held-out MAE of $78.44. It estimates asking prices for supported entire homes and private rooms within the historical snapshot, not future prices, occupancy or revenue. Limited calendar coverage does not support daily price forecasts.

The original course notebook is in `notebooks/legacy/`.
