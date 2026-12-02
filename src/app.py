import json
import os
from pathlib import Path

import duckdb
import joblib
import pandas as pd
import streamlit as st

from src.ingest import file_hash
from src.modeling import predict_price
from src.pipeline import current_result

st.set_page_config(page_title="San Diego Airbnb prices", layout="wide")
st.title("San Diego Airbnb prices")
st.caption(
    "Explore listing prices and estimate a nightly asking price from property characteristics."
)

folder = current_result(Path(os.getenv("AIRBNB_DATA", "data")))
if folder is None:
    st.info("Run the data pipeline first, then refresh this page. The README has the commands.")
    st.stop()


@st.cache_data
def read_results(result_folder):
    path = Path(result_folder)
    report = json.loads((path / "report.json").read_text())
    with duckdb.connect(str(path / "airbnb.duckdb"), read_only=True) as db:
        tables = {}
        for name in [
            "market_summary",
            "neighborhood_prices",
            "property_prices",
            "capacity_prices",
            "review_prices",
            "listing_features",
        ]:
            tables[name] = db.execute(f"SELECT * FROM {name}").df()
    return report, tables


@st.cache_resource
def read_model(result_folder, expected_hash):
    path = Path(result_folder) / "model.joblib"
    if file_hash(path) != expected_hash:
        raise ValueError("Saved model checksum changed. Rerun the pipeline.")
    return joblib.load(path)


report, tables = read_results(str(folder))
evaluation = report["model"]
summary = tables["market_summary"].iloc[0]
listings = tables["listing_features"]
st.caption(
    f"Inside Airbnb snapshot {report['snapshot']} · processed {report['completed_at'][:10]} · USD"
)
one, two, three = st.columns(3)
one.metric("Listings observed", f"{int(summary.listings):,}")
two.metric("Listings with a price", f"{int(summary.priced_listings):,}")
three.metric("Median nightly asking price", f"${summary.median_usd:,.0f}")

estimate, market, accuracy = st.tabs(["Estimate a price", "Explore prices", "Model and data"])
with market:
    st.subheader("Neighborhoods")
    minimum = st.slider("Minimum priced listings per neighborhood", 1, 200, 20)
    neighborhoods = tables["neighborhood_prices"]
    selected = neighborhoods.loc[neighborhoods.priced_listings >= minimum].sort_values(
        "median_usd", ascending=False
    )
    st.bar_chart(selected.head(15).set_index("neighborhood")["median_usd"], horizontal=True)
    st.dataframe(selected, hide_index=True)
    st.caption(
        "Each median uses listings with an observed price. Counts show how much evidence supports each comparison."
    )

    st.subheader("Property types")
    st.dataframe(tables["property_prices"], hide_index=True)
    room = st.selectbox(
        "Room type for capacity and review comparisons",
        sorted(listings.room_type.dropna().unique()),
        key="analysis_room",
    )
    st.subheader("Accommodation capacity")
    capacity = tables["capacity_prices"]
    capacity = capacity.loc[capacity.room_type.eq(room)].set_index("accommodates")
    st.bar_chart(capacity["median_usd"])
    st.dataframe(capacity, hide_index=False)
    st.subheader("Review history")
    reviews = tables["review_prices"]
    st.dataframe(reviews.loc[reviews.room_type.eq(room)], hide_index=True)
    st.caption(
        "These are observed associations. Property size, location and listing age can also differ between groups."
    )
    st.download_button(
        "Download clean listings",
        (folder / "listings.parquet").read_bytes(),
        "san_diego_listings.parquet",
    )

with estimate:
    model = read_model(str(folder), report["files"]["model.joblib"])
    st.write(
        "**Residential short stays:** 1–8 guests, 0–4 bedrooms, 0.5–4 bathrooms, minimum stay 1–30 nights."
    )
    st.caption(
        "Homes, apartments and residential private rooms. Hotels, serviced apartments and unusual property types are outside this estimator's scope."
    )
    room_type = st.selectbox(
        "Room type", sorted({room for room, _ in model["property_pairs"]}), key="estimate_room"
    )
    properties = sorted(kind for room, kind in model["property_pairs"] if room == room_type)
    inputs, result = st.columns([2, 1], gap="large")
    with inputs, st.form("estimate"):
        left, right = st.columns(2)
        neighborhoods = model["neighborhoods"]
        neighborhood = left.selectbox(
            "Neighborhood",
            neighborhoods,
            index=neighborhoods.index("Pacific Beach") if "Pacific Beach" in neighborhoods else 0,
        )
        property_type = left.selectbox(
            "Property type",
            properties,
            index=properties.index("Entire home") if "Entire home" in properties else 0,
        )
        guests = left.number_input("Guests accommodated", min_value=1, max_value=8, value=4)
        bedrooms = left.number_input("Bedrooms", min_value=0, max_value=4, value=2)
        bathrooms = right.number_input(
            "Bathrooms", min_value=0.5, max_value=4.0, value=1.0, step=0.5
        )
        beds = right.number_input("Beds", min_value=0, max_value=16, value=2)
        minimum_nights = right.number_input("Minimum nights", min_value=1, max_value=30, value=2)
        with st.expander("Optional host and review details"):
            superhost = st.selectbox(
                "Superhost", [None, "Yes", "No"], format_func=lambda value: value or "Unknown"
            )
            response_rate = st.number_input(
                "Host response rate (%)", min_value=0.0, max_value=100.0, value=None
            )
            review_count = st.number_input("Number of reviews", min_value=0, value=None)
            recency = st.number_input(
                "Days since last review at this snapshot", min_value=0, value=None
            )
            word_score = st.number_input(
                "Average review word score",
                min_value=-1.0,
                max_value=1.0,
                value=None,
                help="The project's simple English word score. Leave empty if unknown.",
            )
        submitted = st.form_submit_button("Estimate nightly price", type="primary")
    with result:
        st.subheader("Nightly asking price")
        if submitted:
            record = dict(
                neighborhood=neighborhood,
                room_type=room_type,
                property_type=property_type,
                accommodates=guests,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                beds=beds,
                minimum_nights=minimum_nights,
                superhost=superhost,
                host_response_rate=response_rate,
                review_count=review_count,
                days_since_last_review=recency,
                avg_sentiment=word_score,
            )
            try:
                price = predict_price(model, record)
                st.metric("Estimated nightly asking price", f"${price:,.0f}")
                comparison = listings.loc[
                    listings.model_scope.eq("Supported")
                    & listings.neighborhood.eq(neighborhood)
                    & listings.room_type.eq(room_type)
                    & listings.price_usd.notna()
                ]
                if len(comparison):
                    st.metric(
                        "Neighborhood / room-type median", f"${comparison.price_usd.median():,.0f}"
                    )
                    st.caption(
                        f"{len(comparison):,} priced residential listings in {neighborhood}. Sizes vary; this is a comparison, not a valuation."
                    )
                    if len(comparison) < 10:
                        st.warning(
                            "Fewer than 10 comparable listings; treat this median cautiously."
                        )
                else:
                    st.info("No priced residential listings for this neighborhood and room type.")
                st.caption(
                    f"{evaluation['chosen_model']} · held-out MAE ${evaluation['test']['mae_usd']:,.0f}. Individual errors can be larger."
                )
            except ValueError as error:
                st.error(str(error))
        else:
            st.info("Enter listing details and select Estimate nightly price.")
        low, high = evaluation["training_price_range_usd"]
        st.caption(
            f"Training prices: ${low:,.0f}–${high:,.0f}. Predictions stay within this range. Rare expensive properties remain uncertain."
        )
    st.caption(
        "Location describes neighborhood differences; room type and size describe the space. Optional review and host details describe the listing's history; missing values use training defaults."
    )
    st.caption(
        "This estimates asking prices at the recorded snapshot, not today's market. It does not guarantee bookings, occupancy, revenue or optimal pricing. Fees and seasonal demand are unobserved."
    )

with accuracy:
    st.subheader("Measured model performance")
    st.write(f"Selected model — **{evaluation['chosen_model']}**")
    st.dataframe(pd.DataFrame(evaluation["validation"]).T.rename_axis("Validation candidate"))
    st.dataframe(
        pd.DataFrame(
            {
                "Selected model on test": evaluation["test"],
                "Median baseline on test": evaluation["test_baseline"],
            }
        ).T
    )
    st.write(
        f"Split sizes — {evaluation['split_rows']['train']:,} training, {evaluation['split_rows']['validation']:,} validation, {evaluation['split_rows']['test']:,} test listings."
    )
    st.write(
        "MAE is the average absolute dollar error; RMSE penalizes large mistakes more. "
        "Selection uses validation MAE. Every test listing in the predefined residential market is scored."
    )
    st.write(evaluation["scope"]["rule"])
    st.write(
        f"{evaluation['scope']['eligible_priced_rows']:,} priced listings qualify for modeling. "
        "Excluded listings remain in the full-market analysis. No price threshold selects the market. "
        "Hosts are disjoint across training, validation and test, and all preprocessing is fitted on training only. "
        "Training uses uncapped log prices. This is a same-snapshot test on unseen hosts, not a future-price forecast."
    )
    st.subheader("Data coverage")
    calendar = report["quality"]["calendar"]
    st.write(
        f"Calendar coverage — {calendar['listings_covered']:,} listings, {calendar['retained_rows']:,} daily rows, {calendar['priced_rows']:,} quoted prices."
    )
    st.write(
        "Calendar fields are excluded from the model. Unavailable nights can include host blocks. Review features use only reviews on or before the earlier of the listing scrape date and snapshot date."
    )
    st.write(
        "Missing listing prices remain in supply counts and are excluded from training. The English review word score misses context and other languages. Predictions for unusual properties and very expensive listings are less reliable."
    )
    with st.expander("Source files and cleaning counts"):
        st.json({"source": report["source"], "quality": report["quality"]})
    st.caption(
        "Source — Inside Airbnb, CC BY 4.0. Based on the Group 10 academic notebook retained under notebooks/legacy/."
    )
