import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clean import prediction_scope

SEED = 42
CATEGORIES = ["room_type", "property_type", "neighborhood", "superhost"]
NUMBERS = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "host_response_rate",
    "review_count",
    "days_since_last_review",
    "avg_sentiment",
]
FEATURES = CATEGORIES + NUMBERS


def feature_frame(frame):
    result = frame.loc[:, FEATURES].copy()
    for name in CATEGORIES:
        result[name] = result[name].astype(object).where(result[name].notna(), np.nan)
    for name in NUMBERS:
        result[name] = pd.to_numeric(result[name], errors="raise").astype(float)
        if np.isinf(result[name]).any():
            raise ValueError(f"Infinite value in {name}.")
    return result


def split_data(frame):
    if frame["listing_id"].duplicated().any():
        raise ValueError("Training requires one row per listing from one snapshot.")
    frame = frame.sort_values("listing_id")
    eligible = frame.loc[
        prediction_scope(frame).eq("Supported")
        & frame["price_usd"].gt(0)
        & frame["host_id"].notna()
    ].copy()
    if not np.isfinite(eligible["price_usd"]).all():
        raise ValueError("Training prices must be finite.")
    if len(eligible) < 50 or eligible.host_id.nunique() < 10:
        raise ValueError("At least 50 priced supported listings from 10 hosts are needed.")
    # A host's repeated/similar properties must never appear on both sides of a split.
    train_index, remaining_index = next(
        GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=SEED).split(
            eligible, groups=eligible.host_id
        )
    )
    train, remaining = eligible.iloc[train_index], eligible.iloc[remaining_index]
    validation_index, test_index = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED).split(
            remaining, groups=remaining.host_id
        )
    )
    validation, test = remaining.iloc[validation_index], remaining.iloc[test_index]
    return train, validation, test


def preprocessor():
    categories = Pipeline(
        [
            (
                "fill",
                SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True),
            ),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numbers = Pipeline(
        [
            (
                "fill",
                SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
            ),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [("categories", categories, CATEGORIES), ("numbers", numbers, NUMBERS)]
    )


def predict_dollars(pipeline, frame, price_range):
    predictions = pipeline.predict(feature_frame(frame))
    if not np.isfinite(predictions).all():
        raise ValueError("The model returned a non-finite prediction.")
    return np.expm1(np.clip(predictions, *np.log1p(price_range)))


def metrics(actual, predicted):
    return {
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "rmse_usd": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
        "median_absolute_error_usd": float(median_absolute_error(actual, predicted)),
    }


def train_model(frame):
    train, validation, test = split_data(frame)
    price_range = (float(train.price_usd.min()), float(train.price_usd.max()))
    median = float(train["price_usd"].median())
    candidates = {
        "Median baseline": DummyRegressor(strategy="constant", constant=np.log1p(median)),
        "Linear Regression": LinearRegression(),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }
    fitted, scores = {}, {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocess", preprocessor()), ("model", estimator)])
        pipeline.fit(feature_frame(train), np.log1p(train["price_usd"]))
        fitted[name] = pipeline
        scores[name] = metrics(
            validation["price_usd"], predict_dollars(pipeline, validation, price_range)
        )
    chosen = min(scores, key=lambda name: scores[name]["mae_usd"])
    predictions = predict_dollars(fitted[chosen], test, price_range)
    baseline = predict_dollars(fitted["Median baseline"], test, price_range)
    evaluation = {
        "chosen_model": chosen,
        "seed": SEED,
        "selection_metric": "validation MAE",
        "training_price_range_usd": price_range,
        "training_median_usd": median,
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "split_hosts": {
            name: part.host_id.nunique()
            for name, part in [("train", train), ("validation", validation), ("test", test)]
        },
        "scope": {
            "warehouse_rows": len(frame),
            "supported_rows": int(prediction_scope(frame).eq("Supported").sum()),
            "eligible_priced_rows": len(train) + len(validation) + len(test),
            "rule": "Residential entire homes/private rooms; 1–8 guests, 0–4 bedrooms, 0.5–4 bathrooms, minimum stay 1–30 nights. No price exclusion.",
        },
        "validation": scores,
        "test": metrics(test["price_usd"], predictions),
        "test_baseline": metrics(test["price_usd"], baseline),
        "features": FEATURES,
    }
    model = {
        "pipeline": fitted[chosen],
        "price_range": price_range,
        "name": chosen,
        "neighborhoods": sorted(train.neighborhood.dropna().unique()),
        "property_pairs": sorted(set(zip(train.room_type, train.property_type))),
    }
    test_predictions = test[["listing_id", "host_id", "price_usd"]].copy()
    test_predictions["prediction_usd"] = predictions
    test_predictions["baseline_usd"] = baseline
    return model, evaluation, test_predictions


def predict_price(model, record):
    unexpected = set(record) - set(FEATURES)
    if unexpected:
        raise ValueError(f"Unexpected prediction fields: {sorted(unexpected)}")
    for name in ["room_type", "property_type", "neighborhood"]:
        if not isinstance(record.get(name), str) or not record[name].strip():
            raise ValueError(f"Enter {name}.")
    if record["neighborhood"] not in model["neighborhoods"]:
        raise ValueError("Choose a neighborhood represented in training.")
    if (record["room_type"], record["property_type"]) not in model["property_pairs"]:
        raise ValueError(
            "This room/property combination is outside the trained residential market."
        )
    frame = pd.DataFrame([{name: record.get(name) for name in FEATURES}])
    features = feature_frame(frame)
    scope = prediction_scope(features).iloc[0]
    if scope != "Supported":
        raise ValueError(scope)
    if pd.isna(features.at[0, "accommodates"]):
        raise ValueError("Enter the number of guests.")
    for name in NUMBERS:
        value = features.at[0, name]
        minimum = 1 if name in {"accommodates", "minimum_nights"} else 0
        maximum = 100 if name == "host_response_rate" else 1_000_000
        if name == "beds":
            maximum = 16
        if name == "avg_sentiment":
            minimum, maximum = -1, 1
        if pd.notna(value) and not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    for name in ["accommodates", "beds", "review_count", "days_since_last_review"]:
        value = features.at[0, name]
        if pd.notna(value) and not value.is_integer():
            raise ValueError(f"{name} must be a whole number.")
    if record.get("superhost") not in {None, "Yes", "No"}:
        raise ValueError("Superhost must be Yes, No, or unknown.")
    if record.get("review_count") == 0 and any(
        record.get(name) is not None for name in ["days_since_last_review", "avg_sentiment"]
    ):
        raise ValueError("A listing with no reviews has no review recency or word score.")
    return float(predict_dollars(model["pipeline"], features, model["price_range"])[0])
