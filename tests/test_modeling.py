import joblib
import numpy as np
import pandas as pd
import pytest

from src.clean import prediction_scope
from src.modeling import (
    FEATURES,
    feature_frame,
    metrics,
    predict_dollars,
    predict_price,
    split_data,
    train_model,
)


def example_record(frame):
    train, _, _ = split_data(frame)
    return train.iloc[0][FEATURES].where(train.iloc[0][FEATURES].notna(), None).to_dict()


def test_split_and_saved_model(feature_data, tmp_path):
    train, validation, test = split_data(feature_data)
    assert not set(train.listing_id) & set(test.listing_id)
    assert not set(validation.listing_id) & (set(train.listing_id) | set(test.listing_id))
    assert not set(train.host_id) & set(test.host_id)
    assert not set(validation.host_id) & (set(train.host_id) | set(test.host_id))
    assert not {"price_usd", "listing_id", "snapshot_date", "calendar_price_usd"} & set(FEATURES)
    model, report, predictions = train_model(feature_data)
    assert report["training_price_range_usd"] == (train.price_usd.min(), train.price_usd.max())
    assert predictions.price_usd.tolist() == test.price_usd.tolist()
    assert all(np.isfinite(list(report["test"].values())))
    record = example_record(feature_data)
    original = predict_price(model, record)
    joblib.dump(model, tmp_path / "model.joblib")
    assert predict_price(joblib.load(tmp_path / "model.joblib"), record) == original
    assert original > 0
    assert report["test"] == pytest.approx(
        metrics(predictions.price_usd, predictions.prediction_usd)
    )
    assert report["chosen_model"] == min(
        report["validation"], key=lambda name: report["validation"][name]["mae_usd"]
    )
    direct = predict_dollars(model["pipeline"], pd.DataFrame([record]), model["price_range"])[0]
    assert original == direct
    fitted_numbers = model["pipeline"].named_steps["preprocess"].named_transformers_["numbers"]
    np.testing.assert_allclose(
        fitted_numbers.named_steps["fill"].statistics_,
        feature_frame(train).select_dtypes("number").median().to_numpy(),
        equal_nan=True,
    )


def test_holdout_prices_cannot_change_model_selection(feature_data):
    _, _, test = split_data(feature_data)
    altered = feature_data.copy()
    altered.loc[test.index, "price_usd"] *= 100
    first, one, _ = train_model(feature_data)
    second, two, _ = train_model(altered)
    assert one["chosen_model"] == two["chosen_model"]
    for name, scores in one["validation"].items():
        assert scores == pytest.approx(two["validation"][name])
    assert one["training_price_range_usd"] == two["training_price_range_usd"]
    assert one["test"] != two["test"]
    record = example_record(feature_data)
    assert predict_price(first, record) == predict_price(second, record)


def test_small_and_duplicate_training_data(feature_data):
    with pytest.raises(ValueError, match="50 priced"):
        train_model(feature_data.head(10))
    with pytest.raises(ValueError, match="one row per listing"):
        train_model(pd.concat([feature_data, feature_data.iloc[[0]]]))


def test_invalid_prediction_inputs(feature_data):
    model, _, _ = train_model(feature_data)
    record = example_record(feature_data)
    for changes in [
        {"price_usd": 10},
        {"accommodates": 0},
        {"accommodates": 2.5},
        {"bedrooms": float("inf")},
        {"review_count": 0, "days_since_last_review": 1},
        {"superhost": "maybe"},
        {"neighborhood": ""},
        {"neighborhood": "Unseen neighborhood"},
        {"property_type": "Room in hotel"},
        {"accommodates": 9},
        {"bedrooms": None},
        {"beds": 17},
        {"beds": 1.5},
        {"minimum_nights": 31},
    ]:
        with pytest.raises(ValueError):
            predict_price(model, {**record, **changes})


def test_median_is_allowed_to_win(feature_data):
    _, evaluation, _ = train_model(feature_data.assign(price_usd=100.0))
    assert evaluation["chosen_model"] == "Median baseline"
    assert evaluation["test"]["mae_usd"] == pytest.approx(0, abs=1e-10)


def test_scope_uses_characteristics_never_price(feature_data):
    before = prediction_scope(feature_data)
    assert before.equals(prediction_scope(feature_data.assign(price_usd=1_000_000)))
    record = example_record(feature_data)
    sample = pd.DataFrame([record])
    assert prediction_scope(sample).iloc[0] == "Supported"
    for changes in [
        {"room_type": "Hotel room"},
        {"property_type": "Entire serviced apartment"},
        {"accommodates": 9},
        {"minimum_nights": 31},
        {"bathrooms": 0},
        {"bedrooms": 5},
    ]:
        assert prediction_scope(sample.assign(**changes)).iloc[0] != "Supported"
