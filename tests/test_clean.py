import numpy as np
import pandas as pd
import pytest

from src.clean import bathrooms, clean_listings, identifiers, money, sentiment


def test_prices_bathrooms_and_word_score():
    assert money("$1,205.50") == 1205.5
    for value in ["", "-5", "$0", "nan", "£90", "1,00", "inf"]:
        assert np.isnan(money(value))
    assert bathrooms({"bathrooms": "2", "bathrooms_text": "half-bath"}) == 2
    assert bathrooms({"bathrooms_text": "Shared half-bath"}) == 0.5
    assert bathrooms({"bathrooms_text": "1.5 baths"}) == 1.5
    assert np.isnan(bathrooms({}))
    assert sentiment("great clean awful") == pytest.approx(0.3333)
    assert np.isnan(sentiment(""))


def test_ids_keep_all_digits():
    values = identifiers(["1846184730642449801", "", "bad", str(2**63), "0"])
    assert values[0] == 1846184730642449801
    assert pd.isna(values[1:]).all()


def test_missing_prices_duplicates_and_dates(raw_listings):
    raw = raw_listings.head(5).copy()
    raw.loc[0, "price"] = ""
    raw.loc[1, "price"] = "-5"
    raw.loc[2, "last_scraped"] = "2025-02-30"
    raw.loc[3, "id"] = "bad"
    raw.loc[4, "host_is_superhost"] = ""
    raw = pd.concat([raw, raw.iloc[[4]]], ignore_index=True)
    clean, stats = clean_listings(raw, "2025-06-21")
    assert len(clean) == 3
    assert stats["duplicate_rows"] == 1 and stats["invalid_key_or_date"] == 2
    assert stats["missing_prices"] == 2 and stats["invalid_prices"] == 1
    assert pd.isna(clean.iloc[-1].superhost)
    assert clean["listing_id"].is_unique


def test_optional_values_stay_missing(raw_listings):
    raw = raw_listings.head(2).drop(
        columns=["beds", "bedrooms", "host_response_rate", "bathrooms", "bathrooms_text"]
    )
    clean, _ = clean_listings(raw, "2025-06-21")
    assert clean[["beds", "bedrooms", "bathrooms", "host_response_rate"]].isna().all().all()
