import re

import numpy as np
import pandas as pd

# These word lists and the bathroom fallback come from the original project.
POSITIVE = set(
    "good great amazing awesome beautiful clean comfortable excellent friendly helpful perfect love loved wonderful nice easy best pleasant enjoyed fantastic spacious quiet cozy recommend recommended happy safe smooth welcoming lovely convenient".split()
)
NEGATIVE = set(
    "bad dirty small noisy poor terrible awful worst broken issue issues problem problems hard difficult uncomfortable late rude expensive smell smelly unsafe disappointed disappointing bugs bug cold hot noise tiny stressful crowded".split()
)
MONEY = re.compile(r"^\$?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?$")
TOKEN = re.compile(r"[a-z']+")
RESIDENTIAL_TYPES = [
    "home",
    "rental unit",
    "condo",
    "guesthouse",
    "guest suite",
    "townhouse",
    "bungalow",
    "cottage",
    "loft",
    "vacation home",
]
ROOM_PREFIXES = {"Entire home/apt": "Entire ", "Private room": "Private room in "}
SCOPE_LIMITS = {
    "accommodates": (1, 8),
    "bedrooms": (0, 4),
    "bathrooms": (0.5, 4),
    "minimum_nights": (1, 30),
}


def prediction_scope(frame):
    """One rule shared by the warehouse, training and prediction form; never uses price."""
    pairs = {
        (room, prefix + kind)
        for room, prefix in ROOM_PREFIXES.items()
        for kind in RESIDENTIAL_TYPES
    }
    supported_type = pd.Series(
        [(room, kind) in pairs for room, kind in zip(frame.room_type, frame.property_type)],
        index=frame.index,
    )
    reason = pd.Series("Supported", index=frame.index)
    reason.loc[~supported_type] = "Outside residential property types"
    for name, (minimum, maximum) in SCOPE_LIMITS.items():
        values = pd.to_numeric(frame[name], errors="coerce")
        valid = values.between(minimum, maximum)
        if name != "bathrooms":
            valid &= values.mod(1).eq(0)
        reason.loc[reason.eq("Supported") & ~valid.fillna(False)] = (
            f"{name} must be known and between {minimum} and {maximum}"
        )
    return reason


def money(value):
    text = str(value).strip()
    if not MONEY.fullmatch(text):
        return np.nan
    number = float(text.replace("$", "").replace(",", ""))
    return number if 0 < number < 1e12 else np.nan


def bathrooms(row):
    value = pd.to_numeric(row.get("bathrooms"), errors="coerce")
    if pd.notna(value) and np.isfinite(value) and value >= 0:
        return float(value)
    text = str(row.get("bathrooms_text", "")).lower()
    if "half-bath" in text or "half bath" in text:
        return 0.5
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        return float(match[1])
    return 1.0 if "bath" in text else np.nan


def sentiment(text):
    words = TOKEN.findall(str(text).lower())
    if not words:
        return np.nan
    return round(sum((word in POSITIVE) - (word in NEGATIVE) for word in words) / len(words), 4)


def identifiers(values):
    # Source IDs can exceed 2**53. Passing through float would silently round them.
    result = []
    for value in values:
        text = str(value).strip()
        if text.isascii() and text.isdecimal() and 0 < int(text) < 2**63:
            result.append(int(text))
        else:
            result.append(pd.NA)
    return pd.array(result, dtype="Int64")


def dates(values):
    text = values.astype("string")
    text = text.where(text.str.fullmatch(r"\d{4}-\d{2}-\d{2}"))
    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def clean_listings(raw, snapshot):
    frame = pd.DataFrame(index=raw.index)
    frame["listing_id"] = identifiers(raw["id"])
    frame["host_id"] = identifiers(raw["host_id"])
    frame["snapshot_date"] = pd.Timestamp(snapshot)
    frame["scraped_on"] = dates(raw["last_scraped"])
    frame["price_usd"] = raw["price"].map(money)
    for source, target in [
        ("neighbourhood_cleansed", "neighborhood"),
        ("property_type", "property_type"),
        ("room_type", "room_type"),
    ]:
        frame[target] = raw[source].astype("string").str.strip().replace("", pd.NA)
    for name in ["accommodates", "bedrooms", "beds", "minimum_nights", "host_response_rate"]:
        text = raw.get(name, pd.Series("", index=raw.index)).astype("string").str.rstrip("%")
        values = pd.to_numeric(text, errors="coerce").astype(float)
        minimum = 1 if name in {"accommodates", "minimum_nights"} else 0
        maximum = 100 if name == "host_response_rate" else 1_000_000
        frame[name] = values.where(values.between(minimum, maximum))
    frame["bathrooms"] = raw.apply(bathrooms, axis=1).astype(float)
    flags = raw.get("host_is_superhost", pd.Series("", index=raw.index))
    frame["superhost"] = (
        flags.str.lower()
        .map({"t": "Yes", "f": "No", "true": "Yes", "false": "No"})
        .astype("string")
    )
    invalid = frame["listing_id"].isna() | frame["scraped_on"].isna()
    invalid |= (frame["scraped_on"] - frame["snapshot_date"]).abs().dt.days > 31
    frame = frame.loc[~invalid].copy()
    duplicate_count = int(frame.duplicated("listing_id").sum())
    frame = frame.drop_duplicates("listing_id", keep="first")
    frame["review_cutoff"] = frame[["snapshot_date", "scraped_on"]].min(axis=1)
    frame["model_scope"] = prediction_scope(frame)
    stats = {
        "source_rows": len(raw),
        "invalid_key_or_date": int(invalid.sum()),
        "duplicate_rows": duplicate_count,
        "retained_rows": len(frame),
        "missing_prices": int(frame["price_usd"].isna().sum()),
        "invalid_prices": int(
            (raw.loc[frame.index, "price"].str.strip().ne("") & frame["price_usd"].isna()).sum()
        ),
    }
    return frame.reset_index(drop=True), stats


def clean_reviews(raw, listing_ids):
    frame = pd.DataFrame(index=raw.index)
    frame["review_id"] = identifiers(raw["id"])
    frame["listing_id"] = identifiers(raw["listing_id"])
    frame["review_date"] = dates(raw["date"])
    comments = raw["comments"].str.strip()
    frame["comment_length"] = raw["comments"].str.len().astype(float).where(comments.ne(""))
    frame["sentiment"] = raw["comments"].map(sentiment).astype(float)
    valid = (
        frame["review_id"].notna()
        & frame["review_date"].notna()
        & frame["listing_id"].isin(listing_ids)
    )
    return frame.loc[valid].copy(), int((~valid).sum())


def clean_calendar(raw, listing_ids):
    frame = pd.DataFrame(index=raw.index)
    frame["listing_id"] = identifiers(raw["listing_id"])
    frame["stay_date"] = dates(raw["date"])
    frame["available"] = (
        raw["available"]
        .str.lower()
        .map({"t": True, "f": False, "true": True, "false": False})
        .astype("boolean")
    )
    frame["price_usd"] = raw.get("price", pd.Series("", index=raw.index)).map(money).astype(float)
    valid = (
        frame["listing_id"].isin(listing_ids)
        & frame["stay_date"].notna()
        & frame["available"].notna()
    )
    return frame.loc[valid].copy(), int((~valid).sum())
