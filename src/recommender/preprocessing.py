from __future__ import annotations

import re

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "user_id",
    "parent_asin",
    "rating",
    "timestamp",
}


def validate_columns(
    data: pd.DataFrame,
    required_columns: set[str] | None = None,
) -> None:
    """Check that the input data contains all required columns."""

    required = required_columns or REQUIRED_COLUMNS
    missing_columns = required - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )


def convert_timestamp_column(
    timestamps: pd.Series,
) -> pd.Series:
    """Convert Unix timestamps or datetime values to pandas datetime."""

    if pd.api.types.is_datetime64_any_dtype(timestamps):
        return pd.to_datetime(
            timestamps,
            errors="coerce",
        )

    numeric_timestamps = pd.to_numeric(
        timestamps,
        errors="coerce",
    )

    valid_values = numeric_timestamps.dropna()

    if valid_values.empty:
        return pd.to_datetime(
            timestamps,
            errors="coerce",
        )

    median_timestamp = valid_values.median()

    unit = (
        "ms"
        if median_timestamp > 100_000_000_000
        else "s"
    )

    return pd.to_datetime(
        numeric_timestamps,
        unit=unit,
        errors="coerce",
    )


def clean_text(
    text: object,
) -> str:
    """Clean review text for content-based recommendations."""

    if pd.isna(text):
        return ""

    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+", " ", cleaned)
    cleaned = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned)

    return cleaned.strip()


def prepare_interactions(
    reviews: pd.DataFrame,
    minimum_user_interactions: int = 5,
) -> pd.DataFrame:
    """Validate and clean the interaction dataset."""

    validate_columns(reviews)

    interactions = reviews.copy()

    interactions = interactions.dropna(
        subset=[
            "user_id",
            "parent_asin",
            "rating",
            "timestamp",
        ]
    )

    interactions["user_id"] = (
        interactions["user_id"]
        .astype(str)
        .str.strip()
    )

    interactions["parent_asin"] = (
        interactions["parent_asin"]
        .astype(str)
        .str.strip()
    )

    interactions["rating"] = pd.to_numeric(
        interactions["rating"],
        errors="coerce",
    )

    interactions["timestamp"] = (
        convert_timestamp_column(
            interactions["timestamp"]
        )
    )

    interactions = interactions.dropna(
        subset=[
            "rating",
            "timestamp",
        ]
    )

    interactions = interactions[
        interactions["user_id"].ne("")
        & interactions["parent_asin"].ne("")
    ].copy()

    user_counts = (
        interactions.groupby("user_id")
        .size()
    )

    eligible_users = user_counts[
        user_counts >= minimum_user_interactions
    ].index

    interactions = interactions[
        interactions["user_id"].isin(
            eligible_users
        )
    ].copy()

    interactions["_original_order"] = np.arange(
        len(interactions)
    )

    return interactions.sort_values(
        [
            "user_id",
            "timestamp",
            "_original_order",
        ]
    ).reset_index(drop=True)


def chronological_split(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Withhold each user's latest interaction for testing."""

    validate_columns(interactions)

    ordered = interactions.copy()

    if "_original_order" not in ordered.columns:
        ordered["_original_order"] = np.arange(
            len(ordered)
        )

    ordered = ordered.sort_values(
        [
            "user_id",
            "timestamp",
            "_original_order",
        ]
    )

    test_indices = (
        ordered.groupby("user_id")
        .tail(1)
        .index
    )

    test_data = ordered.loc[
        test_indices
    ].copy()

    train_data = ordered.drop(
        index=test_indices
    ).copy()

    return (
        train_data.reset_index(drop=True),
        test_data.reset_index(drop=True),
    )


def validate_chronological_split(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> None:
    """Confirm that the split contains no temporal leakage."""

    test_counts = (
        test_data.groupby("user_id")
        .size()
    )

    if not test_counts.eq(1).all():
        raise AssertionError(
            "Every user must have exactly one test interaction."
        )

    latest_train_times = (
        train_data.groupby("user_id")[
            "timestamp"
        ]
        .max()
    )

    test_times = (
        test_data.set_index("user_id")[
            "timestamp"
        ]
    )

    common_users = latest_train_times.index.intersection(
        test_times.index
    )

    invalid_users = common_users[
        latest_train_times.loc[common_users]
        > test_times.loc[common_users]
    ]

    if len(invalid_users) > 0:
        raise AssertionError(
            "Chronological leakage detected for "
            f"{len(invalid_users)} users."
        )