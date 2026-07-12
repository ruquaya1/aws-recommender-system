from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


REQUIRED_COLUMNS = {
    "rating",
    "title",
    "text",
    "parent_asin",
    "user_id",
    "timestamp",
    "helpful_vote",
    "verified_purchase",
}


def validate_columns(
    data: pd.DataFrame,
    required_columns: set[str] | None = None,
) -> None:
    """Raise an error when required columns are missing."""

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

    timestamp_unit = (
        "ms"
        if median_timestamp > 100_000_000_000
        else "s"
    )

    logger.info(
        "Converting timestamps using Unix unit '%s'.",
        timestamp_unit,
    )

    return pd.to_datetime(
        numeric_timestamps,
        unit=timestamp_unit,
        errors="coerce",
    )


def clean_text(
    text: object,
) -> str:
    """Clean text for content-based recommendation."""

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


def load_reviews(
    data_path: str | Path,
    max_reviews: int | None = 100_000,
) -> pd.DataFrame:
    """Load Amazon review data from a compressed JSONL file."""

    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}"
        )

    read_options: dict[str, object] = {
        "path_or_buf": path,
        "lines": True,
        "compression": "gzip",
    }

    if max_reviews is not None:
        read_options["nrows"] = max_reviews

    reviews = pd.read_json(**read_options)

    logger.info(
        "Loaded %s reviews from %s.",
        f"{len(reviews):,}",
        path,
    )

    return reviews


def clean_reviews(
    reviews: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and clean the raw review dataframe."""

    validate_columns(reviews)

    cleaned = reviews[
        [
            "rating",
            "title",
            "text",
            "parent_asin",
            "user_id",
            "timestamp",
            "helpful_vote",
            "verified_purchase",
        ]
    ].copy()

    cleaned = cleaned.dropna(
        subset=[
            "rating",
            "parent_asin",
            "user_id",
            "timestamp",
        ]
    )

    cleaned["user_id"] = (
        cleaned["user_id"]
        .astype(str)
        .str.strip()
    )

    cleaned["parent_asin"] = (
        cleaned["parent_asin"]
        .astype(str)
        .str.strip()
    )

    cleaned["rating"] = pd.to_numeric(
        cleaned["rating"],
        errors="coerce",
    )

    cleaned["helpful_vote"] = (
        pd.to_numeric(
            cleaned["helpful_vote"],
            errors="coerce",
        )
        .fillna(0)
    )

    cleaned["verified_purchase"] = (
        cleaned["verified_purchase"]
        .fillna(False)
        .astype(bool)
    )

    cleaned["title"] = (
        cleaned["title"]
        .fillna("")
        .astype(str)
    )

    cleaned["text"] = (
        cleaned["text"]
        .fillna("")
        .astype(str)
    )

    cleaned["timestamp"] = (
        convert_timestamp_column(
            cleaned["timestamp"]
        )
    )

    cleaned = cleaned.dropna(
        subset=[
            "rating",
            "timestamp",
        ]
    )

    cleaned = cleaned[
        cleaned["user_id"].ne("")
        & cleaned["parent_asin"].ne("")
    ].copy()

    cleaned = cleaned.reset_index(drop=True)

    logger.info(
        "Cleaned dataset contains %s rows.",
        f"{len(cleaned):,}",
    )

    return cleaned


def prepare_interactions(
    reviews: pd.DataFrame,
    minimum_user_interactions: int = 5,
) -> pd.DataFrame:
    """Filter inactive users and prepare ordered interactions."""

    if minimum_user_interactions < 2:
        raise ValueError(
            "minimum_user_interactions must be at least 2."
        )

    user_counts = (
        reviews.groupby("user_id")
        .size()
    )

    eligible_users = user_counts[
        user_counts >= minimum_user_interactions
    ].index

    interactions = reviews[
        reviews["user_id"].isin(
            eligible_users
        )
    ].copy()

    interactions["_original_order"] = np.arange(
        len(interactions)
    )

    interactions = interactions.sort_values(
        [
            "user_id",
            "timestamp",
            "_original_order",
        ]
    ).reset_index(drop=True)

    logger.info(
        "Prepared %s interactions for %s eligible users.",
        f"{len(interactions):,}",
        f"{interactions['user_id'].nunique():,}",
    )

    return interactions


def chronological_split(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use each user's latest interaction as test data."""

    required_columns = {
        "user_id",
        "parent_asin",
        "rating",
        "timestamp",
    }

    validate_columns(
        interactions,
        required_columns,
    )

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
    """Check that the split contains no test-row or temporal leakage."""

    test_counts = (
        test_data.groupby("user_id")
        .size()
    )

    if not test_counts.eq(1).all():
        raise AssertionError(
            "Each user must have exactly one test interaction."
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

    if "_original_order" in train_data.columns:
        train_rows = set(
            train_data[
                [
                    "user_id",
                    "parent_asin",
                    "_original_order",
                ]
            ].itertuples(
                index=False,
                name=None,
            )
        )

        test_rows = set(
            test_data[
                [
                    "user_id",
                    "parent_asin",
                    "_original_order",
                ]
            ].itertuples(
                index=False,
                name=None,
            )
        )

        if not train_rows.isdisjoint(test_rows):
            raise AssertionError(
                "A withheld test interaction is present in training."
            )


def load_and_preprocess_data(
    data_path: str | Path,
    max_reviews: int | None = 100_000,
    minimum_user_interactions: int = 5,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Load, clean and split the dataset.

    Returns:
        cleaned_reviews, train_data, test_data
    """

    reviews = load_reviews(
        data_path=data_path,
        max_reviews=max_reviews,
    )

    cleaned_reviews = clean_reviews(
        reviews
    )

    interactions = prepare_interactions(
        cleaned_reviews,
        minimum_user_interactions=(
            minimum_user_interactions
        ),
    )

    train_data, test_data = (
        chronological_split(
            interactions
        )
    )

    validate_chronological_split(
        train_data,
        test_data,
    )

    logger.info(
        "Preprocessing completed: %s train rows and %s test rows.",
        f"{len(train_data):,}",
        f"{len(test_data):,}",
    )

    return (
        cleaned_reviews,
        train_data,
        test_data,
    )