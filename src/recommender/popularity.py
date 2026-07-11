from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def build_product_stats(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    """Build popularity statistics using training interactions only."""

    required_columns = {
        "parent_asin",
        "rating",
    }

    missing_columns = (
        required_columns - set(interactions.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    aggregation: dict[str, tuple[str, str]] = {
        "avg_rating": ("rating", "mean"),
        "num_reviews": ("rating", "size"),
    }

    if "helpful_vote" in interactions.columns:
        aggregation["helpful_votes"] = (
            "helpful_vote",
            "sum",
        )

    if "verified_purchase" in interactions.columns:
        aggregation["verified_ratio"] = (
            "verified_purchase",
            "mean",
        )

    product_stats = (
        interactions.groupby("parent_asin")
        .agg(**aggregation)
        .reset_index()
    )

    if "helpful_votes" not in product_stats.columns:
        product_stats["helpful_votes"] = 0.0

    if "verified_ratio" not in product_stats.columns:
        product_stats["verified_ratio"] = 0.0

    product_stats["helpful_votes"] = pd.to_numeric(
        product_stats["helpful_votes"],
        errors="coerce",
    ).fillna(0.0)

    product_stats["verified_ratio"] = pd.to_numeric(
        product_stats["verified_ratio"],
        errors="coerce",
    ).fillna(0.0)

    scaler = MinMaxScaler()

    product_stats[
        [
            "avg_rating_scaled",
            "num_reviews_scaled",
            "verified_scaled",
        ]
    ] = scaler.fit_transform(
        product_stats[
            [
                "avg_rating",
                "num_reviews",
                "verified_ratio",
            ]
        ]
    )

    product_stats["popularity_score"] = (
        0.5
        * product_stats["avg_rating_scaled"]
        + 0.3
        * product_stats["num_reviews_scaled"]
        + 0.2
        * product_stats["verified_scaled"]
    )

    return product_stats


def build_product_lookup(
    interactions: pd.DataFrame,
) -> pd.DataFrame:
    """Create one representative title per product."""

    if "parent_asin" not in interactions.columns:
        raise ValueError(
            "Missing required column: parent_asin"
        )

    if "title" not in interactions.columns:
        return pd.DataFrame(
            {
                "parent_asin": interactions[
                    "parent_asin"
                ].drop_duplicates(),
                "product_title": "Unknown product",
            }
        )

    def most_common_title(
        titles: pd.Series,
    ) -> str:
        cleaned_titles = (
            titles.dropna()
            .astype(str)
            .str.strip()
        )

        cleaned_titles = cleaned_titles[
            cleaned_titles.ne("")
        ]

        if cleaned_titles.empty:
            return "Unknown product"

        modes = cleaned_titles.mode()

        if not modes.empty:
            return str(modes.iloc[0])

        return str(cleaned_titles.iloc[0])

    return (
        interactions.groupby("parent_asin")
        .agg(
            product_title=(
                "title",
                most_common_title,
            )
        )
        .reset_index()
    )


def recommend_popular_products(
    product_stats: pd.DataFrame,
    product_lookup: pd.DataFrame,
    k: int = 10,
    min_reviews: int = 1,
    excluded_products: set[str] | None = None,
) -> pd.DataFrame:
    """Return the highest-scoring popular unseen products."""

    if k < 1:
        raise ValueError(
            "k must be at least 1."
        )

    if min_reviews < 1:
        raise ValueError(
            "min_reviews must be at least 1."
        )

    excluded_products = (
        excluded_products or set()
    )

    candidates = product_stats[
        product_stats["num_reviews"]
        >= min_reviews
    ].copy()

    candidates = candidates[
        ~candidates["parent_asin"].isin(
            excluded_products
        )
    ]

    candidates = candidates.sort_values(
        "popularity_score",
        ascending=False,
    )

    candidates = candidates.merge(
        product_lookup,
        on="parent_asin",
        how="left",
    )

    candidates["product_title"] = (
        candidates["product_title"]
        .fillna("Unknown product")
    )

    return candidates.head(k).reset_index(
        drop=True
    )