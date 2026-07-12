from __future__ import annotations

import pandas as pd

from src.recommender.matrix_factorization import NMFRecommender
from src.recommender.popularity import PopularityRecommender


def _min_max_normalize(
    values: pd.Series,
) -> pd.Series:
    minimum = values.min()
    maximum = values.max()

    if maximum == minimum:
        return pd.Series(
            1.0,
            index=values.index,
        )

    return (
        values - minimum
    ) / (
        maximum - minimum
    )


class HybridRecommender:
    """
    Combine NMF personalization with popularity fallback.

    NMF is the primary personalized model.
    Popularity improves coverage and supports cold-start users.
    """

    def __init__(
        self,
        nmf_weight: float = 0.8,
        popularity_weight: float = 0.2,
        candidate_multiplier: int = 10,
    ) -> None:
        if nmf_weight < 0 or popularity_weight < 0:
            raise ValueError(
                "Model weights cannot be negative."
            )

        total_weight = (
            nmf_weight + popularity_weight
        )

        if total_weight <= 0:
            raise ValueError(
                "At least one model weight must be positive."
            )

        if candidate_multiplier < 1:
            raise ValueError(
                "candidate_multiplier must be at least 1."
            )

        self.nmf_weight = (
            nmf_weight / total_weight
        )

        self.popularity_weight = (
            popularity_weight / total_weight
        )

        self.candidate_multiplier = (
            candidate_multiplier
        )

        self.nmf_model: NMFRecommender | None = None
        self.popularity_model: (
            PopularityRecommender | None
        ) = None

        self.train_data: pd.DataFrame | None = None
        self.product_lookup: pd.DataFrame | None = None

    def fit(
        self,
        interactions: pd.DataFrame,
        n_components: int = 32,
        min_reviews: int = 20,
        random_state: int = 42,
    ) -> "HybridRecommender":
        required_columns = {
            "user_id",
            "parent_asin",
            "rating",
            "title",
        }

        missing_columns = (
            required_columns - set(interactions.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing columns: {sorted(missing_columns)}"
            )

        self.train_data = interactions.copy()

        self.product_lookup = (
            interactions.groupby("parent_asin")
            .agg(
                product_title=("title", "first"),
            )
            .reset_index()
        )

        self.nmf_model = NMFRecommender(
            n_components=n_components,
            random_state=random_state,
        )

        self.nmf_model.fit(
            interactions
        )

        self.popularity_model = (
            PopularityRecommender(
                min_reviews=min_reviews
            )
        )

        self.popularity_model.fit(
            interactions
        )

        return self

    def recommend(
        self,
        user_id: str,
        k: int = 10,
    ) -> pd.DataFrame:
        if k < 1:
            raise ValueError(
                "k must be at least 1."
            )

        if (
            self.nmf_model is None
            or self.popularity_model is None
            or self.train_data is None
            or self.product_lookup is None
        ):
            raise RuntimeError(
                "Call fit() before recommend()."
            )

        seen_products = set(
            self.train_data.loc[
                self.train_data["user_id"].eq(
                    user_id
                ),
                "parent_asin",
            ]
        )

        candidate_count = (
            k * self.candidate_multiplier
        )

        if user_id in (
            self.nmf_model.user_to_position
        ):
            nmf_candidates = (
                self.nmf_model.recommend(
                    user_id=user_id,
                    k=candidate_count,
                )
            )

            if nmf_candidates.empty:
                nmf_candidates = pd.DataFrame(
                    columns=[
                        "parent_asin",
                        "score",
                    ]
                )

            nmf_candidates = (
                nmf_candidates.rename(
                    columns={
                        "score": "nmf_score"
                    }
                )
            )
        else:
            nmf_candidates = pd.DataFrame(
                columns=[
                    "parent_asin",
                    "nmf_score",
                ]
            )

        popularity_candidates = (
            self.popularity_model.recommend(
                k=candidate_count,
                excluded_products=seen_products,
            )
        )

        popularity_candidates = (
            popularity_candidates[
                [
                    "parent_asin",
                    "average_rating",
                    "review_count",
                    "product_title",
                ]
            ].copy()
        )

        popularity_candidates[
            "popularity_score"
        ] = (
            _min_max_normalize(
                popularity_candidates[
                    "average_rating"
                ]
            )
            * 0.7
            + _min_max_normalize(
                popularity_candidates[
                    "review_count"
                ]
            )
            * 0.3
        )

        combined = popularity_candidates.merge(
            nmf_candidates,
            on="parent_asin",
            how="outer",
        )

        combined = combined.merge(
            self.product_lookup,
            on="parent_asin",
            how="left",
            suffixes=(
                "",
                "_lookup",
            ),
        )

        if "product_title_lookup" in combined.columns:
            combined["product_title"] = (
                combined["product_title"]
                .fillna(
                    combined[
                        "product_title_lookup"
                    ]
                )
            )

            combined = combined.drop(
                columns=[
                    "product_title_lookup"
                ]
            )

        combined["nmf_score"] = (
            combined["nmf_score"]
            .fillna(0.0)
        )

        combined["popularity_score"] = (
            combined["popularity_score"]
            .fillna(0.0)
        )

        combined["nmf_score_normalized"] = (
            _min_max_normalize(
                combined["nmf_score"]
            )
        )

        combined["hybrid_score"] = (
            self.nmf_weight
            * combined[
                "nmf_score_normalized"
            ]
            + self.popularity_weight
            * combined[
                "popularity_score"
            ]
        )

        combined = combined[
            ~combined["parent_asin"].isin(
                seen_products
            )
        ]

        combined = combined.sort_values(
            "hybrid_score",
            ascending=False,
        )

        return combined[
            [
                "parent_asin",
                "product_title",
                "hybrid_score",
                "nmf_score",
                "popularity_score",
            ]
        ].head(k).reset_index(drop=True)