import pandas as pd


class PopularityRecommender:
    def __init__(
        self,
        min_reviews: int = 20,
    ) -> None:
        self.min_reviews = min_reviews
        self.popular_products: pd.DataFrame | None = None

    def fit(
        self,
        reviews: pd.DataFrame,
    ) -> "PopularityRecommender":
        required_columns = {
            "parent_asin",
            "rating",
            "title",
        }

        missing_columns = (
            required_columns - set(reviews.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing columns: {sorted(missing_columns)}"
            )

        popularity = (
            reviews.groupby("parent_asin")
            .agg(
                average_rating=("rating", "mean"),
                review_count=("rating", "size"),
                product_title=("title", "first"),
            )
            .reset_index()
        )

        popularity = popularity[
            popularity["review_count"]
            >= self.min_reviews
        ].copy()

        popularity = popularity.sort_values(
            by=[
                "average_rating",
                "review_count",
            ],
            ascending=[
                False,
                False,
            ],
        )

        self.popular_products = (
            popularity.reset_index(drop=True)
        )

        return self

    def recommend(
        self,
        k: int = 10,
        excluded_products: set[str] | None = None,
    ) -> pd.DataFrame:
        if k < 1:
            raise ValueError(
                "k must be at least 1."
            )

        if self.popular_products is None:
            raise RuntimeError(
                "Call fit() before recommend()."
            )

        excluded_products = (
            excluded_products or set()
        )

        candidates = self.popular_products[
            ~self.popular_products[
                "parent_asin"
            ].isin(excluded_products)
        ]

        return candidates.head(k).reset_index(
            drop=True
        )