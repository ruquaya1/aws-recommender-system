from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF


def build_sparse_user_item_matrix(
    interactions: pd.DataFrame,
) -> tuple[
    csr_matrix,
    dict[str, int],
    dict[str, int],
    dict[int, str],
]:
    """Build a sparse user-item ratings matrix."""

    required_columns = {
        "user_id",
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

    users = (
        interactions["user_id"]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )

    products = (
        interactions["parent_asin"]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )

    user_to_position = {
        user_id: position
        for position, user_id in enumerate(users)
    }

    product_to_position = {
        product_id: position
        for position, product_id in enumerate(products)
    }

    position_to_product = {
        position: product_id
        for product_id, position
        in product_to_position.items()
    }

    row_indices = (
        interactions["user_id"]
        .map(user_to_position)
        .to_numpy()
    )

    column_indices = (
        interactions["parent_asin"]
        .map(product_to_position)
        .to_numpy()
    )

    ratings = (
        interactions["rating"]
        .astype(float)
        .to_numpy()
    )

    matrix = csr_matrix(
        (
            ratings,
            (
                row_indices,
                column_indices,
            ),
        ),
        shape=(
            len(users),
            len(products),
        ),
    )

    return (
        matrix,
        user_to_position,
        product_to_position,
        position_to_product,
    )


class NMFRecommender:
    """Sparse matrix-factorisation recommender."""

    def __init__(
        self,
        n_components: int = 32,
        random_state: int = 42,
        max_iter: int = 300,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.max_iter = max_iter

        self.model: NMF | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

        self.user_to_position: dict[str, int] = {}
        self.product_to_position: dict[str, int] = {}
        self.position_to_product: dict[int, str] = {}

        self.train_data: pd.DataFrame | None = None

    def fit(
        self,
        interactions: pd.DataFrame,
    ) -> "NMFRecommender":
        """Fit NMF on a sparse user-item matrix."""

        (
            sparse_matrix,
            self.user_to_position,
            self.product_to_position,
            self.position_to_product,
        ) = build_sparse_user_item_matrix(
            interactions
        )

        self.model = NMF(
            n_components=self.n_components,
            init="nndsvda",
            random_state=self.random_state,
            max_iter=self.max_iter,
        )

        self.user_factors = (
            self.model.fit_transform(
                sparse_matrix.astype(float)
            )
        )

        self.item_factors = self.model.components_

        self.train_data = interactions.copy()

        return self

    def recommend(
        self,
        user_id: str,
        k: int = 10,
    ) -> pd.DataFrame:
        """Recommend unseen products for one user."""

        if k < 1:
            raise ValueError(
                "k must be at least 1."
            )

        if (
            self.user_factors is None
            or self.item_factors is None
            or self.train_data is None
        ):
            raise RuntimeError(
                "Model must be fitted before recommendation."
            )

        if user_id not in self.user_to_position:
            raise KeyError(
                f"Unknown user: {user_id}"
            )

        user_position = self.user_to_position[
            user_id
        ]

        user_scores = (
            self.user_factors[user_position]
            @ self.item_factors
        )

        seen_products = set(
            self.train_data.loc[
                self.train_data["user_id"].eq(
                    user_id
                ),
                "parent_asin",
            ]
        )

        ranked_positions = np.argsort(
            -user_scores
        )

        recommendations: list[dict[str, object]] = []

        for item_position in ranked_positions:
            product_id = (
                self.position_to_product[
                    int(item_position)
                ]
            )

            if product_id in seen_products:
                continue

            recommendations.append(
                {
                    "parent_asin": product_id,
                    "score": float(
                        user_scores[item_position]
                    ),
                }
            )

            if len(recommendations) >= k:
                break

        return pd.DataFrame(recommendations)