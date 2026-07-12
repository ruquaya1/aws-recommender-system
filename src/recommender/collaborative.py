from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


class UserBasedCFRecommender:
    """
    Sparse user-based collaborative-filtering baseline.

    This is kept as an experimental baseline.
    NMF will be the main personalised production model.
    """

    def __init__(
        self,
        n_neighbors: int = 20,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError(
                "n_neighbors must be at least 1."
            )

        self.n_neighbors = n_neighbors

        self.user_item_matrix: csr_matrix | None = None
        self.neighbor_model: NearestNeighbors | None = None

        self.user_to_position: dict[str, int] = {}
        self.product_to_position: dict[str, int] = {}
        self.position_to_user: dict[int, str] = {}
        self.position_to_product: dict[int, str] = {}

        self.train_data: pd.DataFrame | None = None

    def fit(
        self,
        interactions: pd.DataFrame,
    ) -> "UserBasedCFRecommender":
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
                f"Missing columns: {sorted(missing_columns)}"
            )

        aggregated = (
            interactions.groupby(
                [
                    "user_id",
                    "parent_asin",
                ],
                as_index=False,
            )["rating"]
            .mean()
        )

        users = (
            aggregated["user_id"]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )

        products = (
            aggregated["parent_asin"]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )

        self.user_to_position = {
            user_id: position
            for position, user_id in enumerate(users)
        }

        self.product_to_position = {
            product_id: position
            for position, product_id in enumerate(
                products
            )
        }

        self.position_to_user = {
            position: user_id
            for user_id, position
            in self.user_to_position.items()
        }

        self.position_to_product = {
            position: product_id
            for product_id, position
            in self.product_to_position.items()
        }

        row_indices = (
            aggregated["user_id"]
            .map(self.user_to_position)
            .to_numpy()
        )

        column_indices = (
            aggregated["parent_asin"]
            .map(self.product_to_position)
            .to_numpy()
        )

        ratings = (
            aggregated["rating"]
            .astype(float)
            .to_numpy()
        )

        self.user_item_matrix = csr_matrix(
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

        number_of_neighbors = min(
            self.n_neighbors + 1,
            len(users),
        )

        self.neighbor_model = NearestNeighbors(
            n_neighbors=number_of_neighbors,
            metric="cosine",
            algorithm="brute",
        )

        self.neighbor_model.fit(
            self.user_item_matrix
        )

        self.train_data = interactions.copy()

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
            self.user_item_matrix is None
            or self.neighbor_model is None
            or self.train_data is None
        ):
            raise RuntimeError(
                "Call fit() before recommend()."
            )

        if user_id not in self.user_to_position:
            raise KeyError(
                f"Unknown user: {user_id}"
            )

        user_position = self.user_to_position[
            user_id
        ]

        user_vector = self.user_item_matrix[
            user_position
        ]

        distances, indices = (
            self.neighbor_model.kneighbors(
                user_vector
            )
        )

        neighbour_positions = []
        neighbour_similarities = []

        for neighbour_position, distance in zip(
            indices[0],
            distances[0],
        ):
            if int(neighbour_position) == user_position:
                continue

            similarity = 1.0 - float(distance)

            if similarity <= 0:
                continue

            neighbour_positions.append(
                int(neighbour_position)
            )

            neighbour_similarities.append(
                similarity
            )

        if not neighbour_positions:
            return pd.DataFrame(
                columns=[
                    "parent_asin",
                    "score",
                ]
            )

        neighbour_matrix = self.user_item_matrix[
            neighbour_positions
        ]

        similarity_weights = np.asarray(
            neighbour_similarities,
            dtype=float,
        )

        weighted_scores = (
            similarity_weights
            @ neighbour_matrix
        )

        normalizer = np.abs(
            similarity_weights
        ).sum()

        if normalizer > 0:
            weighted_scores = (
                weighted_scores / normalizer
            )

        user_scores = np.asarray(
            weighted_scores
        ).ravel()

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

        recommendations = []

        for product_position in ranked_positions:
            score = float(
                user_scores[product_position]
            )

            if score <= 0:
                continue

            product_id = (
                self.position_to_product[
                    int(product_position)
                ]
            )

            if product_id in seen_products:
                continue

            recommendations.append(
                {
                    "parent_asin": product_id,
                    "score": score,
                }
            )

            if len(recommendations) >= k:
                break

        return pd.DataFrame(
            recommendations
        )