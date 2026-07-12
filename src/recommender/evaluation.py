from __future__ import annotations

import logging
import math
from collections.abc import Callable

import pandas as pd


logger = logging.getLogger(__name__)


RecommendationFunction = Callable[
    [str, int],
    pd.DataFrame,
]


def precision_at_k(
    recommended_products: list[str],
    relevant_products: set[str],
    k: int,
) -> float:
    """Calculate Precision@K."""

    if k < 1:
        raise ValueError("k must be at least 1.")

    recommendations = recommended_products[:k]

    if not recommendations:
        return 0.0

    hits = sum(
        product_id in relevant_products
        for product_id in recommendations
    )

    return hits / k


def recall_at_k(
    recommended_products: list[str],
    relevant_products: set[str],
    k: int,
) -> float:
    """Calculate Recall@K."""

    if k < 1:
        raise ValueError("k must be at least 1.")

    if not relevant_products:
        return 0.0

    recommendations = recommended_products[:k]

    hits = sum(
        product_id in relevant_products
        for product_id in recommendations
    )

    return hits / len(relevant_products)


def hit_rate_at_k(
    recommended_products: list[str],
    relevant_products: set[str],
    k: int,
) -> float:
    """Return 1 when at least one relevant item appears in the top K."""

    recommendations = recommended_products[:k]

    return float(
        any(
            product_id in relevant_products
            for product_id in recommendations
        )
    )


def ndcg_at_k(
    recommended_products: list[str],
    relevant_products: set[str],
    k: int,
) -> float:
    """Calculate binary NDCG@K."""

    recommendations = recommended_products[:k]

    dcg = 0.0

    for rank, product_id in enumerate(
        recommendations,
        start=1,
    ):
        if product_id in relevant_products:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(
        len(relevant_products),
        k,
    )

    if ideal_hits == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            ideal_hits + 1,
        )
    )

    return dcg / ideal_dcg


def evaluate_recommender(
    recommendation_function: RecommendationFunction,
    test_data: pd.DataFrame,
    training_products: set[str],
    k: int = 10,
) -> dict[str, float | int]:
    """
    Evaluate a recommender against withheld test interactions.

    The recommendation function must accept:
        recommendation_function(user_id, k)

    It must return a DataFrame containing:
        parent_asin
    """

    if k < 1:
        raise ValueError("k must be at least 1.")

    required_columns = {
        "user_id",
        "parent_asin",
    }

    missing_columns = (
        required_columns - set(test_data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing test columns: {sorted(missing_columns)}"
        )

    grouped_test = (
        test_data.groupby("user_id")[
            "parent_asin"
        ]
        .apply(set)
    )

    evaluated_users = 0
    skipped_users = 0

    precision_scores: list[float] = []
    recall_scores: list[float] = []
    hit_rate_scores: list[float] = []
    ndcg_scores: list[float] = []

    recommended_catalog: set[str] = set()

    for user_id, relevant_products in grouped_test.items():
        relevant_set = {
            str(product_id)
            for product_id in relevant_products
            if str(product_id) in training_products
        }

        # The withheld product is absent from training,
        # so this model could never recommend it.
        if not relevant_set:
            skipped_users += 1

            logger.warning(
                "Skipping user %s because their test product "
                "does not exist in the training catalogue.",
                user_id,
            )

            continue

        try:
            recommendations = (
                recommendation_function(
                    str(user_id),
                    k,
                )
            )
        except KeyError:
            skipped_users += 1

            logger.warning(
                "Skipping unknown user during evaluation: %s",
                user_id,
            )

            continue
        except RuntimeError as exc:
            skipped_users += 1

            logger.warning(
                "Skipping user %s because recommendation failed: %s",
                user_id,
                exc,
            )

            continue

        if (
            recommendations is None
            or recommendations.empty
            or "parent_asin"
            not in recommendations.columns
        ):
            skipped_users += 1

            logger.warning(
                "Skipping user %s because no valid "
                "recommendations were returned.",
                user_id,
            )

            continue

        recommended_products = (
            recommendations["parent_asin"]
            .astype(str)
            .head(k)
            .tolist()
        )

        recommended_catalog.update(
            recommended_products
        )



        precision_scores.append(
            precision_at_k(
                recommended_products,
                relevant_set,
                k,
            )
        )

        recall_scores.append(
            recall_at_k(
                recommended_products,
                relevant_set,
                k,
            )
        )

        hit_rate_scores.append(
            hit_rate_at_k(
                recommended_products,
                relevant_set,
                k,
            )
        )

        ndcg_scores.append(
            ndcg_at_k(
                recommended_products,
                relevant_set,
                k,
            )
        )

        evaluated_users += 1

    coverage = (
        len(recommended_catalog)
        / len(training_products)
        if training_products
        else 0.0
    )

    return {
        "evaluated_users": evaluated_users,
        "skipped_users": skipped_users,
        "precision_at_k": (
            sum(precision_scores)
            / evaluated_users
            if evaluated_users
            else 0.0
        ),
        "recall_at_k": (
            sum(recall_scores)
            / evaluated_users
            if evaluated_users
            else 0.0
        ),
        "hit_rate_at_k": (
            sum(hit_rate_scores)
            / evaluated_users
            if evaluated_users
            else 0.0
        ),
        "ndcg_at_k": (
            sum(ndcg_scores)
            / evaluated_users
            if evaluated_users
            else 0.0
        ),
        "coverage": coverage,
    }


def print_evaluation_results(
    results: dict[str, float | int],
    k: int = 10,
) -> None:
    """Print evaluation metrics in a readable format."""

    print(
        "Evaluated users:",
        f"{int(results['evaluated_users']):,}",
    )

    print(
        "Skipped users:",
        f"{int(results['skipped_users']):,}",
    )

    print(
        f"Precision@{k}:",
        f"{float(results['precision_at_k']):.6f}",
    )

    print(
        f"Recall@{k}:",
        f"{float(results['recall_at_k']):.6f}",
    )

    print(
        f"Hit Rate@{k}:",
        f"{float(results['hit_rate_at_k']):.6f}",
    )

    print(
        f"NDCG@{k}:",
        f"{float(results['ndcg_at_k']):.6f}",
    )

    print(
        "Coverage:",
        f"{float(results['coverage']):.6f}",
    )