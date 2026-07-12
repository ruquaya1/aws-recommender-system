from __future__ import annotations

import argparse
from pathlib import Path

from src.recommender.collaborative import UserBasedCFRecommender
from src.recommender.evaluation import (
    evaluate_recommender,
    print_evaluation_results,
)
from src.recommender.hybrid import HybridRecommender
from src.recommender.matrix_factorization import NMFRecommender
from src.recommender.popularity import PopularityRecommender
from src.recommender.preprocessing import load_and_preprocess_data


DEFAULT_DATA_PATH = Path(
    "/Users/ruquaya/Downloads/Electronics.jsonl.gz"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate recommender models."
    )

    parser.add_argument(
        "--model",
        choices=[
            "popularity",
            "collaborative",
            "nmf",
            "hybrid",
        ],
        default="popularity",
    )

    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
    )

    parser.add_argument(
        "--max-reviews",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--max-users",
        type=int,
        default=500,
        help=(
            "Number of test users to evaluate. "
            "Use 0 to evaluate every user."
        ),
    )

    parser.add_argument(
        "--k",
        type=int,
        default=10,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    _, train_data, test_data = (
        load_and_preprocess_data(
            data_path=args.data_path,
            max_reviews=args.max_reviews,
        )
    )

    if args.max_users > 0:
        selected_users = (
            test_data["user_id"]
            .drop_duplicates()
            .head(args.max_users)
        )

        evaluation_test_data = test_data[
            test_data["user_id"].isin(
                selected_users
            )
        ].copy()
    else:
        evaluation_test_data = (
            test_data.copy()
        )

    training_products = set(
        train_data["parent_asin"]
        .astype(str)
    )

    print(
        f"\nEvaluating model: {args.model}"
    )

    print(
        "Test users:",
        evaluation_test_data[
            "user_id"
        ].nunique(),
    )

    if args.model == "popularity":
        model = PopularityRecommender(
            min_reviews=20
        )

        model.fit(train_data)

        def recommend(
            user_id: str,
            k: int,
        ):
            seen_products = set(
                train_data.loc[
                    train_data["user_id"].eq(
                        user_id
                    ),
                    "parent_asin",
                ]
            )

            return model.recommend(
                k=k,
                excluded_products=(
                    seen_products
                ),
            )

    elif args.model == "collaborative":
        model = UserBasedCFRecommender(
            n_neighbors=20
        )

        model.fit(train_data)

        def recommend(
            user_id: str,
            k: int,
        ):
            return model.recommend(
                user_id=user_id,
                k=k,
            )

    elif args.model == "nmf":
        model = NMFRecommender(
            n_components=32,
            random_state=42,
            max_iter=300,
        )

        model.fit(train_data)

        def recommend(
            user_id: str,
            k: int,
        ):
            return model.recommend(
                user_id=user_id,
                k=k,
            )

    else:
        model = HybridRecommender(
            nmf_weight=0.8,
            popularity_weight=0.2,
        )

        model.fit(
            train_data,
            n_components=32,
            min_reviews=20,
            random_state=42,
        )

        def recommend(
            user_id: str,
            k: int,
        ):
            return model.recommend(
                user_id=user_id,
                k=k,
            )

    results = evaluate_recommender(
        recommendation_function=recommend,
        test_data=evaluation_test_data,
        training_products=training_products,
        k=args.k,
    )

    print()

    print_evaluation_results(
        results,
        k=args.k,
    )


if __name__ == "__main__":
    main()