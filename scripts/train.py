from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib

from src.recommender.content_based import ContentBasedRecommender
from src.recommender.hybrid import HybridRecommender
from src.recommender.preprocessing import load_and_preprocess_data


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


import os

DATA_PATH = Path(
    os.getenv("DATA_PATH", "/data/Electronics.jsonl.gz")
)

MODEL_DIR = Path("models")

MODEL_PATH = MODEL_DIR / "recommender_bundle.joblib"


def main() -> None:
    logger.info("Loading and preprocessing data.")

    _, train_data, test_data = load_and_preprocess_data(
        data_path=DATA_PATH,
        max_reviews=100_000,
    )

    logger.info("Training hybrid recommender.")

    hybrid_model = HybridRecommender(
        nmf_weight=0.8,
        popularity_weight=0.2,
    )

    hybrid_model.fit(
        train_data,
        n_components=32,
        min_reviews=20,
        random_state=42,
    )

    logger.info("Preparing product catalogue.")

    product_lookup = (
        train_data.groupby("parent_asin")
        .agg(
            product_title=("title", "first"),
        )
        .reset_index()
    )

    logger.info("Training content-based recommender.")

    content_model = ContentBasedRecommender()

    content_model.fit(product_lookup)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_bundle = {
        "hybrid_model": hybrid_model,
        "content_model": content_model,
        "product_lookup": product_lookup,
        "metadata": {
            "trained_at": datetime.now(UTC).isoformat(),
            "training_rows": len(train_data),
            "test_rows": len(test_data),
            "users": int(
                train_data["user_id"].nunique()
            ),
            "products": int(
                train_data["parent_asin"].nunique()
            ),
            "max_reviews": 100_000,
            "nmf_components": 32,
        },
    }

    logger.info(
        "Saving model bundle to %s.",
        MODEL_PATH,
    )

    joblib.dump(
        model_bundle,
        MODEL_PATH,
        compress=0,
    )

    logger.info("Training completed successfully.")
    logger.info(
        "Saved model size: %.2f MB",
        MODEL_PATH.stat().st_size
        / (1024 * 1024),
    )


if __name__ == "__main__":
    main()