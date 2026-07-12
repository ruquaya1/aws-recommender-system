from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.recommender.content_based import ContentBasedRecommender
from src.recommender.hybrid import HybridRecommender
from src.recommender.preprocessing import load_and_preprocess_data


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


DATA_PATH = Path(
    os.getenv(
        "DATA_PATH",
        "/Users/ruquaya/Downloads/Electronics.jsonl.gz",
    )
)

MAX_REVIEWS = int(
    os.getenv(
        "MAX_REVIEWS",
        "100000",
    )
)


hybrid_model: HybridRecommender | None = None
content_model: ContentBasedRecommender | None = None

train_data: pd.DataFrame | None = None
product_lookup: pd.DataFrame | None = None


def dataframe_records(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Convert a DataFrame into JSON-safe records."""

    clean_dataframe = dataframe.copy()

    clean_dataframe = clean_dataframe.where(
        pd.notna(clean_dataframe),
        None,
    )

    return clean_dataframe.to_dict(
        orient="records"
    )


@asynccontextmanager
async def lifespan(
    app: FastAPI,
):
    """
    Load data and train models when the API starts.

    For the later production version, these fitted models
    will be loaded from saved model files instead.
    """

    global hybrid_model
    global content_model
    global train_data
    global product_lookup

    logger.info(
        "Starting recommender API."
    )

    if not DATA_PATH.exists():
        logger.error(
            "Dataset not found at %s",
            DATA_PATH,
        )

        raise RuntimeError(
            f"Dataset not found at: {DATA_PATH}"
        )

    logger.info(
        "Loading and preprocessing data."
    )

    _, train_data, _ = load_and_preprocess_data(
        data_path=DATA_PATH,
        max_reviews=MAX_REVIEWS,
    )

    logger.info(
        "Training hybrid recommender."
    )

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

    logger.info(
        "Preparing product catalogue."
    )

    product_lookup = (
        train_data.groupby("parent_asin")
        .agg(
            product_title=("title", "first"),
        )
        .reset_index()
    )

    logger.info(
        "Training content-based recommender."
    )

    content_model = ContentBasedRecommender()

    content_model.fit(
        product_lookup
    )

    logger.info(
        "All models loaded successfully."
    )

    yield

    logger.info(
        "Shutting down recommender API."
    )


app = FastAPI(
    title="AWS Recommender System API",
    description=(
        "Production-style API for personalised "
        "Amazon Electronics recommendations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "AWS Recommender System API",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    models_ready = (
        hybrid_model is not None
        and content_model is not None
        and train_data is not None
    )

    if not models_ready:
        raise HTTPException(
            status_code=503,
            detail="Models are not ready.",
        )

    return {
        "status": "healthy",
        "models_ready": True,
        "training_rows": len(train_data),
        "users": int(
            train_data["user_id"].nunique()
        ),
        "products": int(
            train_data[
                "parent_asin"
            ].nunique()
        ),
    }


@app.get(
    "/recommendations/{user_id}"
)
def recommendations(
    user_id: str,
    k: int = Query(
        default=10,
        ge=1,
        le=100,
        description=(
            "Number of recommendations to return."
        ),
    ),
) -> dict[str, Any]:
    if hybrid_model is None:
        raise HTTPException(
            status_code=503,
            detail="Recommendation model is not ready.",
        )

    try:
        results = hybrid_model.recommend(
            user_id=user_id,
            k=k,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    is_known_user = (
        hybrid_model.nmf_model is not None
        and user_id
        in hybrid_model.nmf_model.user_to_position
    )

    return {
        "user_id": user_id,
        "known_user": is_known_user,
        "strategy": (
            "hybrid"
            if is_known_user
            else "popularity_cold_start"
        ),
        "count": len(results),
        "recommendations": dataframe_records(
            results
        ),
    }


@app.get(
    "/similar-products/{product_id}"
)
def similar_products(
    product_id: str,
    k: int = Query(
        default=10,
        ge=1,
        le=100,
        description=(
            "Number of similar products to return."
        ),
    ),
) -> dict[str, Any]:
    if content_model is None:
        raise HTTPException(
            status_code=503,
            detail="Content model is not ready.",
        )

    try:
        results = content_model.recommend(
            parent_asin=product_id,
            k=k,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown product: {product_id}",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return {
        "product_id": product_id,
        "count": len(results),
        "similar_products": dataframe_records(
            results
        ),
    }