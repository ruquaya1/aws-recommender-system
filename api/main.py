from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        "models/recommender_bundle.joblib",
    )
)


app = FastAPI(
    title="Amazon Electronics Recommender API",
    description=(
        "API for personalised Amazon Electronics "
        "product recommendations."
    ),
    version="1.0.0",
)


def dataframe_records(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:
    clean_dataframe = dataframe.copy()

    clean_dataframe = clean_dataframe.where(
        pd.notna(clean_dataframe),
        None,
    )

    return clean_dataframe.to_dict(
        orient="records"
    )


logger.info("Starting recommender API.")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model bundle not found: {MODEL_PATH}\n"
        "Run: python -m scripts.train"
    )

logger.info(
    "Loading saved model bundle from %s",
    MODEL_PATH,
)

model_bundle = joblib.load(MODEL_PATH)

hybrid_model = model_bundle["hybrid_model"]
content_model = model_bundle["content_model"]
product_lookup = model_bundle["product_lookup"]
metadata = model_bundle["metadata"]

logger.info("Saved models loaded successfully.")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Amazon Electronics Recommender API",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "models_ready": True,
        "model_path": str(MODEL_PATH),
        "metadata": metadata,
    }


@app.get("/recommendations/{user_id}")
def recommendations(
    user_id: str,
    k: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Number of recommendations to return.",
    ),
) -> dict[str, Any]:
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


@app.get("/similar-products/{product_id}")
def similar_products(
    product_id: str,
    k: int = Query(
        default=10,
        ge=1,
        le=100,
        description="Number of similar products to return.",
    ),
) -> dict[str, Any]:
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