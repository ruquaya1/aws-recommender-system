from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(
    os.getenv(
        "DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "reviews.parquet",
    )
)

MODEL_DIR = Path(
    os.getenv(
        "MODEL_DIR",
        PROJECT_ROOT / "models",
    )
)

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        MODEL_DIR / "recommender.pkl",
    )
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2",
)

TOP_K = int(
    os.getenv(
        "TOP_K",
        "10",
    )
)

MIN_USER_INTERACTIONS = int(
    os.getenv(
        "MIN_USER_INTERACTIONS",
        "5",
    )
)

NMF_COMPONENTS = int(
    os.getenv(
        "NMF_COMPONENTS",
        "32",
    )
)

RANDOM_STATE = int(
    os.getenv(
        "RANDOM_STATE",
        "42",
    )
)

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO",
)