from pathlib import Path

from src.recommender.hybrid import HybridRecommender
from src.recommender.preprocessing import (
    load_and_preprocess_data,
)


DATA_PATH = Path(
    "/Users/ruquaya/Downloads/Electronics.jsonl.gz"
)


reviews, train, test = load_and_preprocess_data(
    data_path=DATA_PATH,
    max_reviews=100_000,
)


model = HybridRecommender(
    nmf_weight=0.8,
    popularity_weight=0.2,
)

model.fit(
    train,
    n_components=32,
    min_reviews=20,
)

user_id = train["user_id"].iloc[0]

print(
    f"Testing hybrid recommendations for user: {user_id}"
)

recommendations = model.recommend(
    user_id=user_id,
    k=10,
)

print(recommendations)