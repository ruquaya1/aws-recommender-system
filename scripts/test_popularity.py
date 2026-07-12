from pathlib import Path

from src.recommender.popularity import (
    PopularityRecommender,
)
from src.recommender.preprocessing import (
    load_and_preprocess_data,
)


DATA_PATH = Path(
    "/Users/ruquaya/Downloads/Electronics.jsonl.gz"
)


reviews, train, test = (
    load_and_preprocess_data(
        data_path=DATA_PATH,
        max_reviews=100_000,
    )
)


model = PopularityRecommender(
    min_reviews=20
)

model.fit(train)

recommendations = model.recommend(
    k=10
)

print(recommendations)