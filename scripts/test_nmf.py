from pathlib import Path

from src.recommender.matrix_factorization import NMFRecommender
from src.recommender.preprocessing import load_and_preprocess_data


DATA_PATH = Path(
    "/Users/ruquaya/Downloads/Electronics.jsonl.gz"
)


reviews, train, test = load_and_preprocess_data(
    data_path=DATA_PATH,
    max_reviews=100_000,
)


model = NMFRecommender(
    n_components=32,
    random_state=42,
    max_iter=300,
)

model.fit(train)

user_id = train["user_id"].iloc[0]

print(f"Testing NMF recommendations for user: {user_id}")

recommendations = model.recommend(
    user_id=user_id,
    k=10,
)

print(recommendations)