from pathlib import Path

from src.recommender.content_based import ContentBasedRecommender
from src.recommender.preprocessing import load_and_preprocess_data


DATA_PATH = Path(
    "/Users/ruquaya/Downloads/Electronics.jsonl.gz"
)


reviews, train, test = load_and_preprocess_data(
    data_path=DATA_PATH,
    max_reviews=100_000,
)

products = (
    train.groupby("parent_asin")
    .agg(
        product_title=("title", "first"),
    )
    .reset_index()
)

model = ContentBasedRecommender()

model.fit(products)

product_id = products["parent_asin"].iloc[0]

print(f"Testing similar products for: {product_id}")

recommendations = model.recommend(
    parent_asin=product_id,
    k=10,
)

print(recommendations)