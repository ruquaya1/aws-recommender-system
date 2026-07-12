from pathlib import Path

from src.recommender.preprocessing import load_and_preprocess_data

DATA_PATH = Path("/Users/ruquaya/Downloads/Electronics.jsonl.gz")

reviews, train_data, test_data = load_and_preprocess_data(
    data_path=DATA_PATH,
    max_reviews=100_000,
)

print("Reviews:", reviews.shape)
print("Train:", train_data.shape)
print("Test:", test_data.shape)