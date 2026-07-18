# AWS Recommender System

A production-style recommendation system built in Python using Amazon Electronics review data.

## Features

- Popularity-based recommender
- Collaborative filtering
- Matrix Factorization (NMF)
- Content-based recommender
- Hybrid recommender
- Evaluation metrics
  - Precision@K
  - Recall@K
  - Hit Rate@K
  - NDCG@K
  - Coverage
- FastAPI REST API
- Interactive Swagger documentation

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- FastAPI
- Uvicorn

## Dataset

Amazon Electronics Reviews Dataset

## API

Run:

```bash
uvicorn api.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

Endpoints:

- GET `/health`
- GET `/recommendations/{user_id}`
- GET `/similar-products/{product_id}`

## Project Structure

```
api/
scripts/
src/
tests/
models/
```

## Models

- Popularity Recommender
- Collaborative Filtering
- Matrix Factorization (NMF)
- Content-Based Filtering
- Hybrid Recommender

## Example

The API returns personalized recommendations such as:

```json
{
  "user_id": "...",
  "strategy": "hybrid",
  "recommendations": [
    {
      "parent_asin": "...",
      "product_title": "...",
      "hybrid_score": 0.72
    }
  ]
}
```

## Evaluation

| Metric | Value |
|---------|-------|
| Precision@10 | 0.000909 |
| Recall@10 | 0.009091 |
| Hit Rate@10 | 0.009091 |
| NDCG@10 | 0.004825 |
| Coverage | 0.006770 |