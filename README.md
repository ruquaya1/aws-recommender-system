# AWS Hybrid Recommender System

A hybrid recommendation system built using the Amazon Electronics Reviews dataset. It combines NMF matrix factorisation with popularity-based ranking for personalised recommendations and uses content-based filtering to find similar products.

The models are served through a FastAPI API, packaged with Docker, and deployed on Amazon EC2. The trained model is also stored in Amazon S3.

## What It Does

- Generates personalised recommendations for existing users
- Handles new users using popularity-based recommendations
- Finds similar products using content-based filtering
- Exposes recommendations through a FastAPI REST API
- Provides interactive API documentation through Swagger
- Runs inside a Docker container on Amazon EC2

## Project Flow

```mermaid
flowchart TD
    A["Amazon Electronics Reviews"] --> B["Data Cleaning and Preprocessing"]
    B --> C["Chronological Train-Test Split"]

    C --> D["Popularity Model"]
    C --> E["Collaborative Filtering"]
    C --> F["NMF Matrix Factorisation"]
    C --> G["Content-Based Model"]

    D --> H["Hybrid Recommender"]
    F --> H

    H --> I["Personalised Recommendations"]
    D --> J["New-User Recommendations"]
    G --> K["Similar-Product Recommendations"]

    I --> L["Saved Model Bundle"]
    J --> L
    K --> L

    L --> M["FastAPI"]
    M --> N["Docker"]
    N --> O["Amazon EC2"]

    L --> P["Amazon S3"]
```

## Recommendation Models

- **Popularity-based recommender:** recommends highly rated and frequently reviewed products.
- **Collaborative filtering:** recommends products using the preferences of similar users.
- **NMF matrix factorisation:** learns latent user and product features to generate personalised recommendations.
- **Content-based filtering:** finds similar products using TF-IDF representations of product titles.
- **Hybrid recommender:** combines NMF personalised scores with popularity scores.

The main recommendation endpoint uses the NMF and popularity hybrid. The similar-products endpoint uses the content-based model.

## Evaluation

The data was split chronologically by keeping each user’s latest interaction for testing and using their earlier interactions for training.

The models were evaluated using:

- Precision@K
- Recall@K
- Hit Rate@K
- NDCG@K
- Coverage


## Tech Stack

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- FastAPI
- Uvicorn
- Pytest
- Docker
- Amazon EC2
- Amazon S3
- AWS IAM
- GitHub Actions

## AWS Services Used

- Amazon EC2 – application hosting
- Amazon S3 – model storage
- IAM – secure access to AWS resources

## Project Structure

```text
api/                 FastAPI application
notebook/            Model-development notebook
scripts/             Training and evaluation scripts
src/recommender/     Recommendation models and preprocessing
tests/               Tests
models/              Saved model artefacts
Dockerfile           Docker configuration
requirements.txt     Python dependencies
```

## Running the Project Locally

Clone the repository:

```bash
git clone https://github.com/ruquaya1/aws-recommender-system.git
cd aws-recommender-system
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set the dataset path:

```bash
export DATA_PATH=/path/to/Electronics.jsonl.gz
```

Train the models:

```bash
python -m scripts.train
```

Start the API:

```bash
python -m uvicorn api.main:app --reload
```

Open the Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the API and models are available |
| GET | `/recommendations/{user_id}` | Returns recommendations for a user |
| GET | `/similar-products/{product_id}` | Returns similar products |

Example request:

```bash
curl "http://127.0.0.1:8000/recommendations/USER_ID?k=10"
```

Example response:

```json
{
  "user_id": "USER_ID",
  "known_user": true,
  "strategy": "hybrid",
  "count": 10,
  "recommendations": [
    {
      "parent_asin": "B001234",
      "product_title": "Example Product",
      "hybrid_score": 0.72
    }
  ]
}
```

## Running with Docker

Build the Docker image:

```bash
docker build -t aws-recommender-system .
```

Run the API:

```bash
docker run -d \
  -p 8000:8000 \
  -v "$(pwd)/models:/app/models" \
  --name recommender-api \
  aws-recommender-system
```

The Swagger documentation will be available at:

```text
http://localhost:8000/docs
```

## AWS Deployment

The application was deployed in a Docker container on an Amazon EC2 instance running Amazon Linux.

The deployment involved:

- Configuring the EC2 instance
- Installing Docker and Git
- Expanding the EC2 storage volume
- Training the model on EC2
- Running the FastAPI application in Docker
- Configuring security-group access
- Uploading the trained model to Amazon S3
- Using an IAM role for AWS permissions

The deployed API currently loads the model from storage on the EC2 instance. Loading the model directly from S3 is planned as a future improvement.


## Future Improvements

- Improve automated test coverage
- Compare and tune the recommendation models
- Add content-based information to the hybrid ranking
- Load the model directly from Amazon S3
- Add API authentication
- Add CloudWatch monitoring
- Automate deployment to EC2
