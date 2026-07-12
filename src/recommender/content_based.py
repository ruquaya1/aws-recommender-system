from __future__ import annotations

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class ContentBasedRecommender:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000,
        )

        self.tfidf_matrix = None
        self.products = None
        self.index = None

    def fit(self, products: pd.DataFrame):
        required = {"parent_asin", "product_title"}

        missing = required - set(products.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        self.products = (
            products.drop_duplicates("parent_asin")
            .reset_index(drop=True)
        )

        text = (
            self.products["product_title"]
            .fillna("")
            .astype(str)
        )

        if "categories" in self.products.columns:
            text += " " + (
                self.products["categories"]
                .fillna("")
                .astype(str)
            )

        self.tfidf_matrix = self.vectorizer.fit_transform(text)

        self.index = pd.Series(
            self.products.index,
            index=self.products["parent_asin"],
        )

        return self

    def recommend(
        self,
        parent_asin: str,
        k: int = 10,
    ) -> pd.DataFrame:

        if parent_asin not in self.index:
            raise KeyError(f"Unknown product: {parent_asin}")

        idx = self.index[parent_asin]

        scores = linear_kernel(
            self.tfidf_matrix[idx],
            self.tfidf_matrix,
        ).flatten()

        similar = scores.argsort()[::-1]

        recommendations = []

        for i in similar:
            if i == idx:
                continue

            recommendations.append(
                {
                    "parent_asin": self.products.iloc[i]["parent_asin"],
                    "product_title": self.products.iloc[i]["product_title"],
                    "score": float(scores[i]),
                }
            )

            if len(recommendations) == k:
                break

        return pd.DataFrame(recommendations)