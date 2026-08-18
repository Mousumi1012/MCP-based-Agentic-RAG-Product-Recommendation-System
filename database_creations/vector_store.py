# 1. Read data/processed/reviews.csv
# 2. Convert review text into embeddings
# 3. Store embeddings in a FAISS index
# 4. Search similar reviews for a user query or product

from pathlib import Path
import pickle

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
VECTOR_DIR = BASE_DIR / "vector_store"

REVIEWS_FILE = PROCESSED_DIR / "reviews.csv"
INDEX_FILE = VECTOR_DIR / "reviews.index"
METADATA_FILE = VECTOR_DIR / "reviews_metadata.pkl"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class ReviewVectorStore:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.metadata = []

    def build_index(self):
        VECTOR_DIR.mkdir(parents=True, exist_ok=True)

        reviews = pd.read_csv(REVIEWS_FILE)

        reviews["cleaned_review_text"] = (
            reviews["cleaned_review_text"]
            .fillna(reviews["review_text"])
            .fillna("")
            .astype(str)
        )

        reviews = reviews[reviews["cleaned_review_text"].str.strip() != ""]

        texts = reviews["cleaned_review_text"].tolist()

        print(f"Creating embeddings for {len(texts)} reviews...")
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        embeddings = np.array(embeddings).astype("float32")

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        metadata = reviews[
            [
                "product_id",
                "review_id",
                "review_rating",
                "review_title",
                "review_text",
                "cleaned_review_text",
                "sentiment_score",
                "sentiment_label",
                "verified_purchase",
                "helpful_votes",
            ]
        ].to_dict(orient="records")

        faiss.write_index(index, str(INDEX_FILE))

        with open(METADATA_FILE, "wb") as file:
            pickle.dump(metadata, file)

        print("\nFAISS review index created.")
        print(f"Index path: {INDEX_FILE}")
        print(f"Metadata path: {METADATA_FILE}")

    def load_index(self):
        if not INDEX_FILE.exists() or not METADATA_FILE.exists():
            raise FileNotFoundError(
                "Vector index not found. Run build_index() first."
            )

        self.index = faiss.read_index(str(INDEX_FILE))

        with open(METADATA_FILE, "rb") as file:
            self.metadata = pickle.load(file)

    def search_reviews(self, query, top_k=5, product_id=None):
        if self.index is None:
            self.load_index()

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        )

        query_embedding = np.array(query_embedding).astype("float32")

        scores, indices = self.index.search(query_embedding, top_k * 5)

        results = []

        for score, index_position in zip(scores[0], indices[0]):
            if index_position == -1:
                continue

            review = self.metadata[index_position]

            if product_id and review["product_id"] != product_id:
                continue

            result = dict(review)
            result["similarity_score"] = float(score)
            results.append(result)

            if len(results) >= top_k:
                break

        return results

    def summarize_reviews(self, product_id, top_k=5):
        if self.index is None:
            self.load_index()

        reviews = [
            review
            for review in self.metadata
            if str(review["product_id"]) == str(product_id)
       ]

        reviews = sorted(
            reviews,
            key=lambda review: (
                review.get("helpful_votes", 0),
                review.get("review_rating", 0),
           ),
            reverse=True,
     )

        reviews = reviews[:top_k]

        if not reviews:
            return {
                "product_id": product_id,
                "review_count": 0,
                "average_review_rating": 0,
                "positive_points": [],
                "negative_points": ["No reviews found for this product."],
                "evidence_reviews": [],
            }

        average_rating = sum(review["review_rating"] for review in reviews) / len(reviews)

        positive_reviews = [
            review
            for review in reviews
            if review["sentiment_label"] == "positive"
        ]

        negative_reviews = [
            review
            for review in reviews
            if review["sentiment_label"] in ["negative", "neutral"]
        ]

        return {
            "product_id": product_id,
            "review_count": len(reviews),
            "average_review_rating": round(average_rating, 2),
            "positive_points": [
                review["cleaned_review_text"]
                for review in positive_reviews[:2]
            ],
            "negative_points": [
                review["cleaned_review_text"]
                for review in negative_reviews[:2]
            ],
            "evidence_reviews": [
                review["cleaned_review_text"]
                for review in reviews[:3]
            ],
        }


def main():
    store = ReviewVectorStore()
    store.build_index()

    print("\nTest review search:")
    results = store.search_reviews("good quality and value", top_k=3)

    for review in results:
        print(
            review["product_id"],
            "| Rating:",
            review["review_rating"],
            "|",
            review["cleaned_review_text"][:120],
        )


if __name__ == "__main__":
    main()