# search_products
# get_product_details
# search_reviews
# summarize_reviews

import re
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from database_creations.database import ProductDatabase
from database_creations.vector_store import ReviewVectorStore


db = ProductDatabase()
review_store = ReviewVectorStore()


def extract_budget(query):
    query = query.lower()

    patterns = [
        r"under\s*(?:rs\.?|inr|₹)?\s*(\d+)",
        r"below\s*(?:rs\.?|inr|₹)?\s*(\d+)",
        r"less than\s*(?:rs\.?|inr|₹)?\s*(\d+)",
        r"within\s*(?:rs\.?|inr|₹)?\s*(\d+)",
        r"budget\s*(?:of)?\s*(?:rs\.?|inr|₹)?\s*(\d+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return float(match.group(1))

    return None


def extract_brand(query):
    known_brands = [
        "samsung",
        "apple",
        "sony",
        "boat",
        "noise",
        "jbl",
        "hp",
        "lenovo",
        "asus",
        "nike",
        "adidas",
        "puma",
        "amazon",
    ]

    query_lower = query.lower()

    for brand in known_brands:
        if brand in query_lower:
            return brand

    return None


def search_products(query, max_price=None, brand=None, min_rating=None, limit=5):
    """
    Search product database using query, budget, brand, and rating filters.
    """
    if max_price is None:
        max_price = extract_budget(query)

    if brand is None:
        brand = extract_brand(query)

    results = db.search_products(
        query=query,
        max_price=max_price,
        brand=brand,
        min_rating=min_rating,
        limit=limit,
    )

    return {
        "query": query,
        "max_price": max_price,
        "brand": brand,
        "results": results,
    }


def get_product_details(product_id):
    """
    Get complete product details for one product.
    """
    product = db.get_product_by_id(product_id)

    return {
        "product_id": product_id,
        "product": product,
    }


def search_reviews(query, product_id=None, top_k=5):
    """
    Search review vector store using semantic similarity.
    """
    results = review_store.search_reviews(
        query=query,
        top_k=top_k,
        product_id=product_id,
    )

    return {
        "query": query,
        "product_id": product_id,
        "reviews": results,
    }


def summarize_reviews(product_id, top_k=5):
    """
    Summarize customer reviews for one product.
    """
    summary = review_store.summarize_reviews(
        product_id=product_id,
        top_k=top_k,
    )

    return summary


def recommend_products(query, limit=5):
    """
    Search products and attach review summaries for explainable recommendation.
    """
    product_result = search_products(query=query, limit=limit)
    products = product_result["results"]

    recommendations = []

    for product in products:
        review_summary = summarize_reviews(product["product_id"], top_k=5)

        score = calculate_recommendation_score(
            product=product,
            review_summary=review_summary,
            max_price=product_result["max_price"],
        )

        recommendations.append(
            {
                "product": product,
                "review_summary": review_summary,
                "recommendation_score": score,
            }
        )

    recommendations.sort(
        key=lambda item: item["recommendation_score"],
        reverse=True,
    )

    return {
        "query": query,
        "recommendations": recommendations,
    }


def calculate_recommendation_score(product, review_summary, max_price=None):
    product_rating = product.get("product_rating") or 0
    rating_count = product.get("rating_count") or 0
    review_rating = review_summary.get("average_review_rating") or 0
    review_count = review_summary.get("review_count") or 0

    price_score = 0

    if max_price and product.get("price"):
        price_score = max(0, (max_price - product["price"]) / max_price)

    score = (
        product_rating * 2
        + review_rating * 2
        + min(rating_count, 1000) / 1000
        + min(review_count, 10) / 10
        + price_score
    )

    return round(score, 2)


def main():
    print("Testing MCP tool logic...\n")

    result = recommend_products(
        query="good product under 5000",
        limit=3,
    )

    print("Query:", result["query"])
    print("\nRecommendations:")

    for item in result["recommendations"]:
        product = item["product"]
        print(
            product["product_name"],
            "| Price:",
            product["price"],
            "| Score:",
            item["recommendation_score"],
        )


if __name__ == "__main__":
    main()