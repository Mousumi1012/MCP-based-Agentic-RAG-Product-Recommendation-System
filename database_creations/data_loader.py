# 1. Read raw dataset files from data/raw
# 2. Clean product and review columns
# 3. Align products and reviews by product_id
# 4. Save smaller processed files into data/processed

from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PRODUCTS_FILE = "products.csv"
REVIEWS_FILE = "reviews.csv"

MAX_PRODUCTS = 5000
MAX_REVIEWS = 20000
ONLY_PRODUCTS_WITH_REVIEWS = True


def load_raw_data():
    products_path = RAW_DIR / PRODUCTS_FILE
    reviews_path = RAW_DIR / REVIEWS_FILE

    products_df = pd.read_csv(products_path)
    reviews_df = pd.read_csv(reviews_path)

    return products_df, reviews_df


def clean_products(products_df):
    selected_columns = [
        "asin",
        "title",
        "brand_name",
        "breadcrumbs",
        "about_item",
        "product_description",
        "price_value",
        "rating_stars",
        "rating_count",
        "availability",
        "product_url",
    ]

    products = products_df[selected_columns].copy()

    products = products.rename(
        columns={
            "asin": "product_id",
            "title": "product_name",
            "brand_name": "brand",
            "breadcrumbs": "category",
            "about_item": "about",
            "product_description": "description",
            "price_value": "price",
            "rating_stars": "product_rating",
            "rating_count": "rating_count",
            "availability": "availability",
            "product_url": "product_url",
        }
    )

    products["product_id"] = products["product_id"].fillna("").astype(str)
    products["product_name"] = products["product_name"].fillna("").astype(str)
    products["brand"] = products["brand"].fillna("Unknown").astype(str)
    products["category"] = products["category"].fillna("General").astype(str)
    products["about"] = products["about"].fillna("").astype(str)
    products["description"] = products["description"].fillna("").astype(str)
    products["availability"] = products["availability"].fillna("Unknown").astype(str)
    products["product_url"] = products["product_url"].fillna("").astype(str)

    products["price"] = pd.to_numeric(products["price"], errors="coerce")

    products["product_rating"] = (
        products["product_rating"]
        .astype(str)
        .str.extract(r"(\d+\.?\d*)")[0]
    )
    products["product_rating"] = pd.to_numeric(
        products["product_rating"],
        errors="coerce",
    ).fillna(0)

    products["rating_count"] = (
        products["rating_count"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.extract(r"(\d+)")[0]
    )
    products["rating_count"] = pd.to_numeric(
        products["rating_count"],
        errors="coerce",
    ).fillna(0)

    products = products.dropna(subset=["price"])
    products = products[products["product_id"].str.strip() != ""]
    products = products[products["product_name"].str.strip() != ""]
    products = products.drop_duplicates(subset=["product_id"])

    products["search_text"] = (
        products["product_name"]
        + " "
        + products["brand"]
        + " "
        + products["category"]
        + " "
        + products["about"]
        + " "
        + products["description"]
    )

    return products.reset_index(drop=True)


def clean_reviews(reviews_df):
    selected_columns = [
        "productASIN",
        "reviewID",
        "rating",
        "reviewTitle",
        "reviewText",
        "cleaned_review_text",
        "sentiment_score",
        "verifiedPurchase",
        "helpfulVoteCount",
    ]

    reviews = reviews_df[selected_columns].copy()

    reviews = reviews.rename(
        columns={
            "productASIN": "product_id",
            "reviewID": "review_id",
            "rating": "review_rating",
            "reviewTitle": "review_title",
            "reviewText": "review_text",
            "cleaned_review_text": "cleaned_review_text",
            "sentiment_score": "sentiment_score",
            "verifiedPurchase": "verified_purchase",
            "helpfulVoteCount": "helpful_votes",
        }
    )

    reviews["product_id"] = reviews["product_id"].fillna("").astype(str)
    reviews["review_id"] = reviews["review_id"].fillna("").astype(str)
    reviews["review_title"] = reviews["review_title"].fillna("").astype(str)
    reviews["review_text"] = reviews["review_text"].fillna("").astype(str)

    reviews["cleaned_review_text"] = (
        reviews["cleaned_review_text"]
        .fillna(reviews["review_text"])
        .astype(str)
    )

    reviews["review_rating"] = pd.to_numeric(
        reviews["review_rating"],
        errors="coerce",
    )

    reviews["sentiment_score"] = pd.to_numeric(
        reviews["sentiment_score"],
        errors="coerce",
    ).fillna(0)

    reviews["helpful_votes"] = pd.to_numeric(
        reviews["helpful_votes"],
        errors="coerce",
    ).fillna(0)

    reviews = reviews.dropna(subset=["review_rating"])
    reviews = reviews[reviews["product_id"].str.strip() != ""]
    reviews = reviews[reviews["review_id"].str.strip() != ""]
    reviews = reviews[reviews["cleaned_review_text"].str.strip() != ""]
    reviews = reviews.drop_duplicates(subset=["review_id"])

    reviews["sentiment_label"] = reviews["sentiment_score"].apply(label_sentiment)

    return reviews.reset_index(drop=True)


def label_sentiment(score):
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def align_products_and_reviews(products, reviews):
    reviewed_product_ids = set(reviews["product_id"].unique())
    product_ids = set(products["product_id"].unique())
    common_product_ids = reviewed_product_ids.intersection(product_ids)

    products = products[products["product_id"].isin(common_product_ids)].copy()
    reviews = reviews[reviews["product_id"].isin(common_product_ids)].copy()

    review_counts = reviews.groupby("product_id").size().to_dict()
    products["available_review_count"] = (
        products["product_id"].map(review_counts).fillna(0).astype(int)
    )

    products = products.sort_values(
        by=["available_review_count", "product_rating", "rating_count"],
        ascending=[False, False, False],
    )

    return products.reset_index(drop=True), reviews.reset_index(drop=True)


def sample_products_and_reviews(products, reviews):
    if MAX_PRODUCTS is not None:
        products = products.head(MAX_PRODUCTS).copy()

    sampled_product_ids = set(products["product_id"].unique())
    reviews = reviews[reviews["product_id"].isin(sampled_product_ids)].copy()

    reviews = reviews.sort_values(
        by=["product_id", "helpful_votes", "review_rating"],
        ascending=[True, False, False],
    )

    if MAX_REVIEWS is not None and len(reviews) > MAX_REVIEWS:
        product_count = max(1, products["product_id"].nunique())
        reviews_per_product = max(1, MAX_REVIEWS // product_count)

        reviews = (
            reviews.groupby("product_id", group_keys=False)
            .head(reviews_per_product)
            .copy()
        )

        if len(reviews) > MAX_REVIEWS:
            reviews = reviews.head(MAX_REVIEWS).copy()

    final_reviewed_product_ids = set(reviews["product_id"].unique())
    products = products[products["product_id"].isin(final_reviewed_product_ids)].copy()

    return products.reset_index(drop=True), reviews.reset_index(drop=True)


def save_processed_data(products, reviews):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    products_path = PROCESSED_DIR / "products.csv"
    reviews_path = PROCESSED_DIR / "reviews.csv"

    products.to_csv(products_path, index=False)
    reviews.to_csv(reviews_path, index=False)

    print("\nProcessed files created:")
    print(products_path)
    print(reviews_path)

    print("\nFinal processed shapes:")
    print("Products:", products.shape)
    print("Reviews:", reviews.shape)
    print("Unique reviewed products:", reviews["product_id"].nunique())


def main():
    products_df, reviews_df = load_raw_data()

    print("Raw products shape:", products_df.shape)
    print("Raw reviews shape:", reviews_df.shape)

    products = clean_products(products_df)
    reviews = clean_reviews(reviews_df)

    print("\nAfter cleaning:")
    print("Products:", products.shape)
    print("Reviews:", reviews.shape)

    if ONLY_PRODUCTS_WITH_REVIEWS:
        products, reviews = align_products_and_reviews(products, reviews)

        print("\nAfter product-review alignment:")
        print("Products:", products.shape)
        print("Reviews:", reviews.shape)
        print("Unique reviewed products:", reviews["product_id"].nunique())

    products, reviews = sample_products_and_reviews(products, reviews)

    print("\nAfter sampling:")
    print("Products:", products.shape)
    print("Reviews:", reviews.shape)
    print("Unique reviewed products:", reviews["product_id"].nunique())

    missing_review_products = set(products["product_id"]) - set(reviews["product_id"])

    if missing_review_products:
        print("\nWarning: Some products still have no reviews:")
        print(len(missing_review_products))
    else:
        print("\nAll processed products have at least one matching review.")

    save_processed_data(products, reviews)


if __name__ == "__main__":
    main()