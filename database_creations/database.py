#1. Read data/processed/products.csv
#2. Store products in SQLite database
#3. Provide search functions for product recommendation


from pathlib import Path
import sqlite3
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DB_PATH = BASE_DIR / "products.db"


class ProductDatabase:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.create_table()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def create_table(self):
        with self.get_connection() as conn:
         conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                product_name TEXT,
                brand TEXT,
                category TEXT,
                about TEXT,
                description TEXT,
                price REAL,
                product_rating REAL,
                rating_count REAL,
                availability TEXT,
                product_url TEXT,
                search_text TEXT,
                available_review_count INTEGER
            )
            """
        )

        existing_columns = [
            row[1]
            for row in conn.execute("PRAGMA table_info(products)").fetchall()
        ]

        if "available_review_count" not in existing_columns:
            conn.execute(
                "ALTER TABLE products ADD COLUMN available_review_count INTEGER DEFAULT 0"
            )

    def load_products_from_csv(self):
        products_path = PROCESSED_DIR / "products.csv"
        products = pd.read_csv(products_path)

        with self.get_connection() as conn:
            conn.execute("DELETE FROM products")

            products.to_sql(
                "products",
                conn,
                if_exists="append",
                index=False,
            )

        print(f"Loaded {len(products)} products into SQLite database.")
        print(f"Database path: {self.db_path}")

    def search_products(
        self,
        query="",
        max_price=None,
        brand=None,
        min_rating=None,
        limit=5,
    ):
        sql = """
            SELECT
                product_id,
                product_name,
                brand,
                category,
                about,
                description,
                price,
                product_rating,
                rating_count,
                availability,
                product_url,
                search_text,
                available_review_count
            FROM products
            WHERE 1 = 1
        """

        params = []

        if max_price is not None:
            sql += " AND price <= ?"
            params.append(max_price)

        if brand:
            sql += " AND LOWER(brand) LIKE ?"
            params.append(f"%{brand.lower()}%")

        if min_rating is not None:
            sql += " AND product_rating >= ?"
            params.append(min_rating)

        if query:
            stop_words = {
                "suggest",
                "recommend",
                "show",
                "find",
                "give",
                "need",
                "want",
                "under",
                "below",
                "less",
                "than",
                "within",
                "budget",
                "with",
                "good",
                "best",
                "reviews",
                "review",
                "customer",
                "customers",
                "rating",
                "rated",
                "product",
                "products",
            }

            query_words = [
                word.strip().lower()
                for word in query.split()
                if len(word.strip()) > 2 and word.strip().lower() not in stop_words
            ]

            if query_words:
                like_conditions = []
                for word in query_words:
                    like_conditions.append("LOWER(search_text) LIKE ?")
                    params.append(f"%{word}%")

                sql += " AND (" + " AND ".join(like_conditions) + ")"

        sql += """
            ORDER BY
            available_review_count DESC,
            product_rating DESC,
            rating_count DESC,
            price ASC
            LIMIT ?
        """
        params.append(limit)

        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()

        return [dict(row) for row in rows]

    def get_product_by_id(self, product_id):
        sql = """
            SELECT *
            FROM products
            WHERE product_id = ?
        """

        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(sql, [product_id]).fetchone()

        if row is None:
            return None

        return dict(row)


def main():
    db = ProductDatabase()
    db.load_products_from_csv()

    print("\nTest search:")
    results = db.search_products(
        query="running shoes",
        max_price=3000,
        limit=3,
    )

    for product in results:
        print(
            product["product_name"],
            "| Rs.",
            product["price"],
            "| Rating:",
            product["product_rating"],
        )


if __name__ == "__main__":
    main()