#Agent
# ↓
#MCP Client
# ↓
#Product MCP Server
# ↓
#search_products / search_reviews / recommend_products
# ↓
#SQLite + FAISS


import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(BASE_DIR))

from mcp_server.tools import (
    get_product_details,
    recommend_products,
    search_products,
    search_reviews,
    summarize_reviews,
)


mcp = FastMCP("product-recommendation-server")


@mcp.tool()
def mcp_search_products(
    query: str,
    max_price: float | None = None,
    brand: str | None = None,
    min_rating: float | None = None,
    limit: int = 5,
) -> dict:
    """
    Search products by query, budget, brand, and rating.
    """
    return search_products(
        query=query,
        max_price=max_price,
        brand=brand,
        min_rating=min_rating,
        limit=limit,
    )


@mcp.tool()
def mcp_get_product_details(product_id: str) -> dict:
    """
    Get detailed information for one product.
    """
    return get_product_details(product_id)


@mcp.tool()
def mcp_search_reviews(
    query: str,
    product_id: str | None = None,
    top_k: int = 5,
) -> dict:
    """
    Search customer reviews using the FAISS review vector store.
    """
    return search_reviews(
        query=query,
        product_id=product_id,
        top_k=top_k,
    )


@mcp.tool()
def mcp_summarize_reviews(product_id: str, top_k: int = 5) -> dict:
    """
    Summarize customer reviews for one product.
    """
    return summarize_reviews(
        product_id=product_id,
        top_k=top_k,
    )


@mcp.tool()
def mcp_recommend_products(query: str, limit: int = 5) -> dict:
    """
    Recommend products using product search + review intelligence.
    """
    return recommend_products(
        query=query,
        limit=limit,
    )


if __name__ == "__main__":
    mcp.run()