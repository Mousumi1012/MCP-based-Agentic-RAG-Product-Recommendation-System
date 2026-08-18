# recommendation_tool
# rag_tool
# respond


from typing import List, TypedDict

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from agent.llm import get_chat_model
from agent.rag import rag_answer
from agent.mcp_client import call_mcp_tool


class AgentState(TypedDict):
    messages: List[HumanMessage | AIMessage]
    next: str

 
llm = get_chat_model()


def route_query(state: AgentState) -> dict:
    """
    Decide which path should handle the user query.
    """

    last_message = state["messages"][-1]
    user_query = last_message.content

    prompt = f"""
You are an intent router for an e-commerce product recommendation assistant.

User query:
{user_query}

Choose exactly one route:

recommendation_tool:
Use this when the user wants product suggestions, filtering, price-based search,
category-based search, or best product recommendations.

rag_tool:
Use this when the user asks about reviews, pros and cons, customer feedback,
detailed product information, comparison, or why a product is good/bad.

respond:
Use this for greetings, general conversation, or unrelated questions.

Return only one word:
recommendation_tool, rag_tool, or respond
"""

    response = llm.invoke(prompt).content.strip().lower()

    if "recommendation_tool" in response:
        return {"next": "recommendation_tool"}

    if "rag_tool" in response:
        return {"next": "rag_tool"}

    return {"next": "respond"}


def call_recommendation_tool(state: AgentState) -> AgentState:
    """
    Search products and generate a recommendation answer.
    """

    last_message = state["messages"][-1]
    user_query = last_message.content

    products_result = call_mcp_tool(
    "mcp_search_products",
    {
        "query": user_query,
        "limit": 5,
    },
)

    if isinstance(products_result, dict):
        products = (
            products_result.get("products")
            or products_result.get("results")
            or products_result.get("matches")
            or []
        )
    else:
        products = products_result

    if not products:
        answer = (
            "I could not find a matching product. "
            "Try changing your budget, category, or preference."
        )
        state["messages"].append(AIMessage(content=answer))
        return state

    context_parts = []

    for product in products[:3]:
        product_id = product.get("product_id") or product.get("id")

        review_summary = call_mcp_tool(
                "mcp_summarize_reviews",
            {
                "product_id": product_id,
                "top_k": 5,
          },
)

        context_parts.append(
            f"""
Product ID: {product.get("product_id")}
Product Name: {product.get("product_name")}
Brand: {product.get("brand")}
Category: {product.get("category")}
Price: {product.get("price")}
Product Rating: {product.get("product_rating")}
Rating Count: {product.get("rating_count")}
Availability: {product.get("availability")}
About: {product.get("about")}
Description: {product.get("description")}

Review Summary:
{review_summary}
"""
        )

    context = "\n\n".join(context_parts)

    answer = rag_answer(user_query, context, llm)

    state["messages"].append(AIMessage(content=answer))
    return state


def call_rag_tool(state: AgentState) -> AgentState:
    """
    Retrieve review/product context and answer detailed questions.
    """

    last_message = state["messages"][-1]
    user_query = last_message.content

    reviews_result = call_mcp_tool(
    "mcp_search_reviews",
    {
        "query": user_query,
        "top_k": 5,
    },
)

    if isinstance(reviews_result, dict):
        reviews = (
            reviews_result.get("reviews")
            or reviews_result.get("results")
            or reviews_result.get("matches")
            or []
        )
    else:
        reviews = reviews_result

    if not reviews:
        answer = "I could not find relevant review information for this question."
        state["messages"].append(AIMessage(content=answer))
        return state

    context = "\n\n".join(str(review) for review in reviews[:5])
    answer = rag_answer(user_query, context, llm)

    state["messages"].append(AIMessage(content=answer))
    return state


def respond(state: AgentState) -> AgentState:
    """
    Handle greetings and general conversation.
    """

    last_message = state["messages"][-1]
    user_query = last_message.content

    prompt = f"""
You are a helpful e-commerce product recommendation assistant.

The user said:
{user_query}

This does not require product search or review retrieval.

Reply briefly and tell the user you can help with:
- product recommendations
- budget-based search
- review-based suggestions
- product comparisons
"""

    answer = llm.invoke(prompt).content
    state["messages"].append(AIMessage(content=answer))
    return state


workflow = StateGraph(AgentState)

workflow.add_node("route_query", route_query)
workflow.add_node("recommendation_tool", call_recommendation_tool)
workflow.add_node("rag_tool", call_rag_tool)
workflow.add_node("respond", respond)

workflow.set_entry_point("route_query")

workflow.add_conditional_edges(
    "route_query",
    lambda state: state["next"],
    {
        "recommendation_tool": "recommendation_tool",
        "rag_tool": "rag_tool",
        "respond": "respond",
    },
)

workflow.add_edge("recommendation_tool", END)
workflow.add_edge("rag_tool", END)
workflow.add_edge("respond", END)

agent = workflow.compile()


def run_agent(user_query: str) -> str:
    """
    Simple helper function used by terminal app and Streamlit app.
    """

    initial_state = {
        "messages": [HumanMessage(content=user_query)],
        "next": "",
    }

    result = agent.invoke(initial_state)
    return result["messages"][-1].content