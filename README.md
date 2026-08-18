# MCP-Based Agentic RAG Product Recommendation System

An Agentic RAG product recommendation system that uses **LangChain**, **LangGraph**, **MCP**, **Streamlit**, **SQLite**, **FAISS**, and the **Amazon E-commerce Products & Reviews Dataset**.

The system recommends products based on user needs, budget, product metadata, ratings, and customer reviews.

## Architecture

```text
User
 ↓
Streamlit UI
 ↓
LangGraph Agent
 ↓
Intent Router
 ↓
MCP Client
 ↓
Product Recommendation MCP Server
 ↓
MCP Tools
 ↓
SQLite Product Database + FAISS Review Vector Store
 ↓
Groq LLM via LangChain
 ↓
Final Recommendation