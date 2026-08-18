# Create and return the LLM object that the agent will use.

# intent detection
# SQL/query generation
# RAG answer formatting
# final recommendation response 


import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq


def get_chat_model(model_name="llama-3.3-70b-versatile", temperature=0.3):
    """
    Creates and returns the LLM used by our agent.

    This project uses Groq through LangChain.
    The API key is loaded from the .env file.
    """

    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Please add it to your .env file."
        )

    llm = ChatGroq(
        model_name=model_name,
        groq_api_key=api_key,
        temperature=temperature,
    )

    return llm

