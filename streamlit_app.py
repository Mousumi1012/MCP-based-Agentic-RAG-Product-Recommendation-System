import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import run_agent


load_dotenv()


st.set_page_config(
    page_title="MCP-Based Agentic RAG Product Recommender",
    page_icon="🛒",
    layout="wide",
)


st.title("MCP-Based Agentic RAG Product Recommender")
st.markdown(
    "Ask for product recommendations, review insights, or product comparisons."
)


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_query = st.chat_input("Example: Suggest polo shirts under 3000 with good reviews")


if user_query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching products and reviews..."):
            try:
                answer = run_agent(user_query)
            except Exception as error:
                answer = f"Error: {error}"

            st.write(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )