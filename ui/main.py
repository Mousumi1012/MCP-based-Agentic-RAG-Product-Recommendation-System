import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.agent import run_agent


def main():
    parser = argparse.ArgumentParser(
        description="MCP-Based Agentic RAG Product Recommendation System"
    )

    parser.add_argument(
        "query",
        nargs="*",
        help="Example: Suggest polo shirts under 3000 with good reviews",
    )

    args = parser.parse_args()

    if args.query:
        user_query = " ".join(args.query)
    else:
        user_query = input("What product are you looking for? ")

    answer = run_agent(user_query)
    print("\n" + answer)


if __name__ == "__main__":
    main()