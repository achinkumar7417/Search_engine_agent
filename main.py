"""
Command-line entry point for the Research Paper Intelligence System.

Usage
-----
    # One-off demo queries
    python main.py --demo

    # Interactive chat with the agent
    python main.py --chat

    # Raw semantic search only (no LLM / agent required)
    python main.py --search "deep learning for medical image analysis"
"""

from __future__ import annotations

import argparse
import logging

from agent import ask_agent, build_agent
from data_loader import load_papers_dataframe
from nlp_tools import extract_entities
from search_engine import PaperSearchEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_engine() -> PaperSearchEngine:
    df = load_papers_dataframe()
    return PaperSearchEngine(df)


def run_search(engine: PaperSearchEngine, query: str, k: int = 5) -> None:
    results = engine.search(query, k=k)
    for r in results:
        print("=" * 100)
        print(f"Rank {r.rank} | Similarity: {r.score}")
        print("Title:", r.title)
        print()
        print("Abstract:", r.abstract[:500])
        print()


def run_demo(engine: PaperSearchEngine) -> None:
    from agent import build_llm

    llm = None
    try:
        llm = build_llm()
    except RuntimeError as e:
        print(f"[warning] {e}\nRunning search-only demo (no LLM).\n")

    print("\n--- Semantic search demo ---")
    run_search(engine, "deep learning for medical image analysis", k=3)

    print("\n--- NER demo ---")
    sample_text = (
        "ResNet50 was trained on ImageNet using PyTorch at Stanford University."
    )
    print(extract_entities(sample_text))

    if llm is None:
        return

    print("\n--- Agent demo ---")
    agent, _tools = build_agent(engine, llm)
    answer = ask_agent(
        agent, "Find the top 3 research papers on Vision Transformer."
    )
    print(answer)

    answer = ask_agent(
        agent,
        "Extract the top 5 keywords from: Deep Learning for Medical Image Reconstruction.",
    )
    print(answer)


def run_chat(engine: PaperSearchEngine) -> None:
    agent, _tools = build_agent(engine)
    print("Research Paper Intelligence agent ready. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("Agent:", ask_agent(agent, question))


def main() -> None:
    parser = argparse.ArgumentParser(description="Research Paper Intelligence System")
    parser.add_argument("--search", metavar="QUERY", help="Run a semantic search and exit.")
    parser.add_argument("--demo", action="store_true", help="Run the built-in demo queries.")
    parser.add_argument("--chat", action="store_true", help="Start an interactive agent chat.")
    args = parser.parse_args()

    logger.info("Loading papers + building search engine (first run may take a while) ...")
    engine = build_engine()

    if args.search:
        run_search(engine, args.search)
    elif args.chat:
        run_chat(engine)
    else:
        run_demo(engine)


if __name__ == "__main__":
    main()
