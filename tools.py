"""
LangChain `@tool`-decorated functions the agent can call:

  - search_and_summarize: semantic search + BART summary per hit
  - extract_keywords:      KeyBERT keyphrases for arbitrary text
  - compare_papers:        looks up the closest-matching paper for two
                            free-text descriptions and asks the LLM to
                            compare them

The notebook defined these as module-level functions closing over global
`df` / `model` / `index` / `summarizer` / `llm` variables. Here they're
built by a factory (`build_tools`) that closes over an explicit
`PaperSearchEngine` and `llm` instance instead, so the system doesn't
depend on notebook-style globals and can be tested / reused cleanly.
"""

from __future__ import annotations

from langchain_core.tools import tool

from nlp_tools import extract_keyphrases, summarize_text
from search_engine import PaperSearchEngine


def build_tools(engine: PaperSearchEngine, llm) -> list:
    """Construct the agent's toolkit bound to a search engine and an LLM."""

    @tool
    def search_and_summarize(query: str, k: int = 5) -> list[dict]:
        """
        Search research papers for the ones most semantically similar to
        `query`, and return the top-k as structured results, each with a
        similarity score, title, full abstract, and a short BART summary.
        """
        results = engine.search(query, k=k)
        return [
            {
                "rank": r.rank,
                "similarity": r.score,
                "title": r.title,
                "abstract": r.abstract,
                "summary": summarize_text(r.abstract),
            }
            for r in results
        ]

    @tool
    def extract_keywords(text: str, top_n: int = 5) -> str:
        """
        Extract the most important keywords/keyphrases from the given
        text using KeyBERT, formatted as a numbered, relevance-ranked
        list.
        """
        keyphrases = extract_keyphrases(text, top_n=top_n)
        lines = ["Top Keywords:", ""]
        for rank, (keyword, score) in enumerate(keyphrases, start=1):
            lines.append(f"{rank}. {keyword} (Relevance Score: {round(score, 4)})")
        return "\n".join(lines)

    @tool
    def compare_papers(paper1: str, paper2: str) -> str:
        """
        Compare two research papers. Each of `paper1` and `paper2` can be
        a title, a rough description, or an abstract snippet; the tool
        finds the closest-matching paper in the corpus for each and asks
        the LLM to compare them on objective, methodology, contributions,
        advantages, limitations, and applications.
        """
        first = engine.search(paper1, k=1)[0]
        second = engine.search(paper2, k=1)[0]

        comparison_prompt = f"""
Compare the following two research papers.

Paper 1

Title:
{first.title}

Abstract:
{first.abstract}


Paper 2

Title:
{second.title}

Abstract:
{second.abstract}


Compare them based on:

1. Research Objective
2. Methodology
3. Key Contributions
4. Advantages
5. Limitations
6. Applications

Present the comparison in a clear table.
"""
        response = llm.invoke(comparison_prompt)
        return response.content

    return [search_and_summarize, extract_keywords, compare_papers]
