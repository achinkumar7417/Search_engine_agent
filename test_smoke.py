"""
Offline smoke test: mocks sentence-transformers/transformers/keybert/groq
(none of which are reachable in this sandbox - no internet access to
huggingface.co or Groq) so we can still validate that the FAISS wiring,
caching logic, and tool plumbing are all correct.

Run with: python tests/test_smoke.py
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EMBED_DIM = 384


def _fake_encode(texts, **kwargs):
    single = isinstance(texts, str)
    texts_list = [texts] if single else texts
    rng = np.random.default_rng(abs(hash(tuple(texts_list))) % (2**32))
    vecs = rng.random((len(texts_list), EMBED_DIM)).astype("float32")
    return vecs[0] if single else vecs


# ---- Mock heavy optional deps before any project module imports them ----
st_module = ModuleType("sentence_transformers")
st_module.SentenceTransformer = MagicMock(
    return_value=SimpleNamespace(encode=_fake_encode)
)
sys.modules["sentence_transformers"] = st_module

datasets_module = ModuleType("datasets")
datasets_module.load_dataset = MagicMock()
sys.modules["datasets"] = datasets_module

transformers_module = ModuleType("transformers")
transformers_module.pipeline = MagicMock(
    side_effect=lambda task, **kw: (
        (lambda text, **kw2: [{"summary_text": f"[summary of: {text[:30]}...]"}])
        if task == "summarization"
        else (lambda text, **kw2: [{"entity_group": "ORG", "word": "Stanford"}])
    )
)
sys.modules["transformers"] = transformers_module

keybert_module = ModuleType("keybert")
keybert_module.KeyBERT = MagicMock(
    return_value=SimpleNamespace(
        extract_keywords=lambda text, **kw: [("deep learning", 0.61), ("transformer", 0.55)]
    )
)
sys.modules["keybert"] = keybert_module

for mod_name in ["langchain_groq", "langchain_huggingface", "langchain.agents"]:
    fake = ModuleType(mod_name)
    sys.modules[mod_name] = fake
sys.modules["langchain_groq"].ChatGroq = MagicMock(
    return_value=SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(content=f"[llm response to: {str(prompt)[:40]}...]")
    )
)


def _fake_create_agent(model, tools):
    tool_by_name = {t.name: t for t in tools}

    class FakeAgent:
        def invoke(self, payload):
            question = payload["messages"][0]["content"]
            # naive routing so the smoke test exercises both tools
            if "keyword" in question.lower():
                result = tool_by_name["extract_keywords"].invoke(
                    {"text": question, "top_n": 5}
                )
            else:
                result = tool_by_name["search_and_summarize"].invoke(
                    {"query": question, "k": 3}
                )
            return {
                "messages": [
                    SimpleNamespace(content=question),
                    SimpleNamespace(content=f"Agent answer based on tool output: {result}"),
                ]
            }

    return FakeAgent()


sys.modules["langchain.agents"].create_agent = _fake_create_agent

# --------------------------------------------------------------------
# Now it's safe to import the project modules.
# --------------------------------------------------------------------
import config  # noqa: E402

config.settings.embeddings_path.unlink(missing_ok=True)
config.settings.faiss_index_path.unlink(missing_ok=True)

from search_engine import PaperSearchEngine  # noqa: E402
from tools import build_tools  # noqa: E402
from agent import build_agent, ask_agent  # noqa: E402
from nlp_tools import extract_entities, extract_keyphrases, summarize_text  # noqa: E402


def make_fake_df(n=20):
    return pd.DataFrame(
        {
            "title": [f"Paper Title {i}" for i in range(n)],
            "abstract": [f"This is the abstract of paper number {i} about deep learning." for i in range(n)],
            "paper_text": [f"Paper Title {i} This is the abstract of paper number {i} about deep learning." for i in range(n)],
        }
    )


def main():
    df = make_fake_df()

    print("1. Building PaperSearchEngine (embeddings + FAISS index) ...")
    engine = PaperSearchEngine(df)
    assert engine.index.ntotal == len(df), "FAISS index should contain every paper"
    print("   OK - index.ntotal =", engine.index.ntotal)

    print("2. Running a semantic search ...")
    results = engine.search("deep learning for medical imaging", k=3)
    assert len(results) == 3
    assert all(hasattr(r, "title") and hasattr(r, "score") for r in results)
    print("   OK -", [(r.rank, r.score, r.title) for r in results])

    print("3. Summarization / keyword / NER wrappers ...")
    print("   summary:", summarize_text(df.iloc[0]["abstract"]))
    print("   keywords:", extract_keyphrases(df.iloc[0]["abstract"]))
    print("   entities:", extract_entities("ResNet50 was trained at Stanford."))

    print("4. Building tools (search_and_summarize, extract_keywords, compare_papers) ...")
    fake_llm = SimpleNamespace(
        invoke=lambda prompt: SimpleNamespace(content="[comparison table placeholder]")
    )
    tools = build_tools(engine, fake_llm)
    tool_names = {t.name for t in tools}
    assert tool_names == {"search_and_summarize", "extract_keywords", "compare_papers"}
    print("   OK - tools:", tool_names)

    search_tool = next(t for t in tools if t.name == "search_and_summarize")
    tool_result = search_tool.invoke({"query": "deep learning", "k": 2})
    assert len(tool_result) == 2 and "summary" in tool_result[0]
    print("   search_and_summarize ->", tool_result[0]["title"], "|", tool_result[0]["summary"])

    compare_tool = next(t for t in tools if t.name == "compare_papers")
    comparison = compare_tool.invoke({"paper1": "Paper Title 1", "paper2": "Paper Title 2"})
    print("   compare_papers ->", comparison)

    print("5. Building + invoking the agent end-to-end ...")
    agent, _tools = build_agent(engine, llm=fake_llm)
    answer = ask_agent(agent, "Find the top 3 research papers on Vision Transformer.")
    print("   agent ->", answer)
    answer2 = ask_agent(agent, "Extract the top 5 keywords from deep learning text.")
    print("   agent ->", answer2)

    print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
