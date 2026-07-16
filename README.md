# Research Paper Intelligence System

A clean, runnable implementation of the pipeline built in
`Coding_Blocks_Research_Paper_Intelligence_System.ipynb`: semantic search
over arXiv ML papers, abstractive summarization, keyword extraction, NER,
and a Groq-backed LangChain agent that can call all of it as tools.

## What changed vs. the notebook

The notebook was written as an exploratory Colab session — lots of
`print(type(...))`, re-defined functions, and Colab-only bits
(`google.colab.userdata`, `!pip install` cells). This implementation keeps
the same logic and models but organizes it into reusable modules and fixes
a few rough edges:

| File | Responsibility |
|---|---|
| `config.py` | All settings (model names, cache paths, dataset size) in one place. Reads `GROQ_API_KEY` from the environment instead of Colab's `userdata`. |
| `data_loader.py` | Downloads `CShorten/ML-ArXiv-Papers`, builds the `paper_text` column, caches to parquet. |
| `search_engine.py` | `PaperSearchEngine`: builds/caches Sentence-Transformer embeddings + a FAISS `IndexFlatIP` cosine-similarity index, exposes `.search(query, k)`. |
| `nlp_tools.py` | Lazy-loaded BART summarizer, KeyBERT keyword extractor, and transformers NER pipeline. |
| `tools.py` | The three LangChain `@tool` functions (`search_and_summarize`, `extract_keywords`, `compare_papers`), built via a factory so they close over an explicit engine/LLM instead of notebook globals. |
| `agent.py` | Builds the `ChatGroq` LLM and the LangChain agent (`create_agent`) wired to the tools above. |
| `main.py` | CLI: `--search`, `--demo`, `--chat`. |

Notable fixes:
- Removed the duplicate/superseded tool and function definitions the
  notebook accumulated while iterating (e.g. two versions of
  `search_and_summarize`, the manual `bind_tools` → inspect
  `tool_calls` → invoke tool → build `ToolMessage` → invoke again
  sequence) in favor of the single `create_agent` call, which runs that
  tool-calling loop internally.
- `compare_papers` now looks papers up through the same `PaperSearchEngine`
  used everywhere else instead of duplicating FAISS calls inline.
- Embeddings/FAISS index/DataFrame are cached to disk (`cache/`) so re-runs
  are fast, same as the notebook's caching cells, but centralized.

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-groq-api-key"   # get one at https://console.groq.com
```

## Usage

```bash
# Semantic search only, no LLM/API key required
python main.py --search "deep learning for medical image analysis"

# Run the built-in demo (search + NER, and agent queries if GROQ_API_KEY is set)
python main.py --demo

# Interactive chat with the tool-using agent
python main.py --chat
```

First run downloads the dataset (~117k rows, truncated to `max_rows` in
`config.py`) and the embedding/summarization/NER models, then caches
embeddings + FAISS index under `cache/`. Subsequent runs load from cache
and start in seconds.

## Programmatic use

```python
from data_loader import load_papers_dataframe
from search_engine import PaperSearchEngine
from agent import build_agent, ask_agent

df = load_papers_dataframe()
engine = PaperSearchEngine(df)

# Raw semantic search
for r in engine.search("vision transformers for image classification", k=5):
    print(r.rank, r.score, r.title)

# Full agent with tools
agent, tools = build_agent(engine)
print(ask_agent(agent, "Find the top 3 papers on Vision Transformer and summarize them."))
```

## Notes / limitations

- `max_rows=15000` in `config.py` matches the notebook's cap; set to `None`
  for the full ~117k-row dataset (slower first-run embedding + larger index).
- The summarizer (`facebook/bart-large-cnn`) and embedding model run on CPU
  by default via `transformers`/`sentence-transformers`; pass a `device`
  through if you have a GPU available.
- `ChatGroq` requires a Groq API key (free tier available). Search, NER, and
  keyword extraction work with no API key at all.
