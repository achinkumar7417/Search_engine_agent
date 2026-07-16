"""
Central configuration for the Research Paper Intelligence System.

All tunable knobs (dataset size, model names, cache paths, API keys) live
here so the rest of the codebase never hard-codes them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class Settings:
    # --- Dataset -----------------------------------------------------
    dataset_name: str = "CShorten/ML-ArXiv-Papers"
    dataset_split: str = "train"
    # The original notebook capped the corpus at 15k rows to keep things
    # fast on a free Colab GPU. Set to None to use the full dataset.
    max_rows: int | None = 15_000

    # --- Embeddings ----------------------------------------------------
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    embedding_batch_size: int = 32
    embeddings_path: Path = CACHE_DIR / "paper_embeddings.npy"
    faiss_index_path: Path = CACHE_DIR / "paper_faiss.index"
    dataframe_cache_path: Path = CACHE_DIR / "papers.parquet"

    # --- Summarization ---------------------------------------------------
    summarizer_model_name: str = "facebook/bart-large-cnn"
    summary_max_length: int = 120
    summary_min_length: int = 40

    # --- NER -------------------------------------------------------------
    ner_aggregation_strategy: str = "simple"

    # --- Keyword extraction ---------------------------------------------
    keyword_ngram_range: tuple[int, int] = (1, 3)
    keyword_top_n: int = 5
    keyword_stop_words: str = "english"

    # --- LLM / Agent -------------------------------------------------------
    groq_model_name: str = "llama-3.1-8b-instant"
    groq_temperature: float = 0.0

    @property
    def groq_api_key(self) -> str | None:
        """Read the Groq API key from the environment.

        The original notebook pulled this from `google.colab.userdata`,
        which only exists inside Google Colab. Outside Colab the standard
        approach is an environment variable (optionally loaded from a
        local `.env` file via python-dotenv).
        """
        return os.environ.get("GROQ_API_KEY")


settings = Settings()
