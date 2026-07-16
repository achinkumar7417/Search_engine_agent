"""
NLP building blocks: abstractive summarization (BART), keyword
extraction (KeyBERT), and named-entity recognition (transformers NER
pipeline).

Each model is loaded lazily and cached on first use so importing this
module stays cheap, and scripts that only need one of the three don't
pay for loading all of them.
"""

from __future__ import annotations

from functools import lru_cache

from config import settings


@lru_cache(maxsize=1)
def get_summarizer():
    from transformers import pipeline

    return pipeline("summarization", model=settings.summarizer_model_name)


@lru_cache(maxsize=1)
def get_ner_pipeline():
    from transformers import pipeline

    return pipeline("ner", aggregation_strategy=settings.ner_aggregation_strategy)


@lru_cache(maxsize=1)
def get_keyword_model():
    from keybert import KeyBERT
    from search_engine import PaperSearchEngine  # noqa: F401 (type hint only)

    # KeyBERT can reuse the same sentence-transformer model we already
    # loaded for semantic search instead of loading a second copy.
    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(settings.embedding_model_name)
    return KeyBERT(embedding_model)


def summarize_text(text: str) -> str:
    """Abstractive summary of `text` using BART-large-CNN."""
    summarizer = get_summarizer()
    summary = summarizer(
        text,
        max_length=settings.summary_max_length,
        min_length=settings.summary_min_length,
        do_sample=False,
    )
    return summary[0]["summary_text"]


def extract_keyphrases(text: str, top_n: int = None) -> list[tuple[str, float]]:
    """Top keyphrases in `text` as (phrase, relevance_score) pairs."""
    kw_model = get_keyword_model()
    return kw_model.extract_keywords(
        text,
        keyphrase_ngram_range=settings.keyword_ngram_range,
        stop_words=settings.keyword_stop_words,
        top_n=top_n or settings.keyword_top_n,
    )


def extract_entities(text: str) -> list[dict]:
    """Named entities in `text` (people, orgs, models, institutions, ...)."""
    ner = get_ner_pipeline()
    return ner(text)
